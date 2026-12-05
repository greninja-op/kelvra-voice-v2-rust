//! Port of `src/tts/tts_manager.py`: engine selection, cloud-to-local fallback,
//! `tts_config.json` persistence and the P1-5 barge-in stop hook.
use super::piper::{PiperEngine, DEFAULT_PIPER_VOICE_ID};
use super::sarvam::{SarvamTtsEngine, DEFAULT_SARVAM_SPEAKER, SARVAM_LANGUAGE_DEFAULT};
use super::{DeepgramEngine, TtsEngine, TtsError, TtsStopHandle, TtsStopState, DEFAULT_AURA_VOICE};
use crate::transcription::sarvam::UNAVAILABLE_REASON as SARVAM_UNAVAILABLE_REASON;
use crate::Endpoints;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use voice_config::{Config, CredentialVault};

pub const TTS_ENGINE_IDS: [&str; 3] = ["piper", "deepgram", "sarvam"];

fn default_config() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("preferred_engine".into(), json!("piper"));
    m.insert("active_piper_voice".into(), json!(DEFAULT_PIPER_VOICE_ID));
    m.insert("active_deepgram_voice".into(), json!(DEFAULT_AURA_VOICE));
    m.insert("active_sarvam_voice".into(), json!(DEFAULT_SARVAM_SPEAKER));
    m.insert("active_sarvam_language".into(), json!(SARVAM_LANGUAGE_DEFAULT));
    m.insert("auto_fallback".into(), json!(true));
    m
}

fn now_epoch() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Clears `synthesis_active` even if the synthesis future is dropped.
struct ActiveGuard<'a>(&'a TtsStopState);

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.set_active(false);
    }
}

pub struct TtsManager {
    pub data_dir: PathBuf,
    pub config_file: PathBuf,
    pub vault: Arc<CredentialVault>,
    pub piper: Arc<PiperEngine>,
    pub deepgram: Arc<DeepgramEngine>,
    pub sarvam: Arc<SarvamTtsEngine>,
    stop: TtsStopHandle,
    last_fallback: Mutex<Option<Value>>,
    config: Mutex<Map<String, Value>>,
    synth_overrides: Mutex<HashMap<String, Arc<dyn TtsEngine>>>,
}

impl TtsManager {
    /// Production constructor: Piper voices in `local_piper_dir`, config in
    /// `paths.tts_config_file`, Sarvam URL/model from `Config`.
    pub fn new(cfg: Arc<Config>, vault: Arc<CredentialVault>, endpoints: &Endpoints) -> Self {
        let piper = Arc::new(PiperEngine::new(&cfg, endpoints));
        let deepgram = Arc::new(DeepgramEngine::new(vault.clone(), endpoints));
        let sarvam = Arc::new(SarvamTtsEngine::new(cfg.clone(), vault.clone()));
        Self::with_engines(&cfg.paths.data_dir, &cfg.paths.tts_config_file, vault, piper, deepgram, sarvam)
    }

    /// Explicit engines (tests build them against mock servers).
    pub fn with_engines(
        data_dir: &Path,
        config_file: &Path,
        vault: Arc<CredentialVault>,
        piper: Arc<PiperEngine>,
        deepgram: Arc<DeepgramEngine>,
        sarvam: Arc<SarvamTtsEngine>,
    ) -> Self {
        let _ = std::fs::create_dir_all(data_dir);
        let m = Self {
            data_dir: data_dir.to_path_buf(),
            config_file: config_file.to_path_buf(),
            vault,
            piper,
            deepgram,
            sarvam,
            stop: Arc::new(TtsStopState::default()),
            last_fallback: Mutex::new(None),
            config: Mutex::new(Map::new()),
            synth_overrides: Mutex::new(HashMap::new()),
        };
        let loaded = m.load_config();
        *m.config.lock() = loaded;
        m
    }

    fn load_config(&self) -> Map<String, Value> {
        let defaults = default_config();
        if !self.config_file.exists() {
            self.save_config(&defaults);
            return defaults;
        }
        let parsed = std::fs::read(&self.config_file)
            .map_err(|e| e.to_string())
            .and_then(|b| serde_json::from_slice::<Value>(&b).map_err(|e| e.to_string()));
        match parsed {
            Ok(Value::Object(data)) => {
                let mut merged = defaults;
                for (k, v) in data {
                    merged.insert(k, v);
                }
                merged
            }
            Ok(_) => {
                tracing::warn!("Could not load TTS config, using defaults: not a JSON object");
                defaults
            }
            Err(e) => {
                tracing::warn!("Could not load TTS config, using defaults: {e}");
                defaults
            }
        }
    }

    fn save_config(&self, cfg: &Map<String, Value>) {
        let text = match serde_json::to_string_pretty(cfg) {
            Ok(t) => t,
            Err(e) => {
                tracing::error!("Could not save TTS config: {e}");
                return;
            }
        };
        if let Err(e) = std::fs::write(&self.config_file, text) {
            tracing::error!("Could not save TTS config: {e}");
        }
    }

    fn cfg_str(&self, key: &str, default: &str) -> String {
        self.config.lock().get(key).and_then(Value::as_str).unwrap_or(default).to_string()
    }

    /// Snapshot of the persisted config map.
    pub fn config(&self) -> Map<String, Value> {
        self.config.lock().clone()
    }

    pub fn preferred_engine(&self) -> String {
        self.cfg_str("preferred_engine", "piper")
    }
    pub fn active_piper_voice(&self) -> String {
        self.cfg_str("active_piper_voice", DEFAULT_PIPER_VOICE_ID)
    }
    pub fn active_deepgram_voice(&self) -> String {
        self.cfg_str("active_deepgram_voice", DEFAULT_AURA_VOICE)
    }
    pub fn active_sarvam_voice(&self) -> String {
        self.cfg_str("active_sarvam_voice", DEFAULT_SARVAM_SPEAKER)
    }
    pub fn active_sarvam_language(&self) -> String {
        self.cfg_str("active_sarvam_language", SARVAM_LANGUAGE_DEFAULT)
    }

    /// Python `last_fallback` (`{timestamp, reason, engine_used}` or null).
    pub fn last_fallback(&self) -> Option<Value> {
        self.last_fallback.lock().clone()
    }

    /// Shared stop state for mic-start / VAD barge callers.
    pub fn stop_handle(&self) -> TtsStopHandle {
        self.stop.clone()
    }

    /// Python `request_stop()`; `POST /api/tts/stop` adds `success` and `note`.
    pub fn request_stop(&self) -> Value {
        self.stop.request_stop()
    }

    /// Python `_synthesis_active`.
    pub fn synthesis_active(&self) -> bool {
        self.stop.synthesis_active()
    }

    /// Replace only the synthesis call of `piper`/`deepgram`/`sarvam` (the
    /// equivalent of the Python tests patching `engine.synthesize`).
    /// Availability checks still use the real engine. `None` removes it.
    pub fn set_synth_override(&self, engine_id: &str, engine: Option<Arc<dyn TtsEngine>>) {
        let mut o = self.synth_overrides.lock();
        match engine {
            Some(e) => {
                o.insert(engine_id.to_string(), e);
            }
            None => {
                o.remove(engine_id);
            }
        }
    }

    fn synth_engine(&self, engine_id: &str) -> Arc<dyn TtsEngine> {
        if let Some(e) = self.synth_overrides.lock().get(engine_id) {
            return e.clone();
        }
        match engine_id {
            "deepgram" => self.deepgram.clone(),
            "sarvam" => self.sarvam.clone(),
            _ => self.piper.clone(),
        }
    }

    /// `POST /api/tts/engine/select` body (`Invalid` maps to HTTP 400).
    pub fn select_engine(&self, engine_id: &str) -> Result<Value, TtsError> {
        if !TTS_ENGINE_IDS.contains(&engine_id) {
            return Err(TtsError::Invalid(format!(
                "Unknown engine: {engine_id}. Must be 'piper', 'deepgram', or 'sarvam'."
            )));
        }
        let snapshot = {
            let mut c = self.config.lock();
            c.insert("preferred_engine".into(), json!(engine_id));
            c.clone()
        };
        self.save_config(&snapshot);
        Ok(json!({"success": true, "preferred_engine": engine_id}))
    }

    /// `POST /api/tts/voice/select` body. Sarvam accepts `speaker:lang`.
    pub fn select_voice(&self, engine: &str, voice_id: &str) -> Result<Value, TtsError> {
        let mut active_voice = voice_id.to_string();
        let snapshot = {
            let mut c = self.config.lock();
            match engine {
                "piper" => {
                    c.insert("active_piper_voice".into(), json!(voice_id));
                }
                "deepgram" => {
                    c.insert("active_deepgram_voice".into(), json!(voice_id));
                }
                "sarvam" => {
                    let mut speaker = voice_id.trim().to_string();
                    if let Some((sp, lang)) = speaker.clone().split_once(':') {
                        let current = c
                            .get("active_sarvam_voice")
                            .and_then(Value::as_str)
                            .unwrap_or(DEFAULT_SARVAM_SPEAKER)
                            .to_string();
                        speaker = if sp.trim().is_empty() { current } else { sp.trim().to_string() };
                        if !lang.trim().is_empty() {
                            c.insert("active_sarvam_language".into(), json!(lang.trim()));
                        }
                    }
                    c.insert("active_sarvam_voice".into(), json!(speaker));
                    active_voice = speaker;
                }
                other => return Err(TtsError::Invalid(format!("Unknown engine: {other}"))),
            }
            c.clone()
        };
        self.save_config(&snapshot);
        Ok(json!({"success": true, "engine": engine, "active_voice": active_voice}))
    }

    /// `GET /api/tts/status` body.
    pub fn get_status(&self) -> Value {
        let dg_available = self.deepgram.is_available();
        let piper_available = self.piper.is_available();
        let sarvam_available = self.sarvam.is_available();
        let preferred = self.preferred_engine();
        let (effective, fallback_active, fallback_reason) = if preferred == "deepgram" && !dg_available {
            ("piper".to_string(), true, Some("No Deepgram API key configured in OS Keyring"))
        } else if preferred == "sarvam" && !sarvam_available {
            ("piper".to_string(), true, Some(SARVAM_UNAVAILABLE_REASON))
        } else {
            (preferred.clone(), false, None)
        };
        let downloaded: Vec<Value> = self
            .piper
            .get_available_voices()
            .into_iter()
            .filter(|v| v["downloaded"] == Value::Bool(true))
            .map(|v| v["id"].clone())
            .collect();
        json!({
            "preferred_engine": preferred,
            "effective_engine": effective,
            "fallback_active": fallback_active,
            "fallback_reason": fallback_reason,
            "last_fallback": self.last_fallback(),
            "piper": {
                "available": piper_available,
                "is_local": true,
                "active_voice": self.active_piper_voice(),
                "models_dir": self.piper.models_dir.to_string_lossy(),
                "downloaded_voices": downloaded,
                "unavailable_reason": self.piper.unavailable_reason(),
            },
            "deepgram": {
                "available": dg_available,
                "is_local": false,
                "active_voice": self.active_deepgram_voice(),
                "has_key": dg_available,
                "masked_key": self.vault.get_masked_key("deepgram"),
            },
            "sarvam": {
                "available": sarvam_available,
                "is_local": false,
                "active_voice": self.active_sarvam_voice(),
                "active_language": self.active_sarvam_language(),
                "has_key": sarvam_available,
                "masked_key": self.vault.get_masked_key("sarvam"),
                "unavailable_reason": if sarvam_available { Value::Null } else { json!(SARVAM_UNAVAILABLE_REASON) },
            },
        })
    }

    /// `GET /api/tts/voices` body.
    pub fn voices_json(&self) -> Value {
        json!({
            "preferred_engine": self.preferred_engine(),
            "piper": {
                "active_voice": self.active_piper_voice(),
                "voices": self.piper.get_available_voices(),
            },
            "deepgram": {
                "active_voice": self.active_deepgram_voice(),
                "voices": self.deepgram.get_available_voices(),
            },
            "sarvam": {
                "active_voice": self.active_sarvam_voice(),
                "active_language": self.active_sarvam_language(),
                "voices": self.sarvam.get_available_voices(),
                "languages": self.sarvam.get_supported_languages(),
            },
        })
    }

    /// Synthesize with cloud-to-local fallback. Returns `(audio, meta)` where
    /// meta is `{engine_used, fallback_triggered, fallback_reason, voice_id,
    /// latency_ms[, language]}`. `Cancelled` = barge-in stop (HTTP 409).
    pub async fn synthesize(
        &self,
        text: &str,
        engine_override: Option<&str>,
        voice_id: Option<&str>,
        language: Option<&str>,
    ) -> Result<(Vec<u8>, Value), TtsError> {
        // Fresh one-shot window: a stale idle-time stop never cancels this one.
        self.stop.clear();
        self.stop.set_active(true);
        let _active = ActiveGuard(&self.stop);
        self.synthesize_inner(text, engine_override, voice_id, language).await
    }

    async fn synthesize_inner(
        &self,
        text: &str,
        engine_override: Option<&str>,
        voice_id: Option<&str>,
        language: Option<&str>,
    ) -> Result<(Vec<u8>, Value), TtsError> {
        self.stop.check("entry")?;
        let start = Instant::now();
        let target = engine_override.filter(|e| !e.is_empty()).map(str::to_string).unwrap_or_else(|| self.preferred_engine());
        let voice_id = voice_id.filter(|v| !v.is_empty());
        let mut fallback_triggered = false;
        let mut fallback_reason: Option<String> = None;
        let mut voice_used: Option<String> = voice_id.map(str::to_string);
        let non_aura = |v: Option<&str>| v.filter(|v| !v.starts_with("aura-")).map(str::to_string);

        if target == "deepgram" {
            if !self.deepgram.is_available() {
                tracing::warn!("Deepgram preferred but no API key configured. Transparently falling back to Piper.");
                fallback_triggered = true;
                fallback_reason = Some("No Deepgram API key set in Keyring".into());
                voice_used = Some(non_aura(voice_id).unwrap_or_else(|| self.active_piper_voice()));
            } else {
                let dg_voice = voice_id.map(str::to_string).unwrap_or_else(|| self.active_deepgram_voice());
                let engine = self.synth_engine("deepgram");
                let res = self
                    .stop
                    .guard("deepgram", engine.synthesize_cancellable(text, Some(&dg_voice), None, &self.stop))
                    .await;
                match res {
                    Ok(audio) => {
                        self.stop.check("post-deepgram")?;
                        return Ok((
                            audio,
                            json!({
                                "engine_used": "deepgram",
                                "fallback_triggered": false,
                                "fallback_reason": null,
                                "voice_id": dg_voice,
                                "latency_ms": start.elapsed().as_millis() as u64,
                            }),
                        ));
                    }
                    Err(e @ TtsError::Cancelled(_)) => return Err(e),
                    Err(e) => {
                        tracing::warn!("Deepgram cloud TTS failed: {e}. Transparently falling back to local Piper.");
                        fallback_triggered = true;
                        fallback_reason = Some(format!("Deepgram API error: {e}"));
                        voice_used = Some(self.active_piper_voice());
                    }
                }
            }
        }

        if target == "sarvam" {
            if !self.sarvam.is_available() {
                tracing::warn!("Sarvam preferred but no API key configured. Transparently falling back to Piper.");
                fallback_triggered = true;
                fallback_reason = Some("No Sarvam API key set (vault provider 'sarvam' or SARVAM_API_KEY env)".into());
                voice_used = Some(non_aura(voice_id).unwrap_or_else(|| self.active_piper_voice()));
            } else {
                let sv_voice = voice_id.map(str::to_string).unwrap_or_else(|| self.active_sarvam_voice());
                let sv_lang = language
                    .filter(|l| !l.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| self.active_sarvam_language());
                let engine = self.synth_engine("sarvam");
                let res = self
                    .stop
                    .guard("sarvam", engine.synthesize_cancellable(text, Some(&sv_voice), Some(&sv_lang), &self.stop))
                    .await;
                match res {
                    Ok(audio) => {
                        self.stop.check("post-sarvam")?;
                        return Ok((
                            audio,
                            json!({
                                "engine_used": "sarvam",
                                "fallback_triggered": false,
                                "fallback_reason": null,
                                "voice_id": sv_voice,
                                "language": sv_lang,
                                "latency_ms": start.elapsed().as_millis() as u64,
                            }),
                        ));
                    }
                    Err(e @ TtsError::Cancelled(_)) => return Err(e),
                    Err(e) => {
                        tracing::warn!("Sarvam cloud TTS failed: {e}. Transparently falling back to local Piper.");
                        fallback_triggered = true;
                        fallback_reason = Some(format!("Sarvam API error: {e}"));
                        voice_used = Some(self.active_piper_voice());
                    }
                }
            }
        }

        let p_voice = voice_used.unwrap_or_else(|| self.active_piper_voice());
        self.stop.check("pre-piper")?;
        let engine = self.synth_engine("piper");
        let audio = match self
            .stop
            .guard("Piper render", engine.synthesize_cancellable(text, Some(&p_voice), None, &self.stop))
            .await
        {
            Ok(a) => a,
            Err(e @ TtsError::Cancelled(_)) => {
                self.stop.clear();
                return Err(e);
            }
            Err(e) => {
                tracing::error!("Local Piper TTS synthesis failed: {e}");
                return Err(TtsError::Failed(format!("All TTS synthesis options failed. Piper error: {e}")));
            }
        };
        self.stop.check("post-piper")?;

        let meta = json!({
            "engine_used": "piper",
            "fallback_triggered": fallback_triggered,
            "fallback_reason": fallback_reason,
            "voice_id": p_voice,
            "latency_ms": start.elapsed().as_millis() as u64,
        });
        if fallback_triggered {
            *self.last_fallback.lock() = Some(json!({
                "timestamp": now_epoch(),
                "reason": fallback_reason,
                "engine_used": "piper",
            }));
        }
        Ok((audio, meta))
    }
}
