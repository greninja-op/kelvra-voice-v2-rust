//! Port of `src/transcription/sarvam.py`: Sarvam Saaras multilingual STT (P2-9, opt-in cloud).
//!
//! Never the default; fires only after explicit engine selection. The request is a
//! multipart POST to `Config::sarvam_stt_url` with fields `model`, `language_code`
//! (BCP-47, or `unknown` for server-side auto-detect) and `mode=transcribe`.
//! No key material in logs or status, only available/unavailable plus a reason.
//! ST-2: opt-in realtime path over `SarvamRealtimeSession` when `SARVAM_REALTIME` is on.
use super::{PartialItem, PartialQueue, TranscriptionEngine};
use crate::sarvam_realtime::{realtime_enabled, realtime_model, realtime_url, RealtimeTransport, SarvamRealtimeSession};
use crate::util::{env_non_empty, http_client, non_empty};
use crate::Endpoints;
use async_trait::async_trait;
use reqwest::multipart::{Form, Part};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex as AsyncMutex;
use voice_config::{Config, CredentialVault};

pub const SARVAM_STT_URL_DEFAULT: &str = "https://api.sarvam.ai/speech-to-text";
pub const SARVAM_STT_MODEL_DEFAULT: &str = "saaras:v3";

/// Header carrying the Sarvam subscription key.
pub const SARVAM_KEY_HEADER: &str = "api-subscription-key";

/// Configured list only (verified against Sarvam docs). Unknown BCP-47 codes pass through.
pub const SARVAM_STT_LANGUAGES: [&str; 12] = [
    "hi-IN", "bn-IN", "gu-IN", "kn-IN", "ml-IN", "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN", "en-IN", "unknown",
];

pub const UNAVAILABLE_REASON: &str = "No Sarvam API key configured (vault provider 'sarvam' or SARVAM_API_KEY env)";

/// Shared key resolution (STT + TTS): explicit, env, config, vault.
pub(crate) fn resolve_sarvam_key(explicit: Option<&str>, read_env: bool, cfg: &Config, vault: &CredentialVault) -> Option<String> {
    if let Some(k) = non_empty(explicit) {
        return Some(k);
    }
    if read_env {
        for name in ["SARVAM_API_KEY", "SARVAM_API_SUBSCRIPTION_KEY"] {
            if let Some(v) = env_non_empty(name) {
                return Some(v);
            }
        }
    }
    if let Some(k) = non_empty(Some(&cfg.sarvam_api_key)) {
        return Some(k);
    }
    vault.get_key("sarvam").and_then(|v| non_empty(Some(&v)))
}

#[derive(Default)]
struct SarvamState {
    active: bool,
    buffer: Vec<u8>,
    realtime: Option<SarvamRealtimeSession>,
}

pub struct SarvamEngine {
    cfg: Arc<Config>,
    pub vault: Arc<CredentialVault>,
    explicit_key: Option<String>,
    read_env: bool,
    pub model: String,
    pub stt_url: String,
    pub default_language: String,
    pub timeout: Duration,
    realtime_url: Option<String>,
    realtime_override: parking_lot::Mutex<Option<bool>>,
    realtime_transport: parking_lot::Mutex<Option<Box<dyn RealtimeTransport>>>,
    client: reqwest::Client,
    state: AsyncMutex<SarvamState>,
    session_language: parking_lot::Mutex<Option<String>>,
    last_detected_language: parking_lot::Mutex<Option<String>>,
    last_request_id: parking_lot::Mutex<Option<String>>,
    split: parking_lot::Mutex<(String, String)>,
    partials: PartialQueue,
}

fn err_result(display: &str, msg: &str) -> Value {
    json!({
        "success": false,
        "transcript": "",
        "language_code": null,
        "engine": display,
        "engine_id": "sarvam",
        "error": msg,
    })
}

impl SarvamEngine {
    pub fn new(cfg: Arc<Config>, vault: Arc<CredentialVault>, endpoints: &Endpoints) -> Self {
        let model = non_empty(Some(&cfg.sarvam_stt_model)).unwrap_or_else(|| SARVAM_STT_MODEL_DEFAULT.into());
        let stt_url = non_empty(Some(&cfg.sarvam_stt_url)).unwrap_or_else(|| SARVAM_STT_URL_DEFAULT.into());
        let default_language = non_empty(Some(&cfg.sarvam_default_language)).unwrap_or_else(|| "hi-IN".into());
        Self {
            cfg,
            vault,
            explicit_key: None,
            read_env: true,
            model,
            stt_url,
            default_language,
            timeout: Duration::from_secs(30),
            realtime_url: endpoints.sarvam_realtime_url.clone(),
            realtime_override: parking_lot::Mutex::new(None),
            realtime_transport: parking_lot::Mutex::new(None),
            client: http_client(),
            state: AsyncMutex::new(SarvamState::default()),
            session_language: parking_lot::Mutex::new(None),
            last_detected_language: parking_lot::Mutex::new(None),
            last_request_id: parking_lot::Mutex::new(None),
            split: parking_lot::Mutex::new((String::new(), String::new())),
            partials: PartialQueue::default(),
        }
    }

    /// Explicit key (Python `api_key=` argument).
    pub fn with_api_key(mut self, key: &str) -> Self {
        self.explicit_key = Some(key.to_string());
        self
    }

    /// Ignore the key env vars (tests of vault-only state).
    pub fn without_env_keys(mut self) -> Self {
        self.read_env = false;
        self
    }

    pub fn with_stt_url(mut self, url: &str) -> Self {
        self.stt_url = url.to_string();
        self
    }

    /// Override the `SARVAM_REALTIME` flag (`None` = read env).
    pub fn set_realtime_enabled(&self, enabled: Option<bool>) {
        *self.realtime_override.lock() = enabled;
    }

    /// Transport for the next realtime session (tests inject a fake).
    pub fn set_realtime_transport(&self, t: Option<Box<dyn RealtimeTransport>>) {
        *self.realtime_transport.lock() = t;
    }

    fn realtime_on(&self) -> bool {
        self.realtime_override.lock().unwrap_or_else(realtime_enabled)
    }

    pub fn get_api_key(&self) -> Option<String> {
        resolve_sarvam_key(self.explicit_key.as_deref(), self.read_env, &self.cfg, &self.vault)
    }

    pub fn is_available(&self) -> bool {
        self.get_api_key().is_some()
    }

    pub fn last_request_id(&self) -> Option<String> {
        self.last_request_id.lock().clone()
    }

    /// Whether a realtime session is currently open.
    pub async fn realtime_active(&self) -> bool {
        self.state.lock().await.realtime.is_some()
    }

    /// Explicit language for the next session (BCP-47 or None).
    pub fn set_language(&self, language: Option<&str>) -> Option<String> {
        let l = non_empty(language);
        *self.session_language.lock() = l.clone();
        l
    }

    /// Body of `GET /api/transcription/sarvam/languages`.
    pub fn languages_json(&self) -> Value {
        let available = self.is_available();
        json!({
            "default_language": self.default_language,
            "languages": SARVAM_STT_LANGUAGES,
            "model": self.model,
            "available": available,
            "unavailable_reason": if available { Value::Null } else { json!(UNAVAILABLE_REASON) },
            "note": "Configured list only; any BCP-47 code passes through to the API unblocked.",
        })
    }

    /// Body of `POST /api/transcription/sarvam/validate` (presence check, no egress).
    pub fn validate_json(&self) -> Value {
        let available = self.is_available();
        json!({
            "valid": available,
            "message": if available {
                "Sarvam API key present (live validation happens on transcription)."
            } else {
                UNAVAILABLE_REASON
            },
            "meta": {"model": self.model},
        })
    }

    /// Transcribe raw bytes with an explicit language. `None` uses the session
    /// language, then `unknown` (server-side auto-detect). Bytes are sent unchanged.
    pub async fn transcribe_bytes(&self, audio: &[u8], language: Option<&str>, filename: &str) -> Value {
        let display = self.display_name();
        let Some(key) = self.get_api_key() else {
            return err_result(&display, UNAVAILABLE_REASON);
        };
        if audio.is_empty() {
            return err_result(&display, "Empty audio buffer.");
        }
        let chosen = match language {
            Some(l) => Some(l.to_string()),
            None => self.session_language.lock().clone(),
        };
        let lang_field = non_empty(chosen.as_deref()).unwrap_or_else(|| "unknown".into());
        let fname = if filename.is_empty() { "audio.wav" } else { filename };
        let part = match Part::bytes(audio.to_vec()).file_name(fname.to_string()).mime_str("audio/wav") {
            Ok(p) => p,
            Err(_) => return err_result(&display, "Sarvam STT request failed: InvalidMime"),
        };
        let form = Form::new()
            .part("file", part)
            .text("model", self.model.clone())
            .text("language_code", lang_field.clone())
            .text("mode", "transcribe");
        let resp = self
            .client
            .post(&self.stt_url)
            .header(SARVAM_KEY_HEADER, key)
            .multipart(form)
            .timeout(self.timeout)
            .send()
            .await;
        let resp = match resp {
            Ok(r) => r,
            Err(e) => {
                let kind = if e.is_timeout() {
                    "TimeoutException"
                } else if e.is_connect() {
                    "ConnectError"
                } else {
                    "RequestError"
                };
                tracing::warn!("Sarvam STT request failed: {kind}");
                return err_result(&display, &format!("Sarvam STT request failed: {kind}"));
            }
        };
        let status = resp.status().as_u16();
        if status != 200 {
            tracing::warn!("Sarvam STT returned HTTP {status} ({} audio bytes, lang={lang_field})", audio.len());
            return err_result(&display, &format!("Sarvam STT returned HTTP {status}"));
        }
        let payload: Value = match resp.json().await {
            Ok(v) => v,
            Err(_) => return err_result(&display, "Sarvam STT request failed: JSONDecodeError"),
        };
        let transcript = match payload.get("transcript") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        let detected = payload.get("language_code").and_then(Value::as_str).map(str::to_string);
        let request_id = payload.get("request_id").cloned().unwrap_or(Value::Null);
        *self.last_detected_language.lock() = detected.clone();
        *self.last_request_id.lock() = request_id.as_str().map(str::to_string);
        tracing::info!(
            "Sarvam STT ok ({} audio bytes -> {} chars, lang={})",
            audio.len(),
            transcript.chars().count(),
            detected.clone().unwrap_or_else(|| lang_field.clone())
        );
        json!({
            "success": true,
            "transcript": transcript,
            "language_code": detected,
            "language_probability": payload.get("language_probability").cloned().unwrap_or(Value::Null),
            "request_id": request_id,
            "engine": display,
            "engine_id": "sarvam",
        })
    }
}

#[async_trait]
impl TranscriptionEngine for SarvamEngine {
    fn engine_id(&self) -> &'static str {
        "sarvam"
    }
    fn display_name(&self) -> String {
        "Sarvam (Multilingual Cloud, Opt-In)".into()
    }
    fn is_ready(&self) -> bool {
        self.is_available()
    }
    fn is_cloud(&self) -> bool {
        true
    }
    fn status_info(&self) -> Value {
        let available = self.is_available();
        json!({
            "engine_id": self.engine_id(),
            "display_name": self.display_name(),
            "is_ready": available,
            "available": available,
            "streaming_type": self.streaming_type(),
            "is_local": false,
            "is_cloud": true,
            "requires_explicit_opt_in": true,
            "has_key": available,
            "unavailable_reason": if available { Value::Null } else { json!(UNAVAILABLE_REASON) },
            "model": self.model,
            "stt_url": self.stt_url,
            "default_language": self.default_language,
            "supported_languages": SARVAM_STT_LANGUAGES,
        })
    }

    async fn start_session(&self, language: Option<&str>) -> anyhow::Result<()> {
        let mut st = self.state.lock().await;
        st.buffer.clear();
        st.active = true;
        st.realtime = None;
        self.partials.clear();
        *self.split.lock() = (String::new(), String::new());
        if let Some(l) = language {
            *self.session_language.lock() = non_empty(Some(l));
        }
        // ST-2: opt-in realtime path; falls back to batch silently.
        if self.realtime_on() {
            if let Some(key) = self.get_api_key() {
                let lang = self.session_language.lock().clone().unwrap_or_else(|| self.default_language.clone());
                let url = self.realtime_url.clone().unwrap_or_else(realtime_url);
                let transport = self.realtime_transport.lock().take();
                let mut sess = SarvamRealtimeSession::new(&key, Some(&url), Some(&realtime_model()), &lang, transport, None);
                match sess.start().await {
                    Ok(()) => st.realtime = Some(sess),
                    Err(e) => tracing::warn!("Sarvam realtime unavailable, using batch: {e}"),
                }
            }
        }
        Ok(())
    }

    async fn feed_audio(&self, chunk: &[u8]) -> anyhow::Result<()> {
        let mut st = self.state.lock().await;
        if !st.active {
            return Ok(());
        }
        if let Some(sess) = st.realtime.as_mut() {
            match sess.send_pcm(chunk).await {
                Ok(()) => {
                    for ev in sess.poll().await {
                        *self.split.lock() = (ev.confirmed.clone(), ev.tentative.clone());
                        self.partials.push(PartialItem::Split {
                            kind: Some(ev.kind),
                            text: ev.text,
                            confirmed: ev.confirmed,
                            tentative: ev.tentative,
                        });
                    }
                }
                Err(e) => {
                    tracing::warn!("Sarvam realtime feed failed, buffering batch fallback: {e}");
                    st.realtime = None;
                    st.buffer.extend_from_slice(chunk);
                }
            }
            return Ok(());
        }
        st.buffer.extend_from_slice(chunk);
        Ok(())
    }

    async fn end_session(&self, language: Option<&str>) -> anyhow::Result<String> {
        let (realtime, buf) = {
            let mut st = self.state.lock().await;
            st.active = false;
            (st.realtime.take(), std::mem::take(&mut st.buffer))
        };
        if let Some(mut sess) = realtime {
            let text = sess.finish().await;
            *self.session_language.lock() = None;
            return Ok(text);
        }
        if buf.is_empty() {
            return Ok(String::new());
        }
        let lang = match language {
            Some(l) => Some(l.to_string()),
            None => self.session_language.lock().clone(),
        };
        *self.session_language.lock() = None;
        let res = self.transcribe_bytes(&buf, lang.as_deref(), "audio.wav").await;
        if res["success"] != Value::Bool(true) {
            anyhow::bail!("{}", res["error"].as_str().unwrap_or("Sarvam transcription failed."));
        }
        Ok(res["transcript"].as_str().unwrap_or("").to_string())
    }

    async fn cancel_session(&self) {
        let realtime = {
            let mut st = self.state.lock().await;
            st.active = false;
            st.buffer.clear();
            st.realtime.take()
        };
        // Dropping the realtime session closes its socket without a final.
        drop(realtime);
        *self.session_language.lock() = None;
        self.partials.clear();
    }

    fn pop_partial(&self) -> Option<PartialItem> {
        self.partials.pop()
    }
    fn drain_partials(&self) -> Vec<PartialItem> {
        self.partials.drain()
    }
    fn last_split(&self) -> (Option<String>, Option<String>) {
        let s = self.split.lock();
        (Some(s.0.clone()), Some(s.1.clone()))
    }
    fn last_detected_language(&self) -> Option<String> {
        self.last_detected_language.lock().clone()
    }
}
