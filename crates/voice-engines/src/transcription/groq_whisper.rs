//! Port of `src/transcription/groq_whisper.py`: Groq Cloud Whisper Large v3 Turbo.
//! Explicit opt-in cloud engine; container uploads (webm/ogg/wav) are sent
//! unchanged, raw PCM is wrapped as 16 kHz mono 16-bit WAV.
//!
//! Groq has no streaming speech-to-text API. Streaming here is incremental
//! re-decode (`streaming_type = "redecode"`): while a stream is open the
//! growing utterance is re-uploaded about every 1.8 s (one request in flight,
//! skipped when nothing new arrived or no voice energy yet), and the final is
//! one decode of the full utterance. Every request counts against the Groq
//! quota and is recorded in the usage tracker.
use super::groq_usage::GroqUsageTracker;
use super::{clamp_hint, PartialItem, PartialQueue, TranscriptionEngine, VocabularyHint};
use crate::audio::{sniff_container, wav_from_pcm16, AudioContainer};
use crate::streaming::{default_redecode_interval, BatchDecoder, CloudRedecodeStream, DecodeFuture, RedecodeConfig, StreamSession};
use crate::util::{env_non_empty, http_client, prefix_chars, round1};
use crate::Endpoints;
use async_trait::async_trait;
use reqwest::multipart::{Form, Part};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Mutex as AsyncMutex;
use voice_config::{Config, CredentialVault};

pub const DEFAULT_GROQ_MODEL: &str = "whisper-large-v3-turbo";

#[derive(Default)]
struct GroqState {
    active: bool,
    buffer: Vec<u8>,
}

pub struct GroqWhisperEngine {
    pub vault: Arc<CredentialVault>,
    pub model: String,
    pub usage: Arc<GroqUsageTracker>,
    api_base: String,
    read_env: bool,
    client: reqwest::Client,
    state: AsyncMutex<GroqState>,
    partials: PartialQueue,
    redecode_interval: parking_lot::Mutex<Duration>,
    hint: parking_lot::Mutex<Option<Arc<dyn VocabularyHint>>>,
}

impl GroqWhisperEngine {
    pub fn new(cfg: Arc<Config>, vault: Arc<CredentialVault>, endpoints: &Endpoints) -> Self {
        Self {
            vault,
            model: DEFAULT_GROQ_MODEL.to_string(),
            usage: Arc::new(GroqUsageTracker::in_data_dir(&cfg.paths.data_dir)),
            api_base: endpoints.groq_api_base.trim_end_matches('/').to_string(),
            read_env: true,
            client: http_client(),
            state: AsyncMutex::new(GroqState::default()),
            partials: PartialQueue::default(),
            redecode_interval: parking_lot::Mutex::new(default_redecode_interval()),
            hint: parking_lot::Mutex::new(None),
        }
    }

    /// Install the vocabulary-hint provider (server wires this over the dictionary).
    pub fn set_vocabulary_hint(&self, hint: Arc<dyn VocabularyHint>) {
        *self.hint.lock() = Some(hint);
    }

    /// Resolve and clamp the Whisper `prompt` hint for a language scope.
    fn resolve_hint(&self, language: Option<&str>) -> Option<String> {
        let provider = self.hint.lock().clone();
        clamp_hint(provider.and_then(|p| p.hint(language)))
    }

    /// Ignore `GROQ_API_KEY` (tests use the vault only).
    pub fn without_env_key(mut self) -> Self {
        self.read_env = false;
        self
    }

    /// Vault `groq`, then env `GROQ_API_KEY`. Backend use only.
    pub fn get_api_key(&self) -> Option<String> {
        if let Some(k) = self.vault.get_key("groq") {
            let k = k.trim();
            if !k.is_empty() {
                return Some(k.to_string());
            }
        }
        if self.read_env {
            return env_non_empty("GROQ_API_KEY");
        }
        None
    }

    pub fn masked_key(&self) -> String {
        self.vault.get_masked_key("groq")
    }

    /// `GET /api/transcription/groq/status` body (needs the registry's active id).
    pub fn groq_status(&self, active_engine_id: &str) -> Value {
        json!({
            "configured": self.get_api_key().is_some(),
            "active": active_engine_id == "groq_whisper",
            "masked_key": self.masked_key(),
            "model": self.model,
        })
    }

    /// Validate a key against `{base}/models` (8 s). Returns `{valid, message}`.
    pub async fn validate_api_key(&self, api_key: &str) -> Value {
        let key = api_key.trim();
        if key.is_empty() {
            return json!({"valid": false, "message": "API key cannot be empty."});
        }
        if !key.starts_with("gsk_") {
            return json!({"valid": false, "message": "Invalid Groq API key format (must start with 'gsk_')."});
        }
        let resp = self
            .client
            .get(format!("{}/models", self.api_base))
            .bearer_auth(key)
            .timeout(Duration::from_secs(8))
            .send()
            .await;
        match resp {
            Ok(r) => {
                let status = r.status().as_u16();
                if status == 200 {
                    json!({"valid": true, "message": "Groq API key verified successfully."})
                } else if status == 401 {
                    json!({"valid": false, "message": "Unauthorized: Invalid Groq API key."})
                } else {
                    let body = r.text().await.unwrap_or_default();
                    json!({"valid": false, "message": format!("Groq API returned HTTP {status}: {}", prefix_chars(&body, 100))})
                }
            }
            Err(e) => json!({"valid": false, "message": format!("Connection error reaching Groq: {}", e.without_url())}),
        }
    }

    /// Interval between re-decode requests while streaming (default
    /// [`default_redecode_interval`]).
    pub fn set_redecode_interval(&self, interval: Duration) {
        *self.redecode_interval.lock() = interval;
    }

    fn request_for(&self, language: Option<&str>) -> anyhow::Result<GroqRequest> {
        let Some(key) = self.get_api_key() else {
            anyhow::bail!("Groq API key not configured. Please add your key in Settings.");
        };
        Ok(GroqRequest {
            client: self.client.clone(),
            api_base: self.api_base.clone(),
            model: self.model.clone(),
            usage: self.usage.clone(),
            key,
            prompt: self.resolve_hint(language),
        })
    }

    /// Direct transcription (Python `transcribe_one_shot(audio, filename, language)`).
    /// `language = None` or `"auto"` omits the field (server-side detect).
    /// Container audio (WebM, Ogg, WAV, FLAC, MP3, MP4) is sent unchanged;
    /// anything else is taken as raw 16 kHz mono PCM16 and wrapped as WAV.
    pub async fn transcribe_with(&self, audio: &[u8], filename: &str, language: Option<&str>) -> anyhow::Result<String> {
        self.request_for(language)?.send(audio, filename, language).await
    }
}

/// One Groq transcription call; owns everything it needs, so it can run in
/// a background task.
#[derive(Clone)]
struct GroqRequest {
    client: reqwest::Client,
    api_base: String,
    model: String,
    usage: Arc<GroqUsageTracker>,
    key: String,
    /// Whisper `prompt` biasing hint (domain vocabulary), already clamped.
    prompt: Option<String>,
}

impl BatchDecoder for GroqRequest {
    fn decode_wav(&self, wav: Vec<u8>, language: Option<String>) -> DecodeFuture {
        let req = self.clone();
        Box::pin(async move { req.send(&wav, "speech.wav", Some(language.as_deref().unwrap_or("en"))).await })
    }
}

impl GroqRequest {
    async fn send(&self, audio: &[u8], filename: &str, language: Option<&str>) -> anyhow::Result<String> {
        let key = self.key.clone();
        let wrapped;
        let mut audio = audio;
        let (mime, fname): (&str, String) = match sniff_container(audio) {
            AudioContainer::Wav => ("audio/wav", "speech.wav".into()),
            AudioContainer::Ogg => ("audio/ogg", "speech.ogg".into()),
            AudioContainer::Flac => ("audio/flac", "speech.flac".into()),
            AudioContainer::Mp3 => ("audio/mpeg", "speech.mp3".into()),
            AudioContainer::Mp4 => ("audio/mp4", "speech.m4a".into()),
            AudioContainer::WebM => {
                ("audio/webm", if filename.is_empty() { "speech.webm".to_string() } else { filename.to_string() })
            }
            AudioContainer::Unknown => {
                // Raw PCM from a stream or the native capture buffer.
                wrapped = wav_from_pcm16(&audio[..audio.len() & !1], 16_000, 1);
                audio = &wrapped;
                ("audio/wav", "speech.wav".into())
            }
        };
        let part = Part::bytes(audio.to_vec()).file_name(fname).mime_str(mime)?;
        let mut form = Form::new()
            .part("file", part)
            .text("model", self.model.clone())
            .text("response_format", "verbose_json")
            .text("temperature", "0.0");
        if let Some(lang) = language {
            if lang != "auto" {
                form = form.text("language", lang.to_string());
            }
        }
        // Domain-vocabulary bias (Whisper `prompt`): omitted when empty.
        if let Some(prompt) = self.prompt.clone() {
            if !prompt.is_empty() {
                form = form.text("prompt", prompt);
            }
        }
        let t0 = Instant::now();
        let resp = self
            .client
            .post(format!("{}/audio/transcriptions", self.api_base))
            .bearer_auth(&key)
            .multipart(form)
            .timeout(Duration::from_secs(15))
            .send()
            .await;
        let resp = match resp {
            Ok(r) => r,
            Err(e) if e.is_timeout() => {
                tracing::error!("[Groq Cloud] Request timed out after 15s.");
                anyhow::bail!("Groq Cloud request timed out.");
            }
            Err(e) => {
                let e = e.without_url();
                tracing::error!("[Groq Cloud] Transcription failed: {e}");
                anyhow::bail!("Groq Cloud request failed: {e}");
            }
        };
        let elapsed_ms = round1(t0.elapsed().as_secs_f64() * 1000.0);
        let status = resp.status().as_u16();
        let headers: HashMap<String, String> = resp
            .headers()
            .iter()
            .filter_map(|(k, v)| v.to_str().ok().map(|s| (k.as_str().to_string(), s.to_string())))
            .collect();
        let body = resp.text().await.unwrap_or_default();
        if status == 200 {
            let payload: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
            let text = payload.get("text").and_then(Value::as_str).unwrap_or("").trim().to_string();
            let mut duration = payload.get("duration").and_then(Value::as_f64).unwrap_or(0.0);
            if duration <= 0.0 {
                duration = audio.len() as f64 / 32000.0;
            }
            let words = text.split_whitespace().count() as i64;
            self.usage.record_request(duration, words, Some(&headers));
            tracing::info!(
                "[Groq Cloud] Transcribed {} bytes in {elapsed_ms}ms ({duration:.1}s audio, {} chars)",
                audio.len(),
                text.len()
            );
            return Ok(text);
        }
        let err_msg = serde_json::from_str::<Value>(&body)
            .ok()
            .and_then(|v| v.get("error").and_then(|e| e.get("message")).and_then(Value::as_str).map(str::to_string))
            .unwrap_or(body);
        tracing::error!("[Groq Cloud] API error HTTP {status}");
        anyhow::bail!("Groq Cloud Error: {err_msg}")
    }
}

#[async_trait]
impl TranscriptionEngine for GroqWhisperEngine {
    fn engine_id(&self) -> &'static str {
        "groq_whisper"
    }
    fn display_name(&self) -> String {
        format!("Groq Cloud ({})", self.model)
    }
    fn is_ready(&self) -> bool {
        self.get_api_key().map(|k| k.starts_with("gsk_")).unwrap_or(false)
    }
    fn is_cloud(&self) -> bool {
        true
    }
    fn streaming_type(&self) -> &'static str {
        "redecode"
    }
    fn status_info(&self) -> Value {
        let key = self.get_api_key();
        json!({
            "engine_id": self.engine_id(),
            "display_name": self.display_name(),
            "is_ready": self.is_ready(),
            "streaming_type": self.streaming_type(),
            "has_api_key": key.is_some(),
            "masked_key": key.as_deref().map(|k| CredentialVault::mask_key(Some(k))).unwrap_or_default(),
            "model": self.model,
        })
    }

    async fn start_session(&self, _language: Option<&str>) -> anyhow::Result<()> {
        let mut st = self.state.lock().await;
        st.buffer.clear();
        st.active = true;
        Ok(())
    }

    async fn feed_audio(&self, chunk: &[u8]) -> anyhow::Result<()> {
        let mut st = self.state.lock().await;
        if st.active {
            st.buffer.extend_from_slice(chunk);
        }
        Ok(())
    }

    async fn end_session(&self, _language: Option<&str>) -> anyhow::Result<String> {
        let buf = {
            let mut st = self.state.lock().await;
            st.active = false;
            std::mem::take(&mut st.buffer)
        };
        if buf.is_empty() {
            return Ok(String::new());
        }
        // Raw PCM from feed_audio is wrapped as WAV by `send` (never labelled webm).
        self.transcribe_with(&buf, "", Some("en")).await
    }

    async fn cancel_session(&self) {
        let mut st = self.state.lock().await;
        st.active = false;
        st.buffer.clear();
        self.partials.clear();
    }

    fn supports_one_shot(&self) -> bool {
        true
    }

    /// Python defaults: filename `audio.webm`, language `en`.
    async fn transcribe_one_shot(&self, audio: &[u8]) -> anyhow::Result<String> {
        self.transcribe_with(audio, "audio.webm", Some("en")).await
    }

    fn pop_partial(&self) -> Option<PartialItem> {
        self.partials.pop()
    }
    fn drain_partials(&self) -> Vec<PartialItem> {
        self.partials.drain()
    }

    fn open_stream(&self, language: Option<&str>) -> Option<anyhow::Result<Box<dyn StreamSession>>> {
        Some(self.request_for(language).map(|req| {
            Box::new(CloudRedecodeStream::new(
                "groq_whisper",
                self.display_name(),
                Arc::new(req),
                Some(language.filter(|l| !l.is_empty()).unwrap_or("en").to_string()),
                *self.redecode_interval.lock(),
                RedecodeConfig::CLOUD,
            )) as Box<dyn StreamSession>
        }))
    }
}
