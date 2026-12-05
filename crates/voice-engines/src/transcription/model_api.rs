//! Port of `src/transcription/model_api.py` (Mode C).
//!
//! - `cloud` sub-mode: OpenAI `whisper-1` via `{openai_api_base}/audio/transcriptions`.
//! - `ollama` sub-mode: local Ollama daemon probe (`/api/tags`).
//!
//! Differences from Python (deliberate, no fake transcripts):
//! - Python returned "Model/API dictation completed (cloud mock session)." with
//!   no key, and "Cloud API transcription error: falling back to local." on API
//!   errors, as if they were transcripts. Both are errors here.
//! - Python's Ollama path sent a fixed prompt without any audio and returned the
//!   LLM reply as the transcript. Ollama cannot transcribe audio, so the ollama
//!   sub-mode returns an error from `end_session`; `check_ollama_alive` is kept.
use super::{clamp_hint, PartialItem, PartialQueue, TranscriptionEngine, VocabularyHint};
use crate::audio::{sniff_container, wav_from_pcm16, AudioContainer};
use crate::streaming::{default_redecode_interval, BatchDecoder, CloudRedecodeStream, DecodeFuture, RedecodeConfig, StreamSession};
use crate::util::http_client;
use crate::Endpoints;
use async_trait::async_trait;
use reqwest::multipart::{Form, Part};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex as AsyncMutex;
use voice_config::Config;

#[derive(Default)]
struct ApiState {
    active: bool,
    buffer: Vec<u8>,
}

pub struct ModelApiEngine {
    /// `cloud` or `ollama`.
    pub sub_mode: String,
    api_key: String,
    pub ollama_url: String,
    pub ollama_model: String,
    openai_api_base: String,
    client: reqwest::Client,
    state: AsyncMutex<ApiState>,
    partials: PartialQueue,
    redecode_interval: parking_lot::Mutex<Duration>,
    hint: parking_lot::Mutex<Option<Arc<dyn VocabularyHint>>>,
}

impl ModelApiEngine {
    pub fn from_config(cfg: &Config, endpoints: &Endpoints) -> Self {
        Self::new("cloud", Some(&cfg.openai_api_key), &endpoints.ollama_url, "llama3:8b", &endpoints.openai_api_base)
    }

    pub fn new(sub_mode: &str, api_key: Option<&str>, ollama_url: &str, ollama_model: &str, openai_api_base: &str) -> Self {
        Self {
            sub_mode: sub_mode.to_string(),
            api_key: api_key.unwrap_or("").to_string(),
            ollama_url: ollama_url.trim_end_matches('/').to_string(),
            ollama_model: ollama_model.to_string(),
            openai_api_base: openai_api_base.trim_end_matches('/').to_string(),
            client: http_client(),
            state: AsyncMutex::new(ApiState::default()),
            partials: PartialQueue::default(),
            redecode_interval: parking_lot::Mutex::new(default_redecode_interval()),
            hint: parking_lot::Mutex::new(None),
        }
    }

    /// Install the vocabulary-hint provider (cloud sub-mode only uses it).
    pub fn set_vocabulary_hint(&self, hint: Arc<dyn VocabularyHint>) {
        *self.hint.lock() = Some(hint);
    }

    fn resolve_hint(&self, language: Option<&str>) -> Option<String> {
        let provider = self.hint.lock().clone();
        clamp_hint(provider.and_then(|p| p.hint(language)))
    }

    /// Probe the local Ollama daemon (1.5 s timeout, never errors).
    pub async fn check_ollama_alive(&self) -> bool {
        match self
            .client
            .get(format!("{}/api/tags", self.ollama_url))
            .timeout(Duration::from_millis(1500))
            .send()
            .await
        {
            Ok(r) => r.status().as_u16() == 200,
            Err(_) => false,
        }
    }

    /// `GET /api/transcription/ollama/status` body.
    pub async fn ollama_status(&self) -> Value {
        let alive = self.check_ollama_alive().await;
        json!({
            "ollama_alive": alive,
            "ollama_url": self.ollama_url,
            "notice": if alive { "Ollama ready" } else { "Ollama not detected \u{2014} install from ollama.com" },
        })
    }

    fn cloud_request(&self) -> OpenAiRequest {
        self.cloud_request_for(None)
    }

    fn cloud_request_for(&self, language: Option<&str>) -> OpenAiRequest {
        OpenAiRequest {
            client: self.client.clone(),
            base: self.openai_api_base.clone(),
            key: self.api_key.clone(),
            prompt: self.resolve_hint(language),
        }
    }

    async fn transcribe_cloud(&self, audio: Vec<u8>) -> anyhow::Result<String> {
        // Raw PCM from feed_audio becomes a real WAV; container bytes pass through.
        let audio = if sniff_container(&audio) == AudioContainer::Unknown {
            wav_from_pcm16(&audio[..audio.len() & !1], 16_000, 1)
        } else {
            audio
        };
        self.cloud_request().send(audio).await
    }

    /// Interval between re-decode requests while streaming.
    pub fn set_redecode_interval(&self, interval: Duration) {
        *self.redecode_interval.lock() = interval;
    }
}

/// One OpenAI `whisper-1` call, owned so it can run in a background task.
#[derive(Clone)]
struct OpenAiRequest {
    client: reqwest::Client,
    base: String,
    key: String,
    /// Whisper `prompt` biasing hint (domain vocabulary), already clamped.
    prompt: Option<String>,
}

impl OpenAiRequest {
    async fn send(&self, audio: Vec<u8>) -> anyhow::Result<String> {
        let part = Part::bytes(audio).file_name("audio.wav").mime_str("audio/wav")?;
        let mut form = Form::new().part("file", part).text("model", "whisper-1");
        if let Some(prompt) = self.prompt.clone() {
            if !prompt.is_empty() {
                form = form.text("prompt", prompt);
            }
        }
        let resp = self
            .client
            .post(format!("{}/audio/transcriptions", self.base))
            .bearer_auth(&self.key)
            .multipart(form)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("Cloud Whisper API request failed: {}", e.without_url()))?;
        let status = resp.status().as_u16();
        if status == 200 {
            let v: Value = resp.json().await?;
            return Ok(v.get("text").and_then(Value::as_str).unwrap_or("").trim().to_string());
        }
        tracing::warn!("Cloud Whisper API returned HTTP {status}");
        anyhow::bail!("Cloud Whisper API returned HTTP {status}")
    }
}

impl BatchDecoder for OpenAiRequest {
    fn decode_wav(&self, wav: Vec<u8>, _language: Option<String>) -> DecodeFuture {
        let req = self.clone();
        Box::pin(async move { req.send(wav).await })
    }
}

#[async_trait]
impl TranscriptionEngine for ModelApiEngine {
    fn engine_id(&self) -> &'static str {
        "model_api"
    }
    fn display_name(&self) -> String {
        if self.sub_mode == "ollama" {
            format!("Model/API (Ollama: {})", self.ollama_model)
        } else {
            "Model/API (Cloud Whisper)".into()
        }
    }
    fn is_ready(&self) -> bool {
        if self.sub_mode == "cloud" {
            !self.api_key.is_empty() && !self.api_key.starts_with("mock")
        } else {
            true
        }
    }
    fn is_cloud(&self) -> bool {
        self.sub_mode == "cloud"
    }
    fn streaming_type(&self) -> &'static str {
        if self.sub_mode == "cloud" {
            "redecode"
        } else {
            "chunked"
        }
    }
    fn status_info(&self) -> Value {
        json!({
            "engine_id": self.engine_id(),
            "display_name": self.display_name(),
            "sub_mode": self.sub_mode,
            "is_ready": self.is_ready(),
            "streaming_type": self.streaming_type(),
            "has_api_key": !self.api_key.is_empty(),
            "ollama_url": self.ollama_url,
            "ollama_model": self.ollama_model,
        })
    }

    async fn start_session(&self, _language: Option<&str>) -> anyhow::Result<()> {
        let mut st = self.state.lock().await;
        st.buffer.clear();
        st.active = true;
        self.partials.clear();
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
        if self.sub_mode == "cloud" {
            if !self.is_ready() {
                anyhow::bail!("OpenAI API key not configured (OPENAI_API_KEY); Model/API cloud cannot transcribe.");
            }
            return self.transcribe_cloud(buf).await;
        }
        anyhow::bail!("Ollama sub-mode cannot transcribe audio (Ollama serves text models only).")
    }

    async fn cancel_session(&self) {
        let mut st = self.state.lock().await;
        st.active = false;
        st.buffer.clear();
        self.partials.clear();
    }

    fn open_stream(&self, language: Option<&str>) -> Option<anyhow::Result<Box<dyn StreamSession>>> {
        if self.sub_mode != "cloud" {
            return Some(Err(anyhow::anyhow!("Ollama sub-mode cannot transcribe audio (Ollama serves text models only).")));
        }
        if !self.is_ready() {
            return Some(Err(anyhow::anyhow!(
                "OpenAI API key not configured (OPENAI_API_KEY); Model/API cloud cannot transcribe."
            )));
        }
        Some(Ok(Box::new(CloudRedecodeStream::new(
            "model_api",
            self.display_name(),
            Arc::new(self.cloud_request_for(language)),
            None,
            *self.redecode_interval.lock(),
            RedecodeConfig::CLOUD,
        ))))
    }

    fn pop_partial(&self) -> Option<PartialItem> {
        self.partials.pop()
    }
    fn drain_partials(&self) -> Vec<PartialItem> {
        self.partials.drain()
    }
}
