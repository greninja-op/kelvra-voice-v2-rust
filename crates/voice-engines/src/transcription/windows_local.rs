//! Port of `src/transcription/windows_local.py` (Mode B, on-device).
//!
//! Streaming: a growing utterance buffer is re-decoded about every second of
//! new audio (capped at the last 30 s), and the successive hypotheses of that
//! same growing audio feed LocalAgreement, so the `confirmed` prefix grows
//! while the `tentative` tail is still moving. Decodes run on the blocking
//! pool and no lock is held across a decode. The final pass transcribes the
//! full utterance. `open_stream` gives each stream private state
//! ([`crate::streaming::LocalRedecodeStream`]); the shared
//! `start_session/feed_audio/end_session` path uses the same core.
//!
//! Difference from Python (deliberate): Python returned the canned sentence
//! "Local dictation captured successfully on Windows engine." when no model was
//! installed. Here, without a backend, partials are not produced and
//! `end_session` / `transcribe_one_shot` return an error naming the reason.
use super::local_backends::{self, LocalAsrBackend, LocalBackendKind};
use super::{PartialItem, PartialQueue, TranscriptionEngine};
use crate::audio::{decode_to_pcm16k_mono_typed, pcm16le_to_f32, sniff_container, AudioContainer, DecodeError};
use crate::streaming::{LocalRedecodeStream, RedecodeConfig, StreamSession, UtteranceCore};
use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use voice_config::Config;

/// Optional streaming VAD advanced on the same audio (Python `self.vad` duck type).
pub trait StreamingVad: Send {
    fn start_listening(&mut self);
    /// Returns true when an utterance endpoint fired.
    fn process_pcm_bytes(&mut self, pcm: &[u8]) -> bool;
}

#[derive(Default)]
struct LocalState {
    active: bool,
    core: UtteranceCore,
}

pub struct WindowsLocalEngine {
    pub model_name: String,
    pub cache_dir: PathBuf,
    backend: Option<Arc<dyn LocalAsrBackend>>,
    unavailable_reason: Option<String>,
    state: Mutex<LocalState>,
    split: parking_lot::Mutex<(String, String)>,
    vad: parking_lot::Mutex<Option<Box<dyn StreamingVad>>>,
    partials: PartialQueue,
}

fn default_cache_dir() -> PathBuf {
    let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".echoscribe").join("models")
}

/// Bytes from an upload or PCM chunk to 16 kHz mono samples for a local model.
/// Mirrors Python: container audio is decoded; anything that does not decode is
/// treated as raw 16-bit PCM (a RIFF prefix loses its 44-byte header). WebM/Opus
/// is reported, never guessed.
pub fn local_pcm_from_bytes(bytes: &[u8]) -> Result<Vec<f32>, DecodeError> {
    match decode_to_pcm16k_mono_typed(bytes, None) {
        Ok(s) => Ok(s),
        Err(DecodeError::OpusUnsupported) => Err(DecodeError::OpusUnsupported),
        Err(e) => {
            if sniff_container(bytes) == AudioContainer::WebM {
                return Err(e);
            }
            let raw = if bytes.starts_with(b"RIFF") && bytes.len() > 44 { &bytes[44..] } else { bytes };
            Ok(pcm16le_to_f32(raw))
        }
    }
}

impl WindowsLocalEngine {
    /// Probe the compiled-in backends against `Config::local_parakeet_dir`.
    pub fn from_config(cfg: &Config) -> Self {
        match local_backends::discover(cfg) {
            Ok(b) => Self::with_backend(b),
            Err(reason) => {
                tracing::info!("windows_local: {reason}");
                Self::unavailable(&reason)
            }
        }
    }

    /// Engine over an explicit backend (tests inject a scripted backend here).
    pub fn with_backend(backend: Arc<dyn LocalAsrBackend>) -> Self {
        Self::build(Some(backend), None)
    }

    pub fn unavailable(reason: &str) -> Self {
        Self::build(None, Some(reason.to_string()))
    }

    fn build(backend: Option<Arc<dyn LocalAsrBackend>>, reason: Option<String>) -> Self {
        Self {
            model_name: "base.en".into(),
            cache_dir: default_cache_dir(),
            backend,
            unavailable_reason: reason,
            state: Mutex::new(LocalState { active: false, core: UtteranceCore::new(RedecodeConfig::LOCAL) }),
            split: parking_lot::Mutex::new((String::new(), String::new())),
            vad: parking_lot::Mutex::new(None),
            partials: PartialQueue::default(),
        }
    }

    pub fn set_vad(&self, vad: Option<Box<dyn StreamingVad>>) {
        *self.vad.lock() = vad;
    }

    pub fn has_backend(&self) -> bool {
        self.backend.is_some()
    }

    pub fn unavailable_reason(&self) -> Option<&str> {
        self.unavailable_reason.as_deref()
    }

    fn backend_kind(&self) -> Option<LocalBackendKind> {
        self.backend.as_ref().map(|b| b.kind())
    }

    /// Python `_transcribe_buffer`: under 1000 bytes is silence (`""`).
    pub async fn transcribe_buffer(&self, bytes: &[u8]) -> anyhow::Result<String> {
        if bytes.len() < 1000 {
            return Ok(String::new());
        }
        let Some(backend) = self.backend.clone() else {
            anyhow::bail!(
                "{}",
                self.unavailable_reason.clone().unwrap_or_else(|| "No local speech model available.".into())
            );
        };
        let samples = local_pcm_from_bytes(bytes)?;
        let text = tokio::task::spawn_blocking(move || backend.transcribe(&samples)).await??;
        Ok(text.trim().to_string())
    }
}

#[async_trait]
impl TranscriptionEngine for WindowsLocalEngine {
    fn engine_id(&self) -> &'static str {
        "windows_local"
    }
    fn display_name(&self) -> String {
        format!("OpenAI Whisper ({})", self.model_name)
    }
    fn is_ready(&self) -> bool {
        self.backend.is_some()
    }
    fn is_cloud(&self) -> bool {
        false
    }
    fn status_info(&self) -> Value {
        json!({
            "engine_id": self.engine_id(),
            "display_name": self.display_name(),
            "is_ready": self.is_ready(),
            "streaming_type": self.streaming_type(),
            "cache_dir": self.cache_dir.to_string_lossy(),
            "model_name": self.model_name,
            "has_faster_whisper": self.backend_kind() == Some(LocalBackendKind::Whisper),
            "has_sherpa_onnx": self.backend_kind() == Some(LocalBackendKind::Sherpa),
            "available": self.is_ready(),
            "is_local": true,
            "local_backend": self.backend.as_ref().map(|b| b.name()),
            "unavailable_reason": self.unavailable_reason,
        })
    }

    async fn start_session(&self, _language: Option<&str>) -> anyhow::Result<()> {
        {
            let mut st = self.state.lock();
            st.core.reset();
            st.active = true;
        }
        self.partials.clear();
        *self.split.lock() = (String::new(), String::new());
        if let Some(v) = self.vad.lock().as_mut() {
            v.start_listening();
        }
        Ok(())
    }

    async fn feed_audio(&self, chunk: &[u8]) -> anyhow::Result<()> {
        let job = {
            let mut st = self.state.lock();
            if !st.active {
                return Ok(());
            }
            st.core.push(chunk);
            st.core.take_job()
        };
        if let Some(v) = self.vad.lock().as_mut() {
            v.process_pcm_bytes(chunk);
        }
        let Some(job) = job else { return Ok(()) };
        if self.backend.is_none() {
            // Honest: no model, no partials. end_session reports the reason.
            return Ok(());
        }
        // The state lock is released here: the decode runs on the blocking pool.
        let hyp = match self.transcribe_buffer(&job.pcm).await {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!("windows_local window transcription failed: {e}");
                String::new()
            }
        };
        let item = self.state.lock().core.apply(&job, &hyp);
        if let Some(item) = item {
            if let PartialItem::Split { confirmed, tentative, .. } = &item {
                *self.split.lock() = (confirmed.clone(), tentative.clone());
            }
            self.partials.push(item);
        }
        Ok(())
    }

    async fn end_session(&self, _language: Option<&str>) -> anyhow::Result<String> {
        let source = {
            let mut st = self.state.lock();
            st.active = false;
            let src = st.core.take_audio();
            st.core.reset();
            src
        };
        if source.is_empty() {
            return Ok(String::new());
        }
        self.transcribe_buffer(&source).await
    }

    async fn cancel_session(&self) {
        {
            let mut st = self.state.lock();
            st.active = false;
            st.core.reset();
        }
        self.partials.clear();
    }

    fn open_stream(&self, _language: Option<&str>) -> Option<anyhow::Result<Box<dyn StreamSession>>> {
        Some(match self.backend.clone() {
            Some(b) => Ok(Box::new(LocalRedecodeStream::new(b, self.display_name(), RedecodeConfig::LOCAL))
                as Box<dyn StreamSession>),
            None => Err(anyhow::anyhow!(
                "{}",
                self.unavailable_reason.clone().unwrap_or_else(|| "No local speech model available.".into())
            )),
        })
    }

    fn supports_one_shot(&self) -> bool {
        true
    }

    async fn transcribe_one_shot(&self, audio: &[u8]) -> anyhow::Result<String> {
        self.transcribe_buffer(audio).await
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
}
