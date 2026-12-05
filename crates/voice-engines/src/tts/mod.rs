//! Port of `src/tts/`: Piper (local), Deepgram Aura (cloud), Sarvam Bulbul (cloud)
//! and the [`TtsManager`] with fallback, persistence and barge-in cancellation.
pub mod deepgram;
pub mod manager;
pub mod piper;
pub mod sarvam;

use async_trait::async_trait;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::Notify;

pub use deepgram::{DeepgramEngine, DEEPGRAM_AURA_VOICES, DEFAULT_AURA_VOICE};
pub use manager::TtsManager;
pub use piper::{PiperEngine, DEFAULT_PIPER_VOICE_ID, PIPER_VOICE_CATALOG};
pub use sarvam::{SarvamTtsEngine, DEFAULT_SARVAM_SPEAKER, SARVAM_BULBUL_SPEAKERS, SARVAM_TTS_LANGUAGES};

/// TTS failure. `Cancelled` mirrors Python `TTSSynthesisCancelled` (HTTP 409);
/// `Invalid` mirrors `ValueError` (HTTP 400); `Failed` is everything else (HTTP 500).
#[derive(Debug, Clone, thiserror::Error)]
pub enum TtsError {
    #[error("{0}")]
    Cancelled(String),
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Failed(String),
}

impl TtsError {
    pub fn is_cancelled(&self) -> bool {
        matches!(self, TtsError::Cancelled(_))
    }
    /// Suggested HTTP status for the server.
    pub fn http_status(&self) -> u16 {
        match self {
            TtsError::Cancelled(_) => 409,
            TtsError::Invalid(_) => 400,
            TtsError::Failed(_) => 500,
        }
    }
}

/// Common engine interface (Python `BaseTTSEngine`).
#[async_trait]
pub trait TtsEngine: Send + Sync {
    fn engine_id(&self) -> &'static str;
    fn display_name(&self) -> &'static str;
    fn is_local(&self) -> bool;
    fn is_available(&self) -> bool;
    fn get_available_voices(&self) -> Vec<Value>;
    /// Synthesize to audio bytes (WAV for Piper/Sarvam, linear16 from Deepgram).
    /// `language` is used by Sarvam only.
    async fn synthesize(&self, text: &str, voice_id: Option<&str>, language: Option<&str>) -> Result<Vec<u8>, TtsError>;
    /// Same as [`TtsEngine::synthesize`] with the manager's stop state, for
    /// engines that can check it mid-render (Piper). Default ignores it.
    async fn synthesize_cancellable(
        &self,
        text: &str,
        voice_id: Option<&str>,
        language: Option<&str>,
        _stop: &TtsStopState,
    ) -> Result<Vec<u8>, TtsError> {
        self.synthesize(text, voice_id, language).await
    }
}

/// Shared barge-in stop state (Python `_stop_event` + `_synthesis_active`).
///
/// One-shot per synthesis window: a stop requested while idle is discarded at the
/// next synthesis start, so a stale mic-start can never cancel a later announcement.
#[derive(Default)]
pub struct TtsStopState {
    flag: AtomicBool,
    active: AtomicBool,
    notify: Notify,
}

impl TtsStopState {
    /// Body of `POST /api/tts/stop` (minus `success`/`note`):
    /// `{cancel_requested: true, synthesis_active, stopped}`.
    pub fn request_stop(&self) -> Value {
        let was_active = self.active.load(Ordering::SeqCst);
        self.flag.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
        if was_active {
            tracing::info!("[TTS] Stop requested during active synthesis (barge-in).");
        }
        json!({"cancel_requested": true, "synthesis_active": was_active, "stopped": was_active})
    }

    pub fn synthesis_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    pub fn stop_pending(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    pub(crate) fn clear(&self) {
        self.flag.store(false, Ordering::SeqCst);
    }

    pub(crate) fn set_active(&self, v: bool) {
        self.active.store(v, Ordering::SeqCst);
    }

    /// Consume a pending stop and report cancellation at `stage`.
    pub(crate) fn check(&self, stage: &str) -> Result<(), TtsError> {
        if self.flag.swap(false, Ordering::SeqCst) {
            tracing::info!("[TTS] Synthesis cancelled at stage '{stage}' (barge-in stop).");
            return Err(TtsError::Cancelled(format!("TTS stop requested (barge-in) at stage '{stage}'.")));
        }
        Ok(())
    }

    /// Run `fut`, aborting it (drop, which kills a Piper child process) if a stop arrives.
    pub(crate) async fn guard<F>(&self, stage: &str, fut: F) -> Result<Vec<u8>, TtsError>
    where
        F: std::future::Future<Output = Result<Vec<u8>, TtsError>>,
    {
        let notified = self.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        self.check(stage)?;
        tokio::select! {
            biased;
            r = fut => r,
            _ = &mut notified => {
                self.clear();
                tracing::info!("[TTS] Synthesis cancelled during '{stage}' (barge-in stop).");
                Err(TtsError::Cancelled(format!("TTS stop requested (barge-in) during {stage}.")))
            }
        }
    }
}

/// Cloneable handle for callers that must stop TTS without owning the manager
/// (mic-start, VAD barge, tests).
pub type TtsStopHandle = Arc<TtsStopState>;
