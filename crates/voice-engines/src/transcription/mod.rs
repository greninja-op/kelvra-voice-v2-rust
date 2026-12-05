//! Port of `src/transcription/` (base.py + `__init__.py`).
//!
//! [`TranscriptionEngine`] is the swappable STT interface. Python's
//! `stream_transcript()` async iterator is replaced by the non-blocking
//! [`TranscriptionEngine::pop_partial`] / [`TranscriptionEngine::drain_partials`],
//! which is how `server.py` actually consumed partials (`partial_queue.get_nowait`).
pub mod groq_usage;
pub mod groq_whisper;
pub mod local_backends;
pub mod macos_native;
pub mod model_api;
pub mod sarvam;
pub mod windows_local;

use async_trait::async_trait;
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::Arc;
use voice_config::{Config, CredentialVault};

pub use groq_usage::GroqUsageTracker;
pub use groq_whisper::GroqWhisperEngine;
pub use local_backends::LocalAsrBackend;
pub use macos_native::MacOSNativeEngine;
pub use model_api::ModelApiEngine;
pub use sarvam::SarvamEngine;
pub use windows_local::{StreamingVad, WindowsLocalEngine};

use crate::streaming::{EngineLeases, StreamSession};
use crate::Endpoints;

/// One queued partial. Serialises exactly like the Python queue items: a plain
/// string, or a dict `{text, confirmed, tentative}` (Sarvam realtime adds `type`).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum PartialItem {
    Text(String),
    Split {
        #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
        kind: Option<String>,
        text: String,
        confirmed: String,
        tentative: String,
    },
}

impl PartialItem {
    pub fn text(&self) -> &str {
        match self {
            PartialItem::Text(t) => t,
            PartialItem::Split { text, .. } => text,
        }
    }
    pub fn confirmed(&self) -> Option<&str> {
        match self {
            PartialItem::Text(_) => None,
            PartialItem::Split { confirmed, .. } => Some(confirmed),
        }
    }
    pub fn tentative(&self) -> Option<&str> {
        match self {
            PartialItem::Text(_) => None,
            PartialItem::Split { tentative, .. } => Some(tentative),
        }
    }
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// Supplies a Whisper `prompt` biasing hint (domain vocabulary) for cloud
/// engines. Implemented by the server over the correction dictionary; the
/// engine passes the string through as the `prompt` form field.
pub trait VocabularyHint: Send + Sync {
    /// Hint text for a language scope, or `None` when there is nothing to bias.
    fn hint(&self, language: Option<&str>) -> Option<String>;
}

/// Hard cap for a Whisper `prompt` (~200 tokens). Trimmed on a word boundary.
pub const MAX_HINT_CHARS: usize = 800;

/// Clamp a hint to [`MAX_HINT_CHARS`] on a whitespace boundary; `None`/empty
/// stays `None`.
pub fn clamp_hint(hint: Option<String>) -> Option<String> {
    let h = hint?;
    let h = h.trim();
    if h.is_empty() {
        return None;
    }
    if h.chars().count() <= MAX_HINT_CHARS {
        return Some(h.to_string());
    }
    let mut out = String::new();
    for word in h.split_whitespace() {
        if out.chars().count() + word.chars().count() + 1 > MAX_HINT_CHARS {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    if out.is_empty() {
        Some(h.chars().take(MAX_HINT_CHARS).collect())
    } else {
        Some(out)
    }
}

/// Thread-safe FIFO of partials (Python `asyncio.Queue`).
#[derive(Debug, Default)]
pub struct PartialQueue(Mutex<VecDeque<PartialItem>>);

impl PartialQueue {
    pub fn push(&self, item: PartialItem) {
        self.0.lock().push_back(item);
    }
    pub fn pop(&self) -> Option<PartialItem> {
        self.0.lock().pop_front()
    }
    pub fn drain(&self) -> Vec<PartialItem> {
        self.0.lock().drain(..).collect()
    }
    pub fn clear(&self) {
        self.0.lock().clear();
    }
    pub fn is_empty(&self) -> bool {
        self.0.lock().is_empty()
    }
}

/// Swappable speech-to-text engine (Python `TranscriptionEngine`).
#[async_trait]
pub trait TranscriptionEngine: Send + Sync {
    /// `windows_local` | `macos_native` | `model_api` | `sarvam` | `groq_whisper`
    fn engine_id(&self) -> &'static str;
    fn display_name(&self) -> String;
    fn is_ready(&self) -> bool;
    /// `smooth` (per-token partials), `chunked` (window re-decodes of the
    /// growing utterance, on-device) or `redecode` (periodic re-upload of the
    /// growing utterance to a batch-only cloud API).
    fn streaming_type(&self) -> &'static str {
        "chunked"
    }
    /// True when audio leaves the machine (blocked under local-only mode).
    fn is_cloud(&self) -> bool;
    /// Diagnostic metadata (same keys as the Python `status_info`).
    fn status_info(&self) -> Value {
        base_status_info(self)
    }
    /// Arm a new utterance. `language` is honoured only by Sarvam.
    async fn start_session(&self, language: Option<&str>) -> anyhow::Result<()>;
    async fn feed_audio(&self, chunk: &[u8]) -> anyhow::Result<()>;
    /// Finalise and return the raw transcript.
    async fn end_session(&self, language: Option<&str>) -> anyhow::Result<String>;
    /// Engines with a direct one-shot path (Python `hasattr(engine, "transcribe_one_shot")`).
    fn supports_one_shot(&self) -> bool {
        false
    }
    async fn transcribe_one_shot(&self, _audio: &[u8]) -> anyhow::Result<String> {
        anyhow::bail!("{} has no one-shot path", self.engine_id())
    }
    /// Non-blocking pop of one queued partial.
    fn pop_partial(&self) -> Option<PartialItem>;
    /// Non-blocking drain of every queued partial.
    fn drain_partials(&self) -> Vec<PartialItem>;
    /// `(last_confirmed, last_tentative)` for ST engines; `(None, None)` otherwise.
    fn last_split(&self) -> (Option<String>, Option<String>) {
        (None, None)
    }
    /// Python `_last_detected_language` (Sarvam only).
    fn last_detected_language(&self) -> Option<String> {
        None
    }
    /// A private per-utterance streaming session. `None` means the engine has
    /// no private session type; the facade then leases the shared engine
    /// exclusively (see [`crate::streaming::SharedEngineSession`]).
    /// `Some(Err)` means the engine cannot stream right now (no model, no key).
    fn open_stream(&self, _language: Option<&str>) -> Option<anyhow::Result<Box<dyn StreamSession>>> {
        None
    }
    /// Drop the shared session without producing a transcript or uploading.
    async fn cancel_session(&self) {
        let _ = self.drain_partials();
    }
}

/// The four base keys from `base.py` `status_info`.
pub fn base_status_info<E: TranscriptionEngine + ?Sized>(e: &E) -> Value {
    json!({
        "engine_id": e.engine_id(),
        "display_name": e.display_name(),
        "is_ready": e.is_ready(),
        "streaming_type": e.streaming_type(),
    })
}

/// Auto-detect the default engine for this OS (`select_default_engine`).
pub fn select_default_engine() -> &'static str {
    select_default_engine_for(std::env::consts::OS)
}

/// Same rule with an explicit OS name (`macos`/`Darwin` -> macos_native, everything else -> windows_local).
pub fn select_default_engine_for(os: &str) -> &'static str {
    match os.to_ascii_lowercase().as_str() {
        "macos" | "darwin" => "macos_native",
        _ => "windows_local",
    }
}

/// The five concrete engines, typed, for routes that need engine-specific calls
/// (Groq key validation and usage, Sarvam transcribe_bytes, Ollama probe).
#[derive(Clone)]
pub struct RegistryParts {
    pub windows_local: Arc<WindowsLocalEngine>,
    pub macos_native: Arc<MacOSNativeEngine>,
    pub model_api: Arc<ModelApiEngine>,
    pub sarvam: Arc<SarvamEngine>,
    pub groq_whisper: Arc<GroqWhisperEngine>,
}

impl RegistryParts {
    pub fn from_config(cfg: Arc<Config>, vault: Arc<CredentialVault>, endpoints: &Endpoints) -> Self {
        Self {
            windows_local: Arc::new(WindowsLocalEngine::from_config(&cfg)),
            macos_native: Arc::new(MacOSNativeEngine::from_config(&cfg)),
            model_api: Arc::new(ModelApiEngine::from_config(&cfg, endpoints)),
            sarvam: Arc::new(SarvamEngine::new(cfg.clone(), vault.clone(), endpoints)),
            groq_whisper: Arc::new(GroqWhisperEngine::new(cfg, vault, endpoints)),
        }
    }
}

struct Selection {
    preference: String,
    active_engine_id: &'static str,
}

/// Active engine + user override (Python `EngineRegistry`). Not a singleton:
/// the server owns one instance.
pub struct EngineRegistry {
    pub parts: RegistryParts,
    order: Vec<(&'static str, Arc<dyn TranscriptionEngine>)>,
    sel: Mutex<Selection>,
    /// Exclusive use of engines streamed through their shared state.
    pub leases: EngineLeases,
}

impl EngineRegistry {
    pub fn new(cfg: Arc<Config>, vault: Arc<CredentialVault>, endpoints: &Endpoints, default_preference: &str) -> Self {
        Self::from_parts(RegistryParts::from_config(cfg, vault, endpoints), default_preference)
    }

    pub fn from_parts(parts: RegistryParts, default_preference: &str) -> Self {
        // Local-first: "auto" resolves only to on-device engines. Sarvam and Groq
        // are explicit opt-in options, never the default.
        let order: Vec<(&'static str, Arc<dyn TranscriptionEngine>)> = vec![
            ("windows_local", parts.windows_local.clone()),
            ("macos_native", parts.macos_native.clone()),
            ("model_api", parts.model_api.clone()),
            ("sarvam", parts.sarvam.clone()),
            ("groq_whisper", parts.groq_whisper.clone()),
        ];
        let reg = Self {
            parts,
            order,
            sel: Mutex::new(Selection { preference: default_preference.to_string(), active_engine_id: "windows_local" }),
            leases: EngineLeases::default(),
        };
        let resolved = reg.resolve_engine_id(default_preference);
        reg.sel.lock().active_engine_id = resolved;
        reg
    }

    fn resolve_engine_id(&self, pref: &str) -> &'static str {
        if pref == "auto" {
            let auto_id = select_default_engine();
            if auto_id == "macos_native" && !self.parts.macos_native.is_ready() {
                return "windows_local";
            }
            return auto_id;
        }
        self.order.iter().find(|(id, _)| *id == pref).map(|(id, _)| *id).unwrap_or("windows_local")
    }

    pub fn preference(&self) -> String {
        self.sel.lock().preference.clone()
    }

    pub fn active_engine_id(&self) -> &'static str {
        self.sel.lock().active_engine_id
    }

    /// Force the active id without changing the preference (test hook, mirrors
    /// Python tests assigning `registry.active_engine_id`).
    pub fn force_active_engine_id(&self, engine_id: &str) {
        if let Some((id, _)) = self.order.iter().find(|(id, _)| *id == engine_id) {
            self.sel.lock().active_engine_id = id;
        }
    }

    pub fn get(&self, engine_id: &str) -> Option<Arc<dyn TranscriptionEngine>> {
        self.order.iter().find(|(id, _)| *id == engine_id).map(|(_, e)| e.clone())
    }

    pub fn get_active_engine(&self) -> Arc<dyn TranscriptionEngine> {
        let id = self.active_engine_id();
        self.get(id).unwrap_or_else(|| self.parts.windows_local.clone())
    }

    /// Python `get_engine(engine_id)`: engine by id, else the active one.
    pub fn get_engine(&self, engine_id: Option<&str>) -> Arc<dyn TranscriptionEngine> {
        engine_id.and_then(|id| self.get(id)).unwrap_or_else(|| self.get_active_engine())
    }

    /// `POST /api/transcription/engine/select` body.
    pub fn set_engine(&self, engine_id: &str) -> Value {
        let resolved = self.resolve_engine_id(engine_id);
        {
            let mut s = self.sel.lock();
            s.preference = engine_id.to_string();
            s.active_engine_id = resolved;
        }
        let active = self.get_active_engine();
        tracing::info!("Switched active transcription engine to {}", active.display_name());
        json!({
            "success": true,
            "preference": engine_id,
            "active_engine_id": resolved,
            "display_name": active.display_name(),
            "streaming_type": active.streaming_type(),
        })
    }

    /// Every engine's `status_info` plus `is_active` / `is_system_default`.
    pub fn list_engines(&self) -> Vec<Value> {
        let system_default = select_default_engine();
        let active = self.active_engine_id();
        self.order
            .iter()
            .map(|(id, e)| {
                let mut info = e.status_info();
                if let Value::Object(m) = &mut info {
                    m.insert("is_active".into(), json!(*id == active));
                    m.insert("is_system_default".into(), json!(*id == system_default));
                }
                info
            })
            .collect()
    }

    /// `GET /api/transcription/engines` body.
    pub fn engines_listing(&self) -> Value {
        json!({
            "active_engine_id": self.active_engine_id(),
            "preference": self.preference(),
            "active_engine_name": self.get_active_engine().display_name(),
            "system_default": select_default_engine(),
            "engines": self.list_engines(),
        })
    }
}
