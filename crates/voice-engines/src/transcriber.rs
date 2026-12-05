//! Port of `src/transcriber.py`: the `TranscriberEngine` facade.
//!
//! Engine selection is delegated to the [`EngineRegistry`]; this layer adds the
//! local-only (air-gap) guard and `latency_ms` on every result.
//!
//! Local-only guard: Python blocked `sarvam` and `groq_whisper` only. The port
//! also blocks `model_api` while it is in its cloud sub-mode (it uploads audio to
//! OpenAI), since local-only promises zero outbound audio.
use crate::transcription::{EngineRegistry, TranscriptionEngine};
use crate::util::ms_since_1dp;
use serde_json::{json, Map, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use voice_config::Config;

pub const LOCAL_ONLY_BLOCK_MESSAGE: &str = "Cloud engine blocked: local-only mode is ON. \
Please disable 'Air-Gap Local Guarantee' in Settings to use Groq Cloud.";

const CLOUD_ENGINE_IDS: [&str; 3] = ["model_api", "sarvam", "groq_whisper"];

pub struct TranscriberEngine {
    pub provider: String,
    pub model_dir: PathBuf,
    local_only: AtomicBool,
    openai_configured: bool,
    pub registry: Arc<EngineRegistry>,
}

impl TranscriberEngine {
    pub fn new(cfg: &Config, registry: Arc<EngineRegistry>) -> Self {
        Self {
            provider: cfg.stt_provider.clone(),
            model_dir: cfg.local_parakeet_dir.clone(),
            local_only: AtomicBool::new(cfg.local_only_mode),
            openai_configured: !cfg.openai_api_key.is_empty() && !cfg.openai_api_key.starts_with("mock"),
            registry,
        }
    }

    pub fn with_local_only(self, enabled: bool) -> Self {
        self.local_only.store(enabled, Ordering::SeqCst);
        self
    }

    pub fn local_only(&self) -> bool {
        self.local_only.load(Ordering::SeqCst)
    }

    pub fn active_engine(&self) -> Arc<dyn TranscriptionEngine> {
        self.registry.get_active_engine()
    }

    pub fn active_engine_name(&self) -> String {
        self.active_engine().display_name()
    }

    /// Toggle air-gap mode. Enabling it moves any cloud engine back to `auto`.
    pub fn set_local_only(&self, enabled: bool) {
        self.local_only.store(enabled, Ordering::SeqCst);
        if enabled && CLOUD_ENGINE_IDS.contains(&self.registry.active_engine_id()) {
            self.registry.set_engine("auto");
        }
        tracing::info!("EchoScribe Local-Only mode set to {enabled}");
    }

    /// Body of `POST /api/config/local-only` (Python route returns these two keys).
    pub fn local_only_json(&self) -> Value {
        let lo = self.local_only();
        json!({
            "local_only_mode": lo,
            "network_egress_guarantee": if lo { "0 bytes outbound (air-gapped)" } else { "Cloud allowed" },
        })
    }

    pub fn select_engine(&self, engine_id: &str) -> Value {
        self.registry.set_engine(engine_id)
    }

    /// Engine fields of `/api/status`.
    pub fn get_status(&self) -> Value {
        let engine = self.active_engine();
        let lo = self.local_only();
        let info = engine.status_info();
        json!({
            "active_engine": engine.display_name(),
            "engine_id": engine.engine_id(),
            "streaming_type": engine.streaming_type(),
            "local_only_mode": lo,
            "network_egress_guarantee": if lo { "0 bytes outbound (air-gapped)" } else { "Cloud allowed" },
            "parakeet_files_found": info.get("has_sherpa_onnx").and_then(Value::as_bool).unwrap_or(false),
            "openai_api_configured": self.openai_configured,
            "sarvam_api_configured": self.registry.parts.sarvam.is_available(),
        })
    }

    fn blocked_by_local_only(&self, engine: &dyn TranscriptionEngine) -> bool {
        self.local_only() && engine.is_cloud() && CLOUD_ENGINE_IDS.contains(&engine.engine_id())
    }

    /// Transcribe one buffer through the active engine (Python `transcribe_audio_bytes`).
    ///
    /// `filename` is kept for parity (Python ignored it for one-shot engines).
    /// `language` is honoured by Sarvam only.
    pub async fn transcribe_audio_bytes(&self, audio: &[u8], _filename: &str, language: Option<&str>) -> Value {
        let t0 = Instant::now();
        let engine = self.active_engine();
        if self.blocked_by_local_only(engine.as_ref()) {
            return json!({
                "success": false,
                "error": LOCAL_ONLY_BLOCK_MESSAGE,
                "transcript": "",
                "language_code": null,
                "latency_ms": ms_since_1dp(t0),
                "engine": engine.display_name(),
                "engine_id": engine.engine_id(),
            });
        }
        let result = if engine.supports_one_shot() {
            engine.transcribe_one_shot(audio).await
        } else {
            async {
                engine.start_session(language).await?;
                engine.feed_audio(audio).await?;
                engine.end_session(None).await
            }
            .await
        };
        let latency = ms_since_1dp(t0);
        match result {
            Ok(transcript) => {
                let mut m = Map::new();
                m.insert("success".into(), json!(true));
                m.insert("transcript".into(), json!(transcript));
                m.insert("latency_ms".into(), json!(latency));
                m.insert("engine".into(), json!(engine.display_name()));
                m.insert("engine_id".into(), json!(engine.engine_id()));
                m.insert("streaming_type".into(), json!(engine.streaming_type()));
                if let Some(detected) = engine.last_detected_language() {
                    m.insert("language_code".into(), json!(detected));
                } else if let Some(l) = language {
                    m.insert("language_code".into(), json!(l));
                }
                Value::Object(m)
            }
            Err(e) => {
                tracing::error!("Transcription error on {}: {e}", engine.display_name());
                json!({
                    "success": false,
                    "error": e.to_string(),
                    "transcript": "",
                    "language_code": language,
                    "latency_ms": latency,
                    "engine": engine.display_name(),
                })
            }
        }
    }

    /// Feed one streaming chunk and pop at most one partial (Python `transcribe_chunk_stream`).
    pub async fn transcribe_chunk_stream(&self, chunk: &[u8], _cumulative: &[u8], chunk_index: u64) -> Value {
        let engine = self.active_engine();
        if let Err(e) = engine.feed_audio(chunk).await {
            tracing::warn!("feed_audio failed on {}: {e}", engine.engine_id());
        }
        let partial = engine.pop_partial().map(|p| p.text().to_string()).unwrap_or_default();
        json!({
            "is_final": false,
            "partial": partial,
            "chunk_index": chunk_index,
            "engine": engine.display_name(),
        })
    }
}
