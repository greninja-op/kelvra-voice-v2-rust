//! On-device ASR backends for the `windows_local` engine.
//!
//! Python probed faster-whisper, then sherpa-onnx Parakeet, then fell back to a
//! canned "simulation" transcript. The Rust port never fakes a transcript:
//! when no backend is compiled in, or its model files are missing,
//! [`discover`] returns the reason and the engine reports `available: false`.
//!
//! Backends:
//! - `sherpa` cargo feature (off by default): NeMo Parakeet transducer via
//!   `sherpa-rs` with prebuilt sherpa-onnx binaries, model files
//!   `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt`
//!   in `Config::local_parakeet_dir` (same layout and settings as the Python
//!   `sherpa_onnx.OfflineRecognizer.from_transducer` call).
//! - No faster-whisper equivalent is built in (whisper.cpp bindings need cmake
//!   and clang, which this machine does not have).
use std::path::Path;
use std::sync::Arc;
use voice_config::Config;

/// Which family a backend belongs to (feeds `has_faster_whisper` / `has_sherpa_onnx`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalBackendKind {
    Whisper,
    Sherpa,
    Other,
}

/// Synchronous local recogniser over 16 kHz mono f32 samples. Called from
/// `spawn_blocking`, so it may be slow.
pub trait LocalAsrBackend: Send + Sync {
    fn name(&self) -> String;
    fn kind(&self) -> LocalBackendKind;
    fn transcribe(&self, samples_16k: &[f32]) -> anyhow::Result<String>;
}

pub const PARAKEET_FILES: [&str; 4] = ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"];

fn missing_parakeet_files(dir: &Path) -> Vec<&'static str> {
    PARAKEET_FILES.iter().copied().filter(|f| !dir.join(f).is_file()).collect()
}

/// Find a usable local backend, or the honest reason there is none.
pub fn discover(cfg: &Config) -> Result<Arc<dyn LocalAsrBackend>, String> {
    let dir = &cfg.local_parakeet_dir;
    let missing = missing_parakeet_files(dir);
    #[cfg(feature = "sherpa")]
    {
        if missing.is_empty() {
            return sherpa::SherpaParakeet::load(dir)
                .map(|b| Arc::new(b) as Arc<dyn LocalAsrBackend>)
                .map_err(|e| format!("sherpa-onnx Parakeet failed to load from {}: {e}", dir.display()));
        }
        Err(format!(
            "No local speech model available: Parakeet files missing in {} ({}).",
            dir.display(),
            missing.join(", ")
        ))
    }
    #[cfg(not(feature = "sherpa"))]
    {
        let files = if missing.is_empty() {
            "model files are present but this build has no local STT backend".to_string()
        } else {
            format!("Parakeet files missing in {} ({})", dir.display(), missing.join(", "))
        };
        Err(format!(
            "No local speech model available: {files}. Rebuild with `--features sherpa` and install the \
Parakeet int8 transducer files, or select a cloud engine."
        ))
    }
}

#[cfg(feature = "sherpa")]
mod sherpa {
    use super::{LocalAsrBackend, LocalBackendKind};
    use parking_lot::Mutex;
    use sherpa_rs::transducer::{TransducerConfig, TransducerRecognizer};
    use std::path::Path;

    pub struct SherpaParakeet {
        rec: Mutex<TransducerRecognizer>,
    }

    impl SherpaParakeet {
        pub fn load(dir: &Path) -> anyhow::Result<Self> {
            let p = |f: &str| dir.join(f).to_string_lossy().to_string();
            let config = TransducerConfig {
                encoder: p("encoder.int8.onnx"),
                decoder: p("decoder.int8.onnx"),
                joiner: p("joiner.int8.onnx"),
                tokens: p("tokens.txt"),
                num_threads: 4,
                sample_rate: 16000,
                feature_dim: 128,
                model_type: "nemo_transducer".to_string(),
                decoding_method: "greedy_search".to_string(),
                ..Default::default()
            };
            let rec = TransducerRecognizer::new(config).map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok(Self { rec: Mutex::new(rec) })
        }
    }

    impl LocalAsrBackend for SherpaParakeet {
        fn name(&self) -> String {
            "sherpa-onnx Parakeet (nemo_transducer)".into()
        }
        fn kind(&self) -> LocalBackendKind {
            LocalBackendKind::Sherpa
        }
        fn transcribe(&self, samples_16k: &[f32]) -> anyhow::Result<String> {
            Ok(self.rec.lock().transcribe(16000, samples_16k).trim().to_string())
        }
    }
}
