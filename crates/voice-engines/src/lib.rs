//! Kelvra Voice speech engines.
//!
//! Port of the Python service modules:
//! - `src/transcription/*` -> [`transcription`]
//! - `src/sarvam_realtime.py` -> [`sarvam_realtime`]
//! - `src/streaming_commit.py` -> [`streaming_commit`]
//! - `src/transcriber.py` -> [`transcriber`]
//! - `src/tts/*` -> [`tts`]
//!
//! Every engine takes `Arc<Config>`, `Arc<CredentialVault>` and an [`Endpoints`]
//! value, so tests point all network traffic at local mock servers. There are no
//! global singletons. Key material is never logged or returned (masked only).
pub mod audio;
pub mod endpoints;
pub mod sarvam_realtime;
pub mod streaming;
pub mod streaming_commit;
pub mod transcriber;
pub mod transcription;
pub mod tts;
mod util;

pub use audio::{decode_to_pcm16k_mono, pcm16le_to_f32, sniff_container, wav_from_pcm16, AudioContainer, DecodeError};
pub use endpoints::Endpoints;
pub use streaming::StreamSession;
pub use transcriber::{StreamOpenError, TranscriberEngine};
pub use transcription::{select_default_engine, clamp_hint, EngineRegistry, PartialItem, TranscriptionEngine, VocabularyHint, MAX_HINT_CHARS};
pub use tts::{TtsError, TtsManager};
