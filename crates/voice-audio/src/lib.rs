//! Kelvra Voice audio layer.
//!
//! Port of the Python modules `src/vad.py`, `src/wake_word.py`,
//! `src/speakers.py`, `src/audio_devices.py` and `src/audio_capture.py`,
//! plus a small `wav` module (encode PCM16 mono, decode common PCM/float WAV
//! to 16 kHz mono) used by the server and the engines.
//!
//! Every DSP and state-machine path here is local-only: no module in this
//! crate opens a socket or calls a remote service. Hardware access goes
//! through `cpal` and degrades to an empty list or a clear error when there is
//! no device.

pub mod audio_capture;
pub mod audio_devices;
pub mod error;
pub mod pcm;
pub mod resample;
pub mod speakers;
pub mod vad;
pub mod wake_word;
pub mod wav;

pub use audio_capture::{AudioCapture, FrameTap, CAPTURE_MODE_AUTO, CAPTURE_MODE_MANUAL};
pub use audio_devices::{
    apply_input_gain, echo_cancellation_info, enumerate_devices, measure_noise_floor,
    noise_suppression_info, normalize_device_id, normalize_kind, validate_gain, AudioDeviceManager,
};
pub use error::AudioError;
pub use speakers::{
    new_profile_id, normalize_profile_id, resolve_speaker, BaselineSpectralEmbedder,
    JsonSpeakerStore, MemorySpeakerStore, SpeakerConfig, SpeakerEmbedder, SpeakerRecord,
    SpeakerRegistry, SpeakerStore, UNIDENTIFIED,
};
pub use vad::{is_barge_event, VadConfig, VoiceActivityDetector};
pub use wake_word::{
    measure_false_accept_rate, EnergyKeywordSpotter, KeywordSpotter, TemplateKeywordSpotter,
    WakeWordConfig, WakeWordDetector,
};
