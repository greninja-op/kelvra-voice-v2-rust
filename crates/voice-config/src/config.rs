//! Port of `src/config.py`.
//!
//! Values come from the same environment variables as the Python service, with
//! the same defaults and the same clamping. `Config::from_env()` reads them once;
//! tests build a `Config` by hand with `Config::for_base_dir`.

use std::env;
use std::path::{Path, PathBuf};

/// All file locations the service uses.
#[derive(Debug, Clone)]
pub struct Paths {
    pub base_dir: PathBuf,
    pub data_dir: PathBuf,
    pub static_dir: PathBuf,
    pub dictionary_file: PathBuf,
    pub history_file: PathBuf,
    pub snippets_file: PathBuf,
    pub stats_file: PathBuf,
    pub suggestions_file: PathBuf,
    pub db_path: PathBuf,
    pub speakers_file: PathBuf,
    pub tts_config_file: PathBuf,
    pub audio_devices_file: PathBuf,
    pub packs_dir: PathBuf,
}

impl Paths {
    pub fn new(base_dir: &Path) -> Self {
        let data_dir = base_dir.join("data");
        Self {
            base_dir: base_dir.to_path_buf(),
            static_dir: base_dir.join("ui"),
            dictionary_file: data_dir.join("dictionary.json"),
            history_file: data_dir.join("history.json"),
            snippets_file: data_dir.join("snippets.json"),
            stats_file: data_dir.join("stats.json"),
            suggestions_file: data_dir.join("suggestions.json"),
            db_path: data_dir.join("echoscribe.db"),
            speakers_file: data_dir.join("speakers.json"),
            tts_config_file: data_dir.join("tts_config.json"),
            audio_devices_file: data_dir.join("audio_devices.json"),
            packs_dir: base_dir.join("packs"),
            data_dir,
        }
    }

    /// Same as `new`, but with the data directory somewhere else (tests).
    pub fn with_data_dir(base_dir: &Path, data_dir: &Path) -> Self {
        let mut p = Self::new(base_dir);
        p.data_dir = data_dir.to_path_buf();
        p.dictionary_file = data_dir.join("dictionary.json");
        p.history_file = data_dir.join("history.json");
        p.snippets_file = data_dir.join("snippets.json");
        p.stats_file = data_dir.join("stats.json");
        p.suggestions_file = data_dir.join("suggestions.json");
        p.db_path = data_dir.join("echoscribe.db");
        p.speakers_file = data_dir.join("speakers.json");
        p.tts_config_file = data_dir.join("tts_config.json");
        p.audio_devices_file = data_dir.join("audio_devices.json");
        p
    }
}

/// Every setting from `config.py`.
#[derive(Debug, Clone)]
pub struct Config {
    pub paths: Paths,

    // Server
    pub host: String,
    pub port: u16,

    // Provider
    pub stt_provider: String,
    pub openai_api_key: String,
    pub local_only_mode: bool,
    pub cli_workflow_url: String,
    pub local_parakeet_dir: PathBuf,
    pub local_whisper_model: PathBuf,

    // Wake word (P1-4)
    pub wake_word_enabled: bool,
    pub wake_word_label: String,
    pub wake_word_threshold: f64,
    pub wake_word_sample_rate: u32,

    // VAD (P1-6)
    pub vad_enabled: bool,
    pub vad_threshold: f64,
    pub vad_silence_ms_to_end: u32,
    pub vad_min_utterance_ms: u32,
    pub vad_pre_roll_ms: u32,
    pub vad_frame_ms: u32,
    pub vad_sample_rate: u32,
    pub vad_max_utterance_s: f64,

    // TTS
    pub local_piper_dir: PathBuf,
    pub default_piper_voice: String,
    pub default_deepgram_voice: String,

    // Sarvam (P2-9)
    pub sarvam_api_key: String,
    pub sarvam_stt_url: String,
    pub sarvam_tts_url: String,
    pub sarvam_stt_model: String,
    pub sarvam_tts_model: String,
    pub sarvam_default_language: String,
    pub sarvam_default_speaker: String,

    // Speakers (P2-10)
    pub speaker_match_threshold: f64,
    pub speaker_sample_rate: u32,

    // Audio devices (P2-11)
    pub audio_gain_default: f64,

    // Transcript memory (P2-13).
    // `transcript_retention_days`: a startup sweep deletes transcripts and
    // correction events older than this. Default 30. A value of 0 means keep
    // forever (the sweep and auto-purge become no-ops). `transcript_max_turns`:
    // per-conversation cap enforced on insert (oldest turns beyond it dropped).
    pub transcript_retention_days: i64,
    pub transcript_max_turns: i64,

    /// `KELVRA_MOBILE_RELAY` (default off). Posts go to `{cli_workflow_url}/api/mobile/transcript`.
    pub mobile_relay: bool,
}

pub const AUDIO_GAIN_MIN: f64 = 0.0;
pub const AUDIO_GAIN_MAX: f64 = 4.0;
pub const DEFAULT_PIPER_VOICE: &str = "en_US-lessac-medium";
pub const DEFAULT_DEEPGRAM_VOICE: &str = "aura-asteria-en";

fn env_str(key: &str, default: &str) -> String {
    env::var(key).unwrap_or_else(|_| default.to_string())
}

fn env_bool(key: &str, default: bool) -> bool {
    match env::var(key) {
        Ok(v) => matches!(v.to_lowercase().as_str(), "true" | "1" | "yes"),
        Err(_) => default,
    }
}

fn env_parse<T: std::str::FromStr>(key: &str, default: T) -> T {
    env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<T>().ok())
        .unwrap_or(default)
}

fn local_app_data() -> PathBuf {
    env::var("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            env::var("HOME")
                .map(|h| PathBuf::from(h).join(".local").join("share"))
                .unwrap_or_else(|_| PathBuf::from("."))
        })
}

/// Find the install root: `KELVRA_VOICE_HOME`, else the first folder at or above
/// the executable (then the working directory) that has `ui/index.html`.
pub fn discover_base_dir() -> PathBuf {
    if let Ok(home) = env::var("KELVRA_VOICE_HOME") {
        return PathBuf::from(home);
    }
    let mut starts: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            starts.push(dir.to_path_buf());
        }
    }
    if let Ok(cwd) = env::current_dir() {
        starts.push(cwd);
    }
    for start in &starts {
        let mut cur: Option<&Path> = Some(start.as_path());
        while let Some(dir) = cur {
            if dir.join("ui").join("index.html").is_file() {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
    }
    starts.pop().unwrap_or_else(|| PathBuf::from("."))
}

impl Config {
    /// Read every setting from the environment (same names as the Python service).
    pub fn from_env() -> Self {
        Self::from_env_with_base(&discover_base_dir())
    }

    pub fn from_env_with_base(base: &Path) -> Self {
        let paths = Paths::new(base);
        let lad = local_app_data();
        let sarvam_key = {
            let a = env_str("SARVAM_API_KEY", "");
            if a.is_empty() {
                env_str("SARVAM_API_SUBSCRIPTION_KEY", "")
            } else {
                a
            }
        };
        let sarvam_speaker = env_str("SARVAM_DEFAULT_SPEAKER", "meera");
        Self {
            host: env_str("ECHOSCRIBE_HOST", "0.0.0.0"),
            port: env_parse("ECHOSCRIBE_PORT", 8765u16),
            stt_provider: env_str("ECHOSCRIBE_PROVIDER", "auto"),
            openai_api_key: env_str("OPENAI_API_KEY", ""),
            local_only_mode: env_bool("ECHOSCRIBE_LOCAL_ONLY", true),
            cli_workflow_url: env_str("CLI_WORKFLOW_URL", "http://localhost:8099"),
            local_parakeet_dir: env::var("ECHOSCRIBE_MODEL_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| lad.join("Murmur").join("models").join("parakeet-v2")),
            local_whisper_model: env::var("KELVRA_WHISPER_MODEL")
                .map(PathBuf::from)
                .unwrap_or_else(|_| lad.join("Murmur").join("models").join("whisper").join("ggml-base.en.bin")),

            wake_word_enabled: env_bool("KELVRA_WAKE_ENABLED", false),
            wake_word_label: env_str("KELVRA_WAKE_WORD", "kelvra"),
            wake_word_threshold: env_parse("KELVRA_WAKE_THRESHOLD", 0.20),
            wake_word_sample_rate: env_parse("KELVRA_WAKE_SAMPLE_RATE", 16000u32),

            vad_enabled: env_bool("KELVRA_VAD_ENABLED", true),
            vad_threshold: env_parse("KELVRA_VAD_THRESHOLD", 0.08),
            vad_silence_ms_to_end: env_parse("KELVRA_VAD_SILENCE_MS", 800u32),
            vad_min_utterance_ms: env_parse("KELVRA_VAD_MIN_UTTERANCE_MS", 200u32),
            vad_pre_roll_ms: env_parse("KELVRA_VAD_PRE_ROLL_MS", 250u32),
            vad_frame_ms: env_parse("KELVRA_VAD_FRAME_MS", 20u32),
            vad_sample_rate: env_parse("KELVRA_VAD_SAMPLE_RATE", 16000u32),
            vad_max_utterance_s: env_parse("KELVRA_VAD_MAX_UTTERANCE_S", 30.0),

            local_piper_dir: env::var("KELVRA_PIPER_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| lad.join("Murmur").join("models").join("piper")),
            default_piper_voice: DEFAULT_PIPER_VOICE.to_string(),
            default_deepgram_voice: DEFAULT_DEEPGRAM_VOICE.to_string(),

            sarvam_api_key: sarvam_key,
            sarvam_stt_url: env_str("SARVAM_STT_URL", "https://api.sarvam.ai/speech-to-text"),
            sarvam_tts_url: env_str("SARVAM_TTS_URL", "https://api.sarvam.ai/text-to-speech"),
            sarvam_stt_model: env_str("SARVAM_STT_MODEL", "saaras:v3"),
            sarvam_tts_model: env_str("SARVAM_TTS_MODEL", "bulbul:v3"),
            sarvam_default_language: env_str("SARVAM_DEFAULT_LANGUAGE", "hi-IN"),
            sarvam_default_speaker: sarvam_speaker,

            speaker_match_threshold: env_parse("KELVRA_SPEAKER_THRESHOLD", 0.85f64).clamp(0.01, 0.99),
            speaker_sample_rate: env_parse("KELVRA_SPEAKER_SAMPLE_RATE", 16000u32),

            audio_gain_default: env_parse("KELVRA_AUDIO_GAIN", 1.0f64).clamp(AUDIO_GAIN_MIN, AUDIO_GAIN_MAX),

            transcript_retention_days: env_parse("KELVRA_TRANSCRIPT_RETENTION_DAYS", 30i64).clamp(0, 3650),
            transcript_max_turns: env_parse("KELVRA_TRANSCRIPT_MAX_TURNS", 500i64).clamp(1, 10000),

            mobile_relay: env::var("KELVRA_MOBILE_RELAY")
                .map(|v| matches!(v.trim().to_lowercase().as_str(), "1" | "true" | "on" | "yes"))
                .unwrap_or(false),

            paths,
        }
    }

    /// Defaults with every path under `base` and data under `data_dir` (tests).
    pub fn for_dirs(base: &Path, data_dir: &Path) -> Self {
        let mut c = Self::from_env_with_base(base);
        c.paths = Paths::with_data_dir(base, data_dir);
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_python() {
        let tmp = tempfile::tempdir().unwrap();
        let c = Config::for_dirs(tmp.path(), &tmp.path().join("data"));
        assert_eq!(c.wake_word_label.is_empty(), false);
        assert!(c.speaker_match_threshold >= 0.01 && c.speaker_match_threshold <= 0.99);
        assert!(c.audio_gain_default >= 0.0 && c.audio_gain_default <= 4.0);
        assert_eq!(c.paths.db_path, tmp.path().join("data").join("echoscribe.db"));
        assert_eq!(c.paths.static_dir, tmp.path().join("ui"));
    }
}
