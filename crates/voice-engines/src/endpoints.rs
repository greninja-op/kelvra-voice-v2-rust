//! Base URLs for every remote service the engines talk to.
//!
//! Production uses [`Endpoints::default`]; tests replace fields with the address
//! of a local mock server. Sarvam STT/TTS URLs come from `Config`
//! (`sarvam_stt_url`, `sarvam_tts_url`) exactly like the Python service.

/// `https://api.groq.com/openai/v1`
pub const GROQ_API_BASE: &str = "https://api.groq.com/openai/v1";
/// `https://api.openai.com/v1`
pub const OPENAI_API_BASE: &str = "https://api.openai.com/v1";
/// `http://localhost:11434`
pub const OLLAMA_URL: &str = "http://localhost:11434";
/// `https://api.deepgram.com/v1`
pub const DEEPGRAM_API_BASE: &str = "https://api.deepgram.com/v1";
/// HuggingFace resolve root of the rhasspy piper voices repository.
pub const PIPER_VOICES_BASE: &str = "https://huggingface.co/rhasspy/piper-voices/resolve/main";

#[derive(Debug, Clone)]
pub struct Endpoints {
    /// Groq OpenAI-compatible root: `{base}/audio/transcriptions`, `{base}/models`.
    pub groq_api_base: String,
    /// OpenAI root: `{base}/audio/transcriptions` (model_api cloud sub-mode).
    pub openai_api_base: String,
    /// Ollama daemon root: `{url}/api/tags`, `{url}/api/generate`.
    pub ollama_url: String,
    /// Deepgram root: `{base}/speak`, `{base}/projects`.
    pub deepgram_api_base: String,
    /// Piper voice download root (catalog paths are appended).
    pub piper_voices_base: String,
    /// Sarvam realtime websocket URL. `None` = env `SARVAM_REALTIME_URL` or the default.
    pub sarvam_realtime_url: Option<String>,
}

impl Default for Endpoints {
    fn default() -> Self {
        Self {
            groq_api_base: GROQ_API_BASE.to_string(),
            openai_api_base: OPENAI_API_BASE.to_string(),
            ollama_url: OLLAMA_URL.to_string(),
            deepgram_api_base: DEEPGRAM_API_BASE.to_string(),
            piper_voices_base: PIPER_VOICES_BASE.to_string(),
            sarvam_realtime_url: None,
        }
    }
}

impl Endpoints {
    /// Every HTTP endpoint pointed at one local mock server root (tests).
    pub fn all_at(base: &str) -> Self {
        let b = base.trim_end_matches('/').to_string();
        Self {
            groq_api_base: format!("{b}/groq/openai/v1"),
            openai_api_base: format!("{b}/openai/v1"),
            ollama_url: format!("{b}/ollama"),
            deepgram_api_base: format!("{b}/deepgram/v1"),
            piper_voices_base: format!("{b}/piper-voices"),
            sarvam_realtime_url: None,
        }
    }
}
