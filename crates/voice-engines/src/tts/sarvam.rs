//! Port of `src/tts/sarvam_engine.py`: Sarvam Bulbul multilingual cloud TTS (P2-9, opt-in).
//!
//! JSON POST to `Config::sarvam_tts_url` with `{text, target_language_code,
//! language_code, speaker, model, output_audio_codec: wav}`. Response is JSON
//! `{audios: [base64]}`, or binary `audio/*` passthrough.
use super::{TtsEngine, TtsError};
use crate::transcription::sarvam::{resolve_sarvam_key, SARVAM_KEY_HEADER, UNAVAILABLE_REASON};
use crate::util::{http_client, non_empty};
use async_trait::async_trait;
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use voice_config::{Config, CredentialVault};

pub const SARVAM_TTS_URL_DEFAULT: &str = "https://api.sarvam.ai/text-to-speech";
pub const SARVAM_TTS_MODEL_DEFAULT: &str = "bulbul:v3";
pub const SARVAM_SPEAKER_DEFAULT: &str = "meera";
pub const SARVAM_LANGUAGE_DEFAULT: &str = "hi-IN";
pub const DEFAULT_SARVAM_SPEAKER: &str = SARVAM_SPEAKER_DEFAULT;

pub const SARVAM_TTS_LANGUAGES: [&str; 11] =
    ["hi-IN", "bn-IN", "gu-IN", "kn-IN", "ml-IN", "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN", "en-IN"];

/// `(id, name, gender)` (Bulbul v3 catalog).
pub const SARVAM_BULBUL_SPEAKERS: [(&str, &str, &str); 40] = [
    ("shubh", "Shubh (Conversational, Friendly)", "male"),
    ("meera", "Meera (Warm Storytelling)", "female"),
    ("aditya", "Aditya", "male"),
    ("rahul", "Rahul", "male"),
    ("rohan", "Rohan", "male"),
    ("amit", "Amit", "male"),
    ("dev", "Dev", "male"),
    ("ratan", "Ratan", "male"),
    ("varun", "Varun", "male"),
    ("manan", "Manan (Conversational, Consistent)", "male"),
    ("sumit", "Sumit", "male"),
    ("kabir", "Kabir", "male"),
    ("aayan", "Aayan", "male"),
    ("ashutosh", "Ashutosh", "male"),
    ("advait", "Advait", "male"),
    ("anand", "Anand", "male"),
    ("tarun", "Tarun", "male"),
    ("sunny", "Sunny", "male"),
    ("mani", "Mani", "male"),
    ("gokul", "Gokul", "male"),
    ("vijay", "Vijay", "male"),
    ("mohit", "Mohit", "male"),
    ("rehan", "Rehan", "male"),
    ("soham", "Soham", "male"),
    ("arjun", "Arjun (Authoritative Narration)", "male"),
    ("ritu", "Ritu (Energetic Storytelling)", "female"),
    ("priya", "Priya", "female"),
    ("neha", "Neha", "female"),
    ("pooja", "Pooja", "female"),
    ("simran", "Simran", "female"),
    ("kavya", "Kavya", "female"),
    ("ishita", "Ishita (Dynamic Entertainment)", "female"),
    ("shreya", "Shreya (Authoritative News)", "female"),
    ("roopa", "Roopa", "female"),
    ("tanya", "Tanya", "female"),
    ("shruti", "Shruti", "female"),
    ("suhani", "Suhani", "female"),
    ("kavitha", "Kavitha", "female"),
    ("rupali", "Rupali", "female"),
    ("anushka", "Anushka (Bulbul v2 compatible)", "female"),
];

/// Split an optional `speaker:lang` voice id into `(speaker, lang)`.
pub fn parse_voice_id(voice_id: Option<&str>, default_speaker: &str) -> (String, Option<String>) {
    let mut speaker = non_empty(voice_id).unwrap_or_else(|| default_speaker.to_string());
    let mut lang = None;
    if let Some((s, l)) = speaker.clone().split_once(':') {
        if !s.trim().is_empty() {
            speaker = s.trim().to_string();
        }
        if !l.trim().is_empty() {
            lang = Some(l.trim().to_string());
        }
    }
    (speaker, lang)
}

pub struct SarvamTtsEngine {
    cfg: Arc<Config>,
    pub vault: Arc<CredentialVault>,
    explicit_key: Option<String>,
    read_env: bool,
    pub model: String,
    pub tts_url: String,
    pub default_voice_id: String,
    pub default_language: String,
    pub timeout: Duration,
    client: reqwest::Client,
}

impl SarvamTtsEngine {
    pub fn new(cfg: Arc<Config>, vault: Arc<CredentialVault>) -> Self {
        Self {
            model: non_empty(Some(&cfg.sarvam_tts_model)).unwrap_or_else(|| SARVAM_TTS_MODEL_DEFAULT.into()),
            tts_url: non_empty(Some(&cfg.sarvam_tts_url)).unwrap_or_else(|| SARVAM_TTS_URL_DEFAULT.into()),
            default_voice_id: non_empty(Some(&cfg.sarvam_default_speaker)).unwrap_or_else(|| SARVAM_SPEAKER_DEFAULT.into()),
            default_language: non_empty(Some(&cfg.sarvam_default_language)).unwrap_or_else(|| SARVAM_LANGUAGE_DEFAULT.into()),
            cfg,
            vault,
            explicit_key: None,
            read_env: true,
            timeout: Duration::from_secs(20),
            client: http_client(),
        }
    }

    pub fn with_api_key(mut self, key: &str) -> Self {
        self.explicit_key = Some(key.to_string());
        self
    }

    pub fn without_env_keys(mut self) -> Self {
        self.read_env = false;
        self
    }

    pub fn with_tts_url(mut self, url: &str) -> Self {
        self.tts_url = url.to_string();
        self
    }

    fn get_api_key(&self) -> Option<String> {
        resolve_sarvam_key(self.explicit_key.as_deref(), self.read_env, &self.cfg, &self.vault)
    }

    pub fn get_supported_languages(&self) -> Vec<&'static str> {
        SARVAM_TTS_LANGUAGES.to_vec()
    }

    /// Presence check only, no network egress. Returns `(valid, message, meta)`.
    pub fn validate_key(&self, api_key: Option<&str>) -> (bool, String, Option<Value>) {
        if non_empty(api_key).or_else(|| self.get_api_key()).is_none() {
            return (false, UNAVAILABLE_REASON.into(), None);
        }
        (
            true,
            "Sarvam API key present (live validation happens on synthesis).".into(),
            Some(json!({"model": self.model, "default_speaker": self.default_voice_id})),
        )
    }
}

#[async_trait]
impl TtsEngine for SarvamTtsEngine {
    fn engine_id(&self) -> &'static str {
        "sarvam"
    }
    fn display_name(&self) -> &'static str {
        "Sarvam Bulbul (Multilingual Cloud)"
    }
    fn is_local(&self) -> bool {
        false
    }
    fn is_available(&self) -> bool {
        self.get_api_key().is_some()
    }
    fn get_available_voices(&self) -> Vec<Value> {
        SARVAM_BULBUL_SPEAKERS
            .iter()
            .map(|(id, name, gender)| {
                json!({
                    "id": id,
                    "name": name,
                    "gender": gender,
                    "language": "multilingual",
                    "languages": SARVAM_TTS_LANGUAGES,
                    "model": self.model,
                    "is_default": *id == self.default_voice_id,
                    "is_cloud": true,
                })
            })
            .collect()
    }

    async fn synthesize(&self, text: &str, voice_id: Option<&str>, language: Option<&str>) -> Result<Vec<u8>, TtsError> {
        let key = self.get_api_key().ok_or_else(|| TtsError::Invalid(UNAVAILABLE_REASON.into()))?;
        if text.trim().is_empty() {
            return Err(TtsError::Invalid("Speech text cannot be empty.".into()));
        }
        let (speaker, lang_from_voice) = parse_voice_id(voice_id, &self.default_voice_id);
        let target = non_empty(language)
            .or(lang_from_voice)
            .unwrap_or_else(|| self.default_language.clone());
        let target = if target.trim().is_empty() { SARVAM_LANGUAGE_DEFAULT.to_string() } else { target };
        let payload = json!({
            "text": text,
            "target_language_code": target,
            "language_code": target,
            "speaker": speaker,
            "model": self.model,
            "output_audio_codec": "wav",
        });
        let resp = self
            .client
            .post(&self.tts_url)
            .header(SARVAM_KEY_HEADER, key)
            .json(&payload)
            .timeout(self.timeout)
            .send()
            .await
            .map_err(|e| {
                let kind = if e.is_timeout() { "TimeoutException" } else if e.is_connect() { "ConnectError" } else { "RequestError" };
                TtsError::Failed(format!("Sarvam TTS network request failed: {kind}"))
            })?;
        let status = resp.status().as_u16();
        if status != 200 {
            return Err(TtsError::Failed(format!("Sarvam TTS API returned {status}")));
        }
        let ctype = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let body = resp
            .bytes()
            .await
            .map_err(|_| TtsError::Failed("Sarvam TTS network request failed: ReadError".into()))?;
        if ctype.starts_with("audio/") {
            return Ok(body.to_vec());
        }
        let data: Value =
            serde_json::from_slice(&body).map_err(|_| TtsError::Failed("Sarvam TTS response was not JSON.".into()))?;
        let first = match data.get("audios").filter(|v| truthy_audio(v)).or_else(|| data.get("audio")) {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Array(a)) => a.first().and_then(Value::as_str).map(str::to_string),
            _ => None,
        };
        let Some(b64) = first.filter(|s| !s.is_empty()) else {
            return Err(TtsError::Failed("Sarvam TTS response contained no audio.".into()));
        };
        B64.decode(b64.trim()).map_err(|_| TtsError::Failed("Sarvam TTS audio was not valid base64.".into()))
    }
}

fn truthy_audio(v: &Value) -> bool {
    match v {
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        _ => false,
    }
}
