//! Port of `src/tts/deepgram_engine.py`: Deepgram Aura cloud TTS.
use super::{TtsEngine, TtsError};
use crate::util::http_client;
use crate::Endpoints;
use async_trait::async_trait;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use voice_config::CredentialVault;

/// `(id, name, gender, language)`
pub const DEEPGRAM_AURA_VOICES: [(&str, &str, &str, &str); 12] = [
    ("aura-asteria-en", "Asteria (US English - Conversational)", "female", "en-US"),
    ("aura-luna-en", "Luna (US English - Calm & Friendly)", "female", "en-US"),
    ("aura-stella-en", "Stella (US English - Professional)", "female", "en-US"),
    ("aura-athena-en", "Athena (UK English - Authoritative)", "female", "en-GB"),
    ("aura-hera-en", "Hera (US English - Confident)", "female", "en-US"),
    ("aura-orion-en", "Orion (US English - Warm & Natural)", "male", "en-US"),
    ("aura-arcas-en", "Arcas (US English - Neutral Informative)", "male", "en-US"),
    ("aura-perseus-en", "Perseus (US English - Expressive)", "male", "en-US"),
    ("aura-angus-en", "Angus (Irish English - Conversational)", "male", "en-IE"),
    ("aura-orpheus-en", "Orpheus (US English - Confident)", "male", "en-US"),
    ("aura-helios-en", "Helios (UK English - Clear & Direct)", "male", "en-GB"),
    ("aura-zeus-en", "Zeus (US English - Deep & Resonant)", "male", "en-US"),
];

pub const DEFAULT_AURA_VOICE: &str = "aura-asteria-en";

pub struct DeepgramEngine {
    pub vault: Arc<CredentialVault>,
    pub default_voice_id: String,
    api_base: String,
    client: reqwest::Client,
}

impl DeepgramEngine {
    pub fn new(vault: Arc<CredentialVault>, endpoints: &Endpoints) -> Self {
        Self {
            vault,
            default_voice_id: DEFAULT_AURA_VOICE.to_string(),
            api_base: endpoints.deepgram_api_base.trim_end_matches('/').to_string(),
            client: http_client(),
        }
    }

    fn get_api_key(&self) -> Option<String> {
        self.vault.get_key("deepgram").map(|k| k.trim().to_string()).filter(|k| !k.is_empty())
    }

    fn speak_url(&self, voice: &str) -> String {
        format!("{}/speak?model={voice}&encoding=linear16&sample_rate=24000", self.api_base)
    }

    /// Validate a key (or the stored one) via `GET {base}/projects` and the first
    /// project's balances. Returns `(is_valid, message, metadata)`.
    pub async fn validate_key(&self, api_key: Option<&str>) -> (bool, String, Option<Value>) {
        let key = api_key.map(str::to_string).filter(|k| !k.trim().is_empty()).or_else(|| self.get_api_key());
        let Some(key) = key else {
            return (false, "No Deepgram API key provided.".into(), None);
        };
        let auth = format!("Token {}", key.trim());
        let projects_url = format!("{}/projects", self.api_base);
        let resp = self
            .client
            .get(&projects_url)
            .header("Authorization", &auth)
            .header("Content-Type", "application/json")
            .timeout(Duration::from_secs(10))
            .send()
            .await;
        let resp = match resp {
            Ok(r) => r,
            Err(e) if e.is_connect() => {
                return (false, "Could not connect to Deepgram API (offline or network error).".into(), None)
            }
            Err(e) => return (false, format!("Validation error: {}", e.without_url()), None),
        };
        let status = resp.status().as_u16();
        if status == 401 {
            return (false, "Authentication failed: Invalid Deepgram API key.".into(), None);
        }
        if status != 200 {
            let body = resp.text().await.unwrap_or_default();
            return (false, format!("Deepgram validation returned HTTP {status}: {body}"), None);
        }
        let data: Value = resp.json().await.unwrap_or(Value::Null);
        let first = data.get("projects").and_then(Value::as_array).and_then(|a| a.first()).cloned();
        let (project_name, project_id) = match &first {
            Some(p) => (
                p.get("name").and_then(Value::as_str).unwrap_or("Default Project").to_string(),
                p.get("project_id").and_then(Value::as_str).unwrap_or("").to_string(),
            ),
            None => ("Deepgram Project".to_string(), String::new()),
        };
        let mut balance = Value::Null;
        if !project_id.is_empty() {
            if let Ok(b) = self
                .client
                .get(format!("{projects_url}/{project_id}/balances"))
                .header("Authorization", &auth)
                .timeout(Duration::from_secs(10))
                .send()
                .await
            {
                if b.status().as_u16() == 200 {
                    let bd: Value = b.json().await.unwrap_or(Value::Null);
                    if let Some(first_bal) = bd.get("balances").and_then(Value::as_array).and_then(|a| a.first()) {
                        balance = json!({
                            "amount": first_bal.get("amount").cloned().unwrap_or(Value::Null),
                            "units": first_bal.get("units").cloned().unwrap_or(json!("USD")),
                        });
                    }
                }
            }
        }
        (
            true,
            "Deepgram API key verified successfully.".into(),
            Some(json!({"project_name": project_name, "project_id": project_id, "balance": balance})),
        )
    }

    /// Raw streaming response (Python `synthesize_stream`); read with `Response::chunk()`.
    pub async fn synthesize_stream(&self, text: &str, voice_id: Option<&str>) -> Result<reqwest::Response, TtsError> {
        let key = self
            .get_api_key()
            .ok_or_else(|| TtsError::Invalid("Deepgram API key is not configured in CredentialVault.".into()))?;
        let voice = voice_id.unwrap_or(&self.default_voice_id);
        let resp = self
            .client
            .post(self.speak_url(voice))
            .header("Authorization", format!("Token {key}"))
            .json(&json!({"text": text}))
            .timeout(Duration::from_secs(20))
            .send()
            .await
            .map_err(|e| TtsError::Failed(format!("Deepgram network request failed: {}", e.without_url())))?;
        if resp.status().as_u16() != 200 {
            return Err(TtsError::Failed(format!("Deepgram TTS streaming returned {}", resp.status().as_u16())));
        }
        Ok(resp)
    }
}

#[async_trait]
impl TtsEngine for DeepgramEngine {
    fn engine_id(&self) -> &'static str {
        "deepgram"
    }
    fn display_name(&self) -> &'static str {
        "Deepgram Aura-2 (Cloud API)"
    }
    fn is_local(&self) -> bool {
        false
    }
    fn is_available(&self) -> bool {
        self.get_api_key().is_some()
    }
    fn get_available_voices(&self) -> Vec<Value> {
        DEEPGRAM_AURA_VOICES
            .iter()
            .map(|(id, name, gender, lang)| {
                json!({
                    "id": id,
                    "name": name,
                    "gender": gender,
                    "language": lang,
                    "is_default": *id == self.default_voice_id,
                    "is_cloud": true,
                })
            })
            .collect()
    }

    async fn synthesize(&self, text: &str, voice_id: Option<&str>, _language: Option<&str>) -> Result<Vec<u8>, TtsError> {
        let key = self
            .get_api_key()
            .ok_or_else(|| TtsError::Invalid("Deepgram API key is not configured in CredentialVault.".into()))?;
        let voice = voice_id.unwrap_or(&self.default_voice_id);
        let resp = self
            .client
            .post(self.speak_url(voice))
            .header("Authorization", format!("Token {key}"))
            .json(&json!({"text": text}))
            .timeout(Duration::from_secs(15))
            .send()
            .await
            .map_err(|e| TtsError::Failed(format!("Deepgram network request failed: {}", e.without_url())))?;
        let status = resp.status().as_u16();
        if status != 200 {
            let body = resp.text().await.unwrap_or_default();
            return Err(TtsError::Failed(format!("Deepgram TTS API returned {status}: {body}")));
        }
        resp.bytes()
            .await
            .map(|b| b.to_vec())
            .map_err(|e| TtsError::Failed(format!("Deepgram network request failed: {}", e.without_url())))
    }
}
