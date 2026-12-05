//! Groq chat-completions client shared by the transforms and notetaker
//! engines (both Python modules post to the same URL with the same model).
//!
//! The URL is injectable so tests point at a local stub. API keys are only
//! placed in the `Authorization` header and are never logged.

use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use voice_config::CredentialVault;

pub const GROQ_CHAT_URL: &str = "https://api.groq.com/openai/v1/chat/completions";
pub const GROQ_MODEL: &str = "openai/gpt-oss-20b";

/// Where the engines get the Groq key from.
pub trait ApiKeySource: Send + Sync {
    fn groq_key(&self) -> Option<String>;
}

/// Python `get_groq_api_key()`: the vault's `groq` entry, else the
/// `GROQ_API_KEY` environment variable. Blank values count as missing.
pub struct VaultKeySource {
    vault: Arc<CredentialVault>,
}

impl VaultKeySource {
    pub fn new(vault: Arc<CredentialVault>) -> Self {
        Self { vault }
    }
}

impl ApiKeySource for VaultKeySource {
    fn groq_key(&self) -> Option<String> {
        if let Some(k) = self.vault.get_key("groq") {
            let k = k.trim();
            if !k.is_empty() {
                return Some(k.to_string());
            }
        }
        let env_key = std::env::var("GROQ_API_KEY").unwrap_or_default();
        let env_key = env_key.trim();
        if env_key.is_empty() {
            None
        } else {
            Some(env_key.to_string())
        }
    }
}

/// Fixed key (or no key). For tests and for callers that resolve keys elsewhere.
pub struct StaticKeySource(pub Option<String>);

impl ApiKeySource for StaticKeySource {
    fn groq_key(&self) -> Option<String> {
        self.0.clone().filter(|k| !k.trim().is_empty())
    }
}

/// Minimal chat-completions caller.
#[derive(Clone)]
pub struct GroqChat {
    url: String,
    http: reqwest::Client,
}

impl Default for GroqChat {
    fn default() -> Self {
        Self::new(GROQ_CHAT_URL)
    }
}

impl GroqChat {
    pub fn new(url: impl Into<String>) -> Self {
        Self { url: url.into(), http: reqwest::Client::new() }
    }

    pub fn with_client(url: impl Into<String>, http: reqwest::Client) -> Self {
        Self { url: url.into(), http }
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    /// POST `body` with a bearer key. `Ok(Some(json))` on HTTP 200,
    /// `Ok(None)` on any other status (Python returns None there), `Err` on
    /// transport or JSON errors.
    pub async fn post(&self, api_key: &str, body: &Value, timeout: Duration) -> Result<Option<Value>, String> {
        let resp = self
            .http
            .post(&self.url)
            .bearer_auth(api_key)
            .header("Content-Type", "application/json")
            .json(body)
            .timeout(timeout)
            .send()
            .await
            .map_err(|e| e.without_url().to_string())?;
        if resp.status().as_u16() != 200 {
            return Ok(None);
        }
        resp.json::<Value>().await.map(Some).map_err(|e| e.without_url().to_string())
    }
}

/// `data["choices"][0]["message"]["content"]` as a string.
pub fn message_content(data: &Value) -> Option<&str> {
    data.get("choices")?.get(0)?.get("message")?.get("content")?.as_str()
}
