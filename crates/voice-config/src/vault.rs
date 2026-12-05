//! Port of `src/auth/credential_vault.py`.
//!
//! Provider API keys go to the OS credential store (Windows Credential Manager,
//! macOS Keychain, Linux Secret Service). When the store is not usable, keys go
//! to `data/.vault.enc`, obfuscated with the same machine-salted XOR + base64
//! scheme as the Python service, so an existing `.vault.enc` still reads.
//! Raw keys are never logged.

use base64::{engine::general_purpose::STANDARD as B64, Engine};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const SERVICE_NAME: &str = "kelvra-voice";
pub const SUPPORTED_PROVIDERS: [&str; 5] = ["deepgram", "openai", "anthropic", "sarvam", "groq"];
const MASK: &str = "\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}";

pub struct CredentialVault {
    service_name: String,
    vault_file: PathBuf,
    keyring_available: Mutex<bool>,
}

impl CredentialVault {
    pub fn new(data_dir: &Path) -> Self {
        Self::with_service(data_dir, SERVICE_NAME)
    }

    pub fn with_service(data_dir: &Path, service_name: &str) -> Self {
        let _ = std::fs::create_dir_all(data_dir);
        let v = Self {
            service_name: service_name.to_string(),
            vault_file: data_dir.join(".vault.enc"),
            keyring_available: Mutex::new(false),
        };
        let ok = v.check_keyring();
        *v.keyring_available.lock() = ok;
        v
    }

    /// Test hook: force the encrypted-file fallback.
    pub fn disable_keyring(&self) {
        *self.keyring_available.lock() = false;
    }

    pub fn keyring_available(&self) -> bool {
        *self.keyring_available.lock()
    }

    fn check_keyring(&self) -> bool {
        if std::env::var("KELVRA_VOICE_NO_KEYRING").is_ok() {
            return false;
        }
        match keyring::Entry::new(&self.service_name, "__health_check__") {
            Ok(e) => match e.get_password() {
                Ok(_) | Err(keyring::Error::NoEntry) => true,
                Err(err) => {
                    tracing::info!("OS keyring not available, using local vault fallback: {err}");
                    false
                }
            },
            Err(err) => {
                tracing::info!("OS keyring not available, using local vault fallback: {err}");
                false
            }
        }
    }

    fn machine_salt() -> Vec<u8> {
        let comp = std::env::var("COMPUTERNAME").unwrap_or_default();
        let user = std::env::var("USERNAME").unwrap_or_default();
        format!("{comp}-{user}-kelvra-voice-salt").into_bytes()
    }

    fn xor(data: &[u8]) -> Vec<u8> {
        let salt = Self::machine_salt();
        data.iter().enumerate().map(|(i, b)| b ^ salt[i % salt.len()]).collect()
    }

    fn load_local(&self) -> BTreeMap<String, String> {
        let Ok(text) = std::fs::read_to_string(&self.vault_file) else {
            return BTreeMap::new();
        };
        if text.trim().is_empty() {
            return BTreeMap::new();
        }
        let Ok(raw) = B64.decode(text.trim().as_bytes()) else {
            tracing::warn!("Could not read local vault: bad encoding");
            return BTreeMap::new();
        };
        let plain = Self::xor(&raw);
        serde_json::from_slice(&plain).unwrap_or_default()
    }

    fn save_local(&self, vault: &BTreeMap<String, String>) {
        let Ok(raw) = serde_json::to_vec(vault) else { return };
        let enc = B64.encode(Self::xor(&raw));
        if let Err(e) = std::fs::write(&self.vault_file, enc) {
            tracing::error!("Could not save local vault: {e}");
        }
    }

    fn entry(&self, prov: &str) -> Option<keyring::Entry> {
        keyring::Entry::new(&self.service_name, prov).ok()
    }

    pub fn set_key(&self, provider: &str, api_key: &str) -> bool {
        let prov = provider.trim().to_lowercase();
        let cleaned = api_key.trim();
        if cleaned.is_empty() {
            return self.delete_key(&prov);
        }
        if self.keyring_available() {
            if let Some(e) = self.entry(&prov) {
                match e.set_password(cleaned) {
                    Ok(()) => return true,
                    Err(err) => tracing::warn!("Keyring write failed, falling back to local vault: {err}"),
                }
            }
        }
        let mut v = self.load_local();
        v.insert(prov, cleaned.to_string());
        self.save_local(&v);
        true
    }

    /// Raw key for backend use only. Never export or log it.
    pub fn get_key(&self, provider: &str) -> Option<String> {
        let prov = provider.trim().to_lowercase();
        if self.keyring_available() {
            if let Some(e) = self.entry(&prov) {
                if let Ok(v) = e.get_password() {
                    if !v.is_empty() {
                        return Some(v);
                    }
                }
            }
        }
        self.load_local().get(&prov).cloned()
    }

    pub fn delete_key(&self, provider: &str) -> bool {
        let prov = provider.trim().to_lowercase();
        if self.keyring_available() {
            if let Some(e) = self.entry(&prov) {
                let _ = e.delete_credential();
            }
        }
        let mut v = self.load_local();
        if v.remove(&prov).is_some() {
            self.save_local(&v);
        }
        true
    }

    /// `dg_l` + 8 bullets + last 4. Keys of 8 chars or fewer are fully masked.
    pub fn mask_key(key: Option<&str>) -> String {
        let Some(k) = key.map(str::trim) else { return String::new() };
        if k.is_empty() {
            return String::new();
        }
        let chars: Vec<char> = k.chars().collect();
        if chars.len() <= 8 {
            return MASK.to_string();
        }
        let prefix: String = chars[..4].iter().collect();
        let suffix: String = chars[chars.len() - 4..].iter().collect();
        format!("{prefix}{MASK}{suffix}")
    }

    pub fn get_masked_key(&self, provider: &str) -> String {
        Self::mask_key(self.get_key(provider).as_deref())
    }

    pub fn has_key(&self, provider: &str) -> bool {
        self.get_key(provider).map(|k| !k.trim().is_empty()).unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vault() -> (CredentialVault, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let v = CredentialVault::with_service(dir.path(), &format!("test-vault-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]));
        v.disable_keyring();
        (v, dir)
    }

    #[test]
    fn key_lifecycle() {
        let (v, _d) = vault();
        assert!(!v.has_key("deepgram"));
        assert!(v.get_key("deepgram").is_none());
        let key = "dg_live_abcdef1234567890abcdef12345678";
        assert!(v.set_key("deepgram", key));
        assert!(v.has_key("deepgram"));
        assert_eq!(v.get_key("deepgram").as_deref(), Some(key));
        let m = v.get_masked_key("deepgram");
        assert!(m.starts_with("dg_l"));
        assert!(m.ends_with("5678"));
        assert!(m.contains(MASK));
        assert!(v.delete_key("deepgram"));
        assert!(!v.has_key("deepgram"));
    }

    #[test]
    fn encrypted_file_fallback() {
        let (v, d) = vault();
        let key = "dg_secret_test_key_xyz987654321";
        v.set_key("deepgram", key);
        let f = d.path().join(".vault.enc");
        assert!(f.exists());
        let content = std::fs::read_to_string(&f).unwrap();
        assert!(!content.contains(key));
        let v2 = CredentialVault::with_service(d.path(), &v.service_name);
        v2.disable_keyring();
        assert_eq!(v2.get_key("deepgram").as_deref(), Some(key));
    }

    #[test]
    fn short_keys_fully_masked() {
        assert_eq!(CredentialVault::mask_key(Some("abc")), MASK);
        assert_eq!(CredentialVault::mask_key(None), "");
    }
}
