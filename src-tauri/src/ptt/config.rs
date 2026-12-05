//! `data/desktop_ptt.json`: load, validate, save.

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::keys;

/// Default shortcut. Right Ctrl: no app binds a lone Right Ctrl press, it sits under the right
/// thumb or little finger on almost every keyboard, and swallowing it only costs right-hand
/// Ctrl chords, which Left Ctrl still covers. F-keys are taken by common apps (F9 is "toggle
/// breakpoint" in VS Code, F5 reloads browsers), and Caps Lock is missing on some layouts.
pub const DEFAULT_KEY: &str = "RightCtrl";
pub const FILE_NAME: &str = "desktop_ptt.json";

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum TalkMode {
    /// Hold the key while speaking; release stops.
    Hold,
    /// Press once to start, press again to stop (no need to keep a key held).
    Toggle,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum InsertMode {
    /// Type the text with Unicode key events.
    Type,
    /// Put the text on the clipboard, press Ctrl+V, restore the previous text clipboard.
    Paste,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct PttConfig {
    pub enabled: bool,
    pub key: String,
    pub insert_mode: InsertMode,
    pub mode: TalkMode,
    /// With `insert_mode = type`, paste instead when the text is longer than `long_text_chars`.
    pub paste_long_text: bool,
    pub long_text_chars: u32,
    /// Stop a session that never saw its key-up (lock screen, focus lost) after this long.
    pub max_session_secs: u32,
}

impl Default for PttConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            key: DEFAULT_KEY.to_string(),
            insert_mode: InsertMode::Type,
            mode: TalkMode::Hold,
            paste_long_text: true,
            long_text_chars: 400,
            max_session_secs: 120,
        }
    }
}

impl PttConfig {
    /// Check every field and normalise the key name. Returns the cleaned config.
    pub fn validated(mut self) -> Result<Self, String> {
        self.key = keys::canonical_name(self.key.trim())?;
        if !(50..=20_000).contains(&self.long_text_chars) {
            return Err("long_text_chars must be between 50 and 20000.".into());
        }
        if !(10..=600).contains(&self.max_session_secs) {
            return Err("max_session_secs must be between 10 and 600.".into());
        }
        Ok(self)
    }
}

/// Load the config. A missing file gives the defaults; an unreadable or invalid one gives the
/// defaults plus a warning for the status line (the file is left as it is).
pub fn load(path: &Path) -> (PttConfig, Option<String>) {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (PttConfig::default(), None),
        Err(e) => return (PttConfig::default(), Some(format!("Could not read {FILE_NAME}: {e}. Using defaults."))),
    };
    match serde_json::from_str::<PttConfig>(&text).map_err(|e| e.to_string()).and_then(PttConfig::validated) {
        Ok(c) => (c, None),
        Err(e) => (PttConfig::default(), Some(format!("{FILE_NAME} is invalid ({e}). Using defaults."))),
    }
}

/// Write atomically (temp file, then rename over the old one).
pub fn save(path: &Path, cfg: &PttConfig) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
    }
    let body = serde_json::to_string_pretty(cfg).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, body).map_err(|e| format!("Could not write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("Could not save {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_documented_file() {
        let c = PttConfig::default();
        let v = serde_json::to_value(&c).unwrap();
        assert_eq!(v["enabled"], true);
        assert_eq!(v["key"], "RightCtrl");
        assert_eq!(v["insert_mode"], "type");
        assert_eq!(v["mode"], "hold");
        assert!(c.clone().validated().is_ok());
    }

    #[test]
    fn missing_file_gives_defaults_without_warning() {
        let dir = tempfile::tempdir().unwrap();
        let (c, warn) = load(&dir.path().join(FILE_NAME));
        assert_eq!(c, PttConfig::default());
        assert!(warn.is_none());
    }

    #[test]
    fn save_then_load_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join(FILE_NAME);
        let c = PttConfig { key: "Ctrl+Shift+Space".into(), mode: TalkMode::Toggle, insert_mode: InsertMode::Paste, ..Default::default() };
        save(&path, &c).unwrap();
        let (back, warn) = load(&path);
        assert!(warn.is_none());
        assert_eq!(back, c);
        assert!(!path.with_extension("json.tmp").exists());
    }

    #[test]
    fn partial_file_fills_defaults_and_normalises_key() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE_NAME);
        std::fs::write(&path, r#"{"enabled":false,"key":"f9"}"#).unwrap();
        let (c, warn) = load(&path);
        assert!(warn.is_none());
        assert!(!c.enabled);
        assert_eq!(c.key, "F9");
        assert_eq!(c.mode, TalkMode::Hold);
    }

    #[test]
    fn invalid_file_falls_back_with_warning() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE_NAME);
        for body in [r#"{"key":"A"}"#, r#"{"mode":"sometimes"}"#, "not json", r#"{"max_session_secs":1}"#] {
            std::fs::write(&path, body).unwrap();
            let (c, warn) = load(&path);
            assert_eq!(c, PttConfig::default(), "{body}");
            assert!(warn.is_some(), "{body}");
        }
    }

    #[test]
    fn validation_rejects_bad_values() {
        let bad_key = PttConfig { key: "Enter".into(), ..Default::default() };
        assert!(bad_key.validated().is_err());
        let bad_len = PttConfig { long_text_chars: 10, ..Default::default() };
        assert!(bad_len.validated().is_err());
        let bad_max = PttConfig { max_session_secs: 9999, ..Default::default() };
        assert!(bad_max.validated().is_err());
    }
}
