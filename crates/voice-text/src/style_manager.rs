//! Port of `src/style_manager.py` (`GET/POST /api/style/settings`).
//!
//! Settings live in `data/style_profiles.json`.

use std::path::{Path, PathBuf};

use parking_lot::Mutex;
use serde_json::{json, Map, Value};

use crate::pytext::{truthy, write_json_pretty};

pub const STYLE_FILE_NAME: &str = "style_profiles.json";

#[derive(Debug, Clone)]
struct StyleState {
    // Python stores whatever the request carried (a string, or null when the
    // client sends null explicitly), so these stay JSON values.
    active_tone: Value,
    filler_filter: Value,
    preserve_jargon: bool,
    auto_punctuate: bool,
    app_profiles: Map<String, Value>,
}

fn default_profiles() -> Map<String, Value> {
    let v = json!({
        "Slack": "casual",
        "Discord": "casual",
        "Gmail": "professional",
        "Outlook": "professional",
        "VS Code": "code",
        "Cursor": "code",
        "Notion": "bullets",
        "Obsidian": "clean",
    });
    match v {
        Value::Object(m) => m,
        _ => Map::new(),
    }
}

impl Default for StyleState {
    fn default() -> Self {
        Self {
            active_tone: json!("clean"),
            filler_filter: json!("full"),
            preserve_jargon: true,
            auto_punctuate: true,
            app_profiles: default_profiles(),
        }
    }
}

pub struct StyleManager {
    file_path: PathBuf,
    state: Mutex<StyleState>,
}

impl StyleManager {
    /// `file_path` is normally `data_dir/style_profiles.json`
    /// (see [`StyleManager::file_in`]).
    pub fn new(file_path: impl AsRef<Path>) -> Self {
        let m = Self { file_path: file_path.as_ref().to_path_buf(), state: Mutex::new(StyleState::default()) };
        m.load();
        m
    }

    pub fn file_in(data_dir: &Path) -> PathBuf {
        data_dir.join(STYLE_FILE_NAME)
    }

    /// Reads the file; when it is missing or unreadable the current values
    /// are written back (Python behavior).
    pub fn load(&self) {
        if self.file_path.exists() {
            let parsed = std::fs::read_to_string(&self.file_path)
                .map_err(|e| e.to_string())
                .and_then(|t| serde_json::from_str::<Value>(&t).map_err(|e| e.to_string()));
            match parsed {
                Ok(Value::Object(data)) => {
                    let mut s = self.state.lock();
                    s.active_tone = data.get("active_tone").cloned().unwrap_or_else(|| json!("clean"));
                    s.filler_filter = data.get("filler_filter").cloned().unwrap_or_else(|| json!("full"));
                    s.preserve_jargon = data.get("preserve_jargon").map(truthy).unwrap_or(true);
                    s.auto_punctuate = data.get("auto_punctuate").map(truthy).unwrap_or(true);
                    if let Some(Value::Object(p)) = data.get("app_profiles") {
                        s.app_profiles = p.clone();
                    }
                    return;
                }
                Ok(_) => tracing::warn!("Could not load style profiles: not a JSON object"),
                Err(e) => tracing::warn!("Could not load style profiles: {e}"),
            }
        }
        self.save();
    }

    pub fn save(&self) -> bool {
        match write_json_pretty(&self.file_path, &self.get_settings()) {
            Ok(()) => true,
            Err(e) => {
                tracing::error!("Failed to save style profiles: {e}");
                false
            }
        }
    }

    /// `GET /api/style/settings`.
    pub fn get_settings(&self) -> Value {
        let s = self.state.lock();
        json!({
            "active_tone": s.active_tone,
            "filler_filter": s.filler_filter,
            "preserve_jargon": s.preserve_jargon,
            "auto_punctuate": s.auto_punctuate,
            "app_profiles": s.app_profiles,
        })
    }

    /// Active tone as a string (`"clean"` when unset or not a string).
    pub fn active_tone(&self) -> String {
        self.state.lock().active_tone.as_str().unwrap_or("clean").to_string()
    }

    /// `POST /api/style/settings`. `updates` must be the request body with
    /// only the keys the client sent (pydantic `exclude_unset=True`).
    pub fn update_settings(&self, updates: &Map<String, Value>) -> Value {
        {
            let mut s = self.state.lock();
            if let Some(v) = updates.get("active_tone") {
                s.active_tone = v.clone();
            }
            if let Some(v) = updates.get("filler_filter") {
                s.filler_filter = v.clone();
            }
            if let Some(v) = updates.get("preserve_jargon") {
                s.preserve_jargon = truthy(v);
            }
            if let Some(v) = updates.get("auto_punctuate") {
                s.auto_punctuate = truthy(v);
            }
            if let Some(Value::Object(p)) = updates.get("app_profiles") {
                for (k, v) in p {
                    s.app_profiles.insert(k.clone(), v.clone());
                }
            }
        }
        self.save();
        self.get_settings()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_written_and_updates_persist() {
        let dir = tempfile::tempdir().unwrap();
        let path = StyleManager::file_in(dir.path());
        let m = StyleManager::new(&path);
        assert!(path.exists());
        let s = m.get_settings();
        assert_eq!(s["active_tone"], "clean");
        assert_eq!(s["filler_filter"], "full");
        assert_eq!(s["preserve_jargon"], true);
        assert_eq!(s["auto_punctuate"], true);
        assert_eq!(s["app_profiles"]["VS Code"], "code");
        assert_eq!(s["app_profiles"].as_object().unwrap().len(), 8);

        let upd = json!({"active_tone": "casual", "preserve_jargon": false, "app_profiles": {"Slack": "professional", "Zed": "code"}});
        let out = m.update_settings(upd.as_object().unwrap());
        assert_eq!(out["active_tone"], "casual");
        assert_eq!(out["preserve_jargon"], false);
        assert_eq!(out["auto_punctuate"], true);
        assert_eq!(out["app_profiles"]["Slack"], "professional");
        assert_eq!(out["app_profiles"]["Zed"], "code");
        assert_eq!(out["app_profiles"]["Discord"], "casual");

        let again = StyleManager::new(&path);
        assert_eq!(again.get_settings(), out);
        assert_eq!(again.active_tone(), "casual");

        // Explicit null is stored as null, like Python; bool(None) is False.
        let nulls = json!({"filler_filter": null, "auto_punctuate": null});
        let out2 = again.update_settings(nulls.as_object().unwrap());
        assert!(out2["filler_filter"].is_null());
        assert_eq!(out2["auto_punctuate"], false);
    }

    #[test]
    fn corrupt_file_is_rewritten_with_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let path = StyleManager::file_in(dir.path());
        std::fs::write(&path, "{not json").unwrap();
        let m = StyleManager::new(&path);
        assert_eq!(m.get_settings()["active_tone"], "clean");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(serde_json::from_str::<Value>(&text).is_ok());
    }
}
