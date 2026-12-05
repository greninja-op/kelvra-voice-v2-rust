//! Port of `src/dictation_packs.py`.
//!
//! Domain dictation packs (code / medical / legal) layered on the auto-learn
//! [`CorrectionDictionary`]. Packs install through the same dictionary write
//! path with provenance `added_via = "pack:<name>"`, so uninstall removes
//! exactly that pack's entries and never user entries.
//!
//! Precedence, enforced at this layer (not in `apply`): user > pack >
//! auto-learn. Lifecycle methods take an explicit `&mut CorrectionDictionary`
//! so tests can inject an isolated one; there is no global singleton.

use std::path::{Path, PathBuf};

use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::database::{normalize_language_scope, normalize_speaker_scope, DEFAULT_LANGUAGE_SCOPE, DEFAULT_SPEAKER_SCOPE};
use crate::dictionary::CorrectionDictionary;
use crate::transcript_memory::now_epoch;

pub const PACK_FORMAT_VERSION: i64 = 1;
pub const PACK_ADDED_VIA_PREFIX: &str = "pack:";
const MAX_PACK_ENTRIES: usize = 200;

static PACK_NAME_RX: Lazy<Regex> = Lazy::new(|| Regex::new(r"^[a-z0-9][a-z0-9_-]{0,31}$").unwrap());

/// Error surface mirroring the Python exceptions the routes translate to HTTP.
#[derive(Debug, Clone)]
pub enum PackError {
    /// `FileNotFoundError` -> HTTP 404.
    NotFound(String),
    /// `ValueError` -> HTTP 400.
    Invalid(String),
    /// `RuntimeError` -> HTTP 400.
    Runtime(String),
}

impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PackError::NotFound(s) | PackError::Invalid(s) | PackError::Runtime(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for PackError {}

/// One validated pack entry.
#[derive(Debug, Clone)]
pub struct PackEntry {
    pub phrase: String,
    pub replacement: String,
    pub category: String,
    pub language: String,
    pub speaker_id: String,
}

/// A validated, normalized pack.
#[derive(Debug, Clone)]
pub struct Pack {
    pub name: String,
    pub version: String,
    pub language: String,
    pub description: String,
    pub entries: Vec<PackEntry>,
}

/// Validate raw pack JSON and return a normalized [`Pack`].
pub fn validate_pack(data: &Value, source: &str) -> Result<Pack, PackError> {
    let obj = match data {
        Value::Object(m) => m,
        _ => return Err(PackError::Invalid(format!("{source}: pack must be a JSON object."))),
    };
    if obj.get("pack_format").and_then(|v| v.as_i64()) != Some(PACK_FORMAT_VERSION) {
        return Err(PackError::Invalid(format!(
            "{source}: unsupported pack_format (expected {PACK_FORMAT_VERSION})."
        )));
    }
    let name = obj.get("name").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    if !PACK_NAME_RX.is_match(&name) {
        return Err(PackError::Invalid(format!(
            "{source}: invalid pack name '{name}' (1-32 chars of [a-z0-9_-], starting alphanumeric)."
        )));
    }
    let version = obj.get("version").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    if version.is_empty() || version.len() > 32 {
        return Err(PackError::Invalid(format!(
            "{source}: version must be a non-empty string (<=32 chars)."
        )));
    }
    let language = normalize_language_scope(obj.get("language").and_then(|v| v.as_str()));
    let description: String = obj
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .chars()
        .take(280)
        .collect();
    let entries = match obj.get("entries") {
        Some(Value::Array(a)) if (1..=MAX_PACK_ENTRIES).contains(&a.len()) => a,
        _ => {
            return Err(PackError::Invalid(format!(
                "{source}: entries must be a list of 1..{MAX_PACK_ENTRIES} items."
            )))
        }
    };
    let mut normalized = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (i, item) in entries.iter().enumerate() {
        let where_ = format!("{source} entry #{i}");
        let m = match item {
            Value::Object(m) => m,
            _ => return Err(PackError::Invalid(format!("{where_}: must be an object."))),
        };
        let phrase = m.get("phrase").and_then(|v| v.as_str()).unwrap_or("").trim().to_lowercase();
        let replacement = m.get("replacement").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        if phrase.is_empty() || replacement.is_empty() {
            return Err(PackError::Invalid(format!("{where_}: phrase and replacement must be non-empty.")));
        }
        if phrase.chars().count() > 80 || replacement.chars().count() > 160 {
            return Err(PackError::Invalid(format!("{where_}: phrase (<=80) or replacement (<=160) too long.")));
        }
        if phrase == replacement {
            return Err(PackError::Invalid(format!("{where_}: phrase equals replacement (no-op).")));
        }
        let category: String = {
            let c = m.get("category").and_then(|v| v.as_str()).unwrap_or("general").trim().chars().take(32).collect::<String>();
            if c.is_empty() { "general".to_string() } else { c }
        };
        let entry_lang = normalize_language_scope(m.get("language").and_then(|v| v.as_str()).or(Some(&language)));
        let entry_spk = match normalize_speaker_scope(m.get("speaker_id").and_then(|v| v.as_str())) {
            Ok(s) => s,
            Err(e) => return Err(PackError::Invalid(format!("{where_}: bad speaker_id: {e}"))),
        };
        let key = (phrase.clone(), entry_lang.clone(), entry_spk.clone());
        if !seen.insert(key) {
            return Err(PackError::Invalid(format!("{where_}: duplicate phrase '{phrase}' for same scope.")));
        }
        normalized.push(PackEntry {
            phrase,
            replacement,
            category,
            language: entry_lang,
            speaker_id: entry_spk,
        });
    }
    Ok(Pack { name, version, language, description, entries: normalized })
}

/// Install / enable / disable lifecycle for domain dictation packs.
pub struct DictationPackManager {
    pub packs_dir: PathBuf,
    pub state_path: PathBuf,
}

impl DictationPackManager {
    pub fn new(packs_dir: impl Into<PathBuf>, state_path: impl Into<PathBuf>) -> Self {
        Self { packs_dir: packs_dir.into(), state_path: state_path.into() }
    }

    // ---- pack loading ------------------------------------------------------

    fn pack_file(&self, name: &str) -> Result<PathBuf, PackError> {
        if !PACK_NAME_RX.is_match(name) {
            return Err(PackError::Invalid(format!("Invalid pack name '{name}'.")));
        }
        Ok(self.packs_dir.join(format!("{name}.json")))
    }

    /// Shipped pack names (stems of `*.json`), sorted.
    pub fn available_packs(&self) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&self.packs_dir) {
            for entry in rd.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("json") {
                    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                        names.push(stem.to_string());
                    }
                }
            }
        }
        names.sort();
        names
    }

    /// Load + validate a pack file.
    pub fn load_pack(&self, name: &str) -> Result<Pack, PackError> {
        let path = self.pack_file(name)?;
        if !path.exists() {
            return Err(PackError::NotFound(format!("Dictation pack '{name}' not found.")));
        }
        let text = std::fs::read_to_string(&path)
            .map_err(|e| PackError::Invalid(format!("Pack '{name}' unreadable: {e}")))?;
        let data: Value = serde_json::from_str(&text)
            .map_err(|e| PackError::Invalid(format!("Pack '{name}' is not valid JSON: {e}")))?;
        let pack = validate_pack(&data, &format!("pack '{name}'"))?;
        if pack.name != name {
            return Err(PackError::Invalid(format!(
                "Pack file {name}.json declares name '{}' (mismatch).",
                pack.name
            )));
        }
        Ok(pack)
    }

    // ---- runtime state -----------------------------------------------------

    fn load_state(&self) -> Map<String, Value> {
        std::fs::read_to_string(&self.state_path)
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .and_then(|v| if let Value::Object(m) = v { Some(m) } else { None })
            .unwrap_or_default()
    }

    fn save_state(&self, state: &Map<String, Value>) {
        if let Some(parent) = self.state_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        if let Ok(s) = serde_json::to_string_pretty(&Value::Object(state.clone())) {
            std::fs::write(&self.state_path, s).ok();
        }
    }

    fn pack_state(&self, name: &str) -> Map<String, Value> {
        match self.load_state().get(name) {
            Some(Value::Object(m)) => m.clone(),
            _ => Map::new(),
        }
    }

    fn set_pack_state(&self, name: &str, info: Option<Map<String, Value>>) {
        let mut state = self.load_state();
        match info {
            None => {
                state.remove(name);
            }
            Some(m) => {
                state.insert(name.to_string(), Value::Object(m));
            }
        }
        self.save_state(&state);
    }

    // ---- read-only views over the dictionary -------------------------------

    fn current_record(
        cd: &CorrectionDictionary,
        phrase: &str,
        language: &str,
        speaker: &str,
    ) -> Option<(String, String)> {
        // Returns (replacement, added_via) when a record exists in that scope.
        let key = phrase.trim().to_lowercase();
        let rec = if !speaker.is_empty() {
            cd.speaker_words.get(speaker).and_then(|m| m.get(language)).and_then(|b| b.get(&key))
        } else if language == DEFAULT_LANGUAGE_SCOPE {
            cd.words.get(&key)
        } else {
            cd.lang_words.get(language).and_then(|b| b.get(&key))
        };
        rec.map(|r| (r.replacement.clone(), r.added_via.clone()))
    }

    fn is_dismissed(cd: &CorrectionDictionary, pack_name: &str, phrase: &str) -> bool {
        let key = phrase.trim().to_lowercase();
        match cd.suggestions.get(&key) {
            Some(Value::Object(m)) => {
                m.get("pack").and_then(|v| v.as_str()) == Some(pack_name)
                    && m.get("status").and_then(|v| v.as_str()) == Some("dismissed")
            }
            _ => false,
        }
    }

    fn scan_owned(cd: &CorrectionDictionary, pack_name: &str) -> Vec<(String, String, String)> {
        let want = format!("{PACK_ADDED_VIA_PREFIX}{pack_name}");
        let mut targets = Vec::new();
        for (phrase, rec) in &cd.words {
            if rec.added_via == want {
                targets.push((phrase.clone(), DEFAULT_LANGUAGE_SCOPE.to_string(), DEFAULT_SPEAKER_SCOPE.to_string()));
            }
        }
        for (scope, bucket) in &cd.lang_words {
            for (phrase, rec) in bucket {
                if rec.added_via == want {
                    targets.push((phrase.clone(), scope.clone(), DEFAULT_SPEAKER_SCOPE.to_string()));
                }
            }
        }
        for (speaker, lang_map) in &cd.speaker_words {
            for (scope, bucket) in lang_map {
                for (phrase, rec) in bucket {
                    if rec.added_via == want {
                        targets.push((phrase.clone(), scope.clone(), speaker.clone()));
                    }
                }
            }
        }
        targets
    }

    // ---- write path (precedence enforced here) -----------------------------

    fn write_pack_entry(
        &self,
        cd: &mut CorrectionDictionary,
        pack_name: &str,
        entry: &PackEntry,
    ) -> (String, String) {
        if Self::is_dismissed(cd, pack_name, &entry.phrase) {
            return ("dismissed".into(), "dismissed in review; skipped".into());
        }
        let want = format!("{PACK_ADDED_VIA_PREFIX}{pack_name}");
        if let Some((_, via)) = Self::current_record(cd, &entry.phrase, &entry.language, &entry.speaker_id) {
            if via == want {
                // reinstall over our own entry: idempotent overwrite.
            } else if via.starts_with(PACK_ADDED_VIA_PREFIX) {
                return ("conflict".into(), format!("owned by {via}; kept"));
            } else if via.starts_with("auto") {
                // pack outranks auto-learned: overwrite.
            } else {
                return ("conflict".into(), "user entry wins; kept".into());
            }
        }
        let ok = cd.add_word(
            &entry.phrase,
            &entry.replacement,
            &entry.category,
            &want,
            &entry.language,
            &entry.speaker_id,
        );
        if !ok {
            return ("error".into(), "dictionary write path rejected entry".into());
        }
        ("installed".into(), want)
    }

    fn write_all(
        &self,
        cd: &mut CorrectionDictionary,
        pack: &Pack,
    ) -> (Vec<String>, Map<String, Value>, Vec<String>, Map<String, Value>) {
        let mut installed = Vec::new();
        let mut conflicts = Map::new();
        let mut dismissed = Vec::new();
        let mut errors = Map::new();
        for entry in &pack.entries {
            let (status, detail) = self.write_pack_entry(cd, &pack.name, entry);
            match status.as_str() {
                "installed" => installed.push(entry.phrase.clone()),
                "conflict" => {
                    conflicts.insert(entry.phrase.clone(), json!(detail));
                }
                "dismissed" => dismissed.push(entry.phrase.clone()),
                _ => {
                    errors.insert(entry.phrase.clone(), json!(detail));
                }
            }
        }
        (installed, conflicts, dismissed, errors)
    }

    fn remove_owned(&self, cd: &mut CorrectionDictionary, pack_name: &str) -> (i64, Vec<String>) {
        let mut removed = 0i64;
        let mut kept = Vec::new();
        for (phrase, lang, spk) in Self::scan_owned(cd, pack_name) {
            if !spk.is_empty() {
                cd.remove_word(&phrase, Some(&lang), Some(&spk));
            } else {
                cd.remove_word(&phrase, Some(&lang), None);
            }
            if Self::current_record(cd, &phrase, &lang, &spk).is_none() {
                removed += 1;
            } else {
                kept.push(phrase);
            }
        }
        (removed, kept)
    }

    // ---- public lifecycle --------------------------------------------------

    /// List shipped packs with live installed/enabled state.
    pub fn list_packs(&self, cd: &CorrectionDictionary) -> Vec<Value> {
        let mut out = Vec::new();
        for name in self.available_packs() {
            let st = self.pack_state(&name);
            match self.load_pack(&name) {
                Err(e) => out.push(json!({
                    "name": name,
                    "valid": false,
                    "error": e.to_string(),
                    "installed": st.get("installed").and_then(|v| v.as_bool()).unwrap_or(false),
                    "enabled": st.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false),
                })),
                Ok(pack) => out.push(json!({
                    "name": name,
                    "valid": true,
                    "version": pack.version,
                    "language": pack.language,
                    "description": pack.description,
                    "entry_count": pack.entries.len(),
                    "installed": st.get("installed").and_then(|v| v.as_bool()).unwrap_or(false),
                    "enabled": st.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false),
                    "staged": st.get("staged").and_then(|v| v.as_bool()).unwrap_or(false),
                    "live_entries": Self::scan_owned(cd, &name).len(),
                })),
            }
        }
        out
    }

    /// Pack detail: file content + state + per-entry live presence.
    pub fn get_pack(&self, cd: &CorrectionDictionary, name: &str) -> Result<Value, PackError> {
        let pack = self.load_pack(name)?;
        let st = self.pack_state(&pack.name);
        let want = format!("{PACK_ADDED_VIA_PREFIX}{}", pack.name);
        let entries: Vec<Value> = pack
            .entries
            .iter()
            .map(|e| {
                let present = Self::current_record(cd, &e.phrase, &e.language, &e.speaker_id)
                    .map(|(_, via)| via == want)
                    .unwrap_or(false);
                json!({
                    "phrase": e.phrase,
                    "replacement": e.replacement,
                    "category": e.category,
                    "language": e.language,
                    "speaker_id": e.speaker_id,
                    "present": present,
                    "dismissed": Self::is_dismissed(cd, &pack.name, &e.phrase),
                })
            })
            .collect();
        Ok(json!({
            "name": pack.name,
            "version": pack.version,
            "language": pack.language,
            "description": pack.description,
            "entry_count": entries.len(),
            "installed": st.get("installed").and_then(|v| v.as_bool()).unwrap_or(false),
            "enabled": st.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false),
            "staged": st.get("staged").and_then(|v| v.as_bool()).unwrap_or(false),
            "entries": entries,
        }))
    }

    /// Explicit install. `review = true` stages entries for accept/dismiss.
    pub fn install_pack(
        &self,
        cd: &mut CorrectionDictionary,
        name: &str,
        review: bool,
    ) -> Result<Value, PackError> {
        if review {
            return self.stage_pack_for_review(cd, name);
        }
        let pack = self.load_pack(name)?;
        let (installed, conflicts, dismissed, errors) = self.write_all(cd, &pack);
        let mut st = Map::new();
        st.insert("installed".into(), json!(true));
        st.insert("enabled".into(), json!(true));
        st.insert("version".into(), json!(pack.version));
        st.insert("language".into(), json!(pack.language));
        st.insert("installed_at".into(), json!(now_epoch()));
        st.insert("installed_entries".into(), json!(installed.len()));
        st.insert("conflicts".into(), Value::Object(conflicts.clone()));
        st.insert("dismissed_skipped".into(), json!(dismissed));
        self.set_pack_state(&pack.name, Some(st));
        Ok(json!({
            "success": true,
            "pack": pack.name,
            "version": pack.version,
            "mode": "direct",
            "installed": installed.len(),
            "conflicts": conflicts,
            "dismissed_skipped": dismissed,
            "errors": errors,
        }))
    }

    /// Copy pack entries into the suggestions flow as pending review.
    pub fn stage_pack_for_review(
        &self,
        cd: &mut CorrectionDictionary,
        name: &str,
    ) -> Result<Value, PackError> {
        let pack = self.load_pack(name)?;
        let want = format!("{PACK_ADDED_VIA_PREFIX}{}", pack.name);
        let mut staged = Vec::new();
        let mut already = Vec::new();
        let mut skipped = Map::new();
        for entry in &pack.entries {
            let key = entry.phrase.clone();
            if let Some((_, via)) = Self::current_record(cd, &key, &entry.language, &entry.speaker_id) {
                if via == want {
                    already.push(key);
                    continue;
                }
            }
            let existing = cd.suggestions.get(&key).cloned();
            if let Some(Value::Object(ex)) = &existing {
                let ex_pack = ex.get("pack").and_then(|v| v.as_str()).unwrap_or("");
                let ex_status = ex.get("status").and_then(|v| v.as_str()).unwrap_or("");
                if !ex_pack.is_empty() && ex_pack != pack.name && ex_status == "pending" {
                    skipped.insert(key, json!(format!("pending review for pack '{ex_pack}'; kept")));
                    continue;
                }
            }
            let occurrences = match &existing {
                Some(Value::Object(ex)) => ex.get("occurrences").and_then(|v| v.as_i64()).unwrap_or(1).max(1),
                _ => 1,
            };
            cd.suggestions.insert(
                key.clone(),
                json!({
                    "proposed_replacement": entry.replacement,
                    "occurrences": occurrences,
                    "category": entry.category,
                    "status": "pending",
                    "pack": pack.name,
                    "pack_version": pack.version,
                    "language": entry.language,
                    "speaker_id": entry.speaker_id,
                }),
            );
            staged.push(key);
        }
        cd.save_suggestions();
        let mut st = self.pack_state(&pack.name);
        st.insert("staged".into(), json!(true));
        st.insert("staged_at".into(), json!(now_epoch()));
        st.insert("staged_count".into(), json!(staged.len()));
        st.insert("version".into(), json!(pack.version));
        st.insert("language".into(), json!(pack.language));
        st.entry("installed".to_string()).or_insert(json!(false));
        st.entry("enabled".to_string()).or_insert(json!(false));
        self.set_pack_state(&pack.name, Some(st));
        Ok(json!({
            "success": true,
            "pack": pack.name,
            "version": pack.version,
            "mode": "review",
            "staged": staged.len(),
            "already_installed": already.len(),
            "skipped": skipped,
            "review_hint": "Review per entry via GET /api/dictionary/suggestions and POST /api/dictionary/suggestions/accept|dismiss.",
        }))
    }

    /// Re-add an installed pack's entries (still skips user conflicts).
    pub fn enable_pack(&self, cd: &mut CorrectionDictionary, name: &str) -> Result<Value, PackError> {
        let pack = self.load_pack(name)?;
        let mut st = self.pack_state(&pack.name);
        if !st.get("installed").and_then(|v| v.as_bool()).unwrap_or(false) {
            return Err(PackError::Runtime(format!(
                "Pack '{name}' is not installed; install it first (POST /api/dictionary/packs/{name}/install)."
            )));
        }
        if st.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false) {
            return Ok(json!({
                "success": true,
                "pack": pack.name,
                "action": "already-enabled",
                "live_entries": Self::scan_owned(cd, &pack.name).len(),
            }));
        }
        let (installed, conflicts, dismissed, errors) = self.write_all(cd, &pack);
        st.insert("enabled".into(), json!(true));
        st.insert("version".into(), json!(pack.version));
        st.insert("installed_entries".into(), json!(installed.len()));
        st.insert("conflicts".into(), Value::Object(conflicts.clone()));
        st.insert("dismissed_skipped".into(), json!(dismissed));
        self.set_pack_state(&pack.name, Some(st));
        Ok(json!({
            "success": true,
            "pack": pack.name,
            "action": "enabled",
            "installed": installed.len(),
            "conflicts": conflicts,
            "dismissed_skipped": dismissed,
            "errors": errors,
        }))
    }

    /// Remove an installed pack's owned entries; stays installed.
    pub fn disable_pack(&self, cd: &mut CorrectionDictionary, name: &str) -> Result<Value, PackError> {
        self.pack_file(name)?; // validates the name even if state exists
        let mut st = self.pack_state(name);
        if !st.get("installed").and_then(|v| v.as_bool()).unwrap_or(false) {
            return Err(PackError::Runtime(format!("Pack '{name}' is not installed; nothing to disable.")));
        }
        let (removed, kept) = self.remove_owned(cd, name);
        st.insert("enabled".into(), json!(false));
        self.set_pack_state(name, Some(st));
        Ok(json!({"success": true, "pack": name, "action": "disabled", "removed": removed, "kept": kept}))
    }

    /// Remove exactly this pack's entries + its pending staged reviews.
    pub fn uninstall_pack(&self, cd: &mut CorrectionDictionary, name: &str) -> Result<Value, PackError> {
        self.pack_file(name)?; // validates the name; file itself not required
        let (removed, kept) = self.remove_owned(cd, name);
        let mut dropped = 0i64;
        let keys: Vec<String> = cd.suggestions.keys().cloned().collect();
        for key in keys {
            let drop = matches!(
                cd.suggestions.get(&key),
                Some(Value::Object(m))
                    if m.get("pack").and_then(|v| v.as_str()) == Some(name)
                        && m.get("status").and_then(|v| v.as_str()) == Some("pending")
            );
            if drop {
                cd.suggestions.remove(&key);
                dropped += 1;
            }
        }
        if dropped > 0 {
            cd.save_suggestions();
        }
        self.set_pack_state(name, None);
        Ok(json!({
            "success": true,
            "pack": name,
            "action": "uninstalled",
            "pending_review_dropped": dropped,
            "removed": removed,
            "kept": kept,
        }))
    }
}

/// Default shipped packs directory for a given base dir (`<base>/packs`).
pub fn default_packs_dir(base_dir: &Path) -> PathBuf {
    base_dir.join("packs")
}
