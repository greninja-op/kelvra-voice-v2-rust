//! Port of `src/dictionary.py`.
//!
//! The correction dictionary: domain vocabulary substitution (per-language and
//! per-speaker scope), voice casing macros, snippets, Wispr-Flow tones,
//! auto-learning suggestions, in-place voice edits, and the post-paste
//! auto-learn watcher. Persists to a JSON file and to the shared SQLite store
//! exactly as the Python module does.
//!
//! Constructed with an explicit [`Arc<EchoScribeDb>`] and explicit file paths;
//! there is no global singleton.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use once_cell::sync::Lazy;
use regex::{NoExpand, Regex};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::database::{
    normalize_language_scope, normalize_speaker_scope, EchoScribeDb, DEFAULT_LANGUAGE_SCOPE,
    DEFAULT_SPEAKER_SCOPE,
};

static FILLER_WORDS: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)\b(um+|uh+|er+|ah+|like,\s*|you know,\s*|basically,\s*|literally,\s*)\b")
        .unwrap()
});

static WORD_TOKEN_RX: Lazy<Regex> = Lazy::new(|| Regex::new(r"[a-zA-Z0-9_\-]+").unwrap());
static PACK_NAME_RX: Lazy<Regex> = Lazy::new(|| Regex::new(r"^[a-z0-9][a-z0-9_-]{0,31}$").unwrap());

static HWS_RX: Lazy<Regex> = Lazy::new(|| Regex::new(r"[^\S\r\n]+").unwrap());
static BLANK_LINES_RX: Lazy<Regex> = Lazy::new(|| Regex::new(r"\n{3,}").unwrap());
static BULLET_SPLIT_RX: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[.!?\n]+|\band\s+also\s+|\bnext\s+").unwrap());
static CODE_STATUS_RX: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)\b(status\s+code\s+\d+)\b").unwrap());
static CODE_VERB_RX: Lazy<Regex> = Lazy::new(|| Regex::new(r"\b(GET|POST|PUT|DELETE|PATCH)\b").unwrap());

static CAMEL_RX: Lazy<fancy_regex::Regex> = Lazy::new(|| {
    fancy_regex::Regex::new(r"(?i)\bcamel\s+case\s+([a-zA-Z0-9_ ]+?)(?=[.,;!?]|$)").unwrap()
});
static SNAKE_RX: Lazy<fancy_regex::Regex> = Lazy::new(|| {
    fancy_regex::Regex::new(r"(?i)\bsnake\s+case\s+([a-zA-Z0-9_ ]+?)(?=[.,;!?]|$)").unwrap()
});
static KEBAB_RX: Lazy<fancy_regex::Regex> = Lazy::new(|| {
    fancy_regex::Regex::new(r"(?i)\bkebab\s+case\s+([a-zA-Z0-9_ ]+?)(?=[.,;!?]|$)").unwrap()
});

// Professional-tone colloquialism map, in Python insertion order.
static PROF_REPLACEMENTS: Lazy<Vec<(Regex, &'static str)>> = Lazy::new(|| {
    [
        (r"(?i)\bgonna\b", "going to"),
        (r"(?i)\bwanna\b", "wish to"),
        (r"(?i)\bgotta\b", "need to"),
        (r"(?i)\bkinda\b", "somewhat"),
        (r"(?i)\byeah\b", "yes"),
        (r"(?i)\bhey\b", "Greetings"),
    ]
    .iter()
    .map(|(p, r)| (Regex::new(p).unwrap(), *r))
    .collect()
});

static COMMON_TECH_CANDIDATES: Lazy<Vec<(&'static str, &'static str)>> = Lazy::new(|| {
    vec![
        ("supabase", "Supabase"),
        ("postgresql", "PostgreSQL"),
        ("postgres", "PostgreSQL"),
        ("prisma", "Prisma"),
        ("redis", "Redis"),
        ("graphql", "GraphQL"),
        ("tailwind", "TailwindCSS"),
        ("celery", "Celery"),
        ("rabbitmq", "RabbitMQ"),
        ("oauth", "OAuth2"),
        ("jwt", "JWT"),
        ("webrtc", "WebRTC"),
        ("websocket", "WebSocket"),
        ("websockets", "WebSockets"),
        ("langchain", "LangChain"),
        ("llamaindex", "LlamaIndex"),
        ("chromadb", "ChromaDB"),
    ]
});

fn tech_candidate(word: &str) -> Option<&'static str> {
    COMMON_TECH_CANDIDATES
        .iter()
        .find(|(k, _)| *k == word)
        .map(|(_, v)| *v)
}

/// One dictionary entry record (`dictionary.py` word dict).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordRecord {
    pub replacement: String,
    #[serde(default = "default_category")]
    pub category: String,
    #[serde(default = "default_added_via")]
    pub added_via: String,
    #[serde(default)]
    pub first_seen: Option<f64>,
    #[serde(default = "default_language")]
    pub language: String,
    #[serde(default)]
    pub speaker_id: String,
}

fn default_category() -> String {
    "code".to_string()
}
fn default_added_via() -> String {
    "manual".to_string()
}
fn default_language() -> String {
    DEFAULT_LANGUAGE_SCOPE.to_string()
}

impl WordRecord {
    fn is_pack_owned(&self) -> bool {
        self.added_via.starts_with("pack:")
    }
}

/// Correction dictionary engine (`dictionary.py::CorrectionDictionary`).
pub struct CorrectionDictionary {
    pub filepath: PathBuf,
    pub snippets_path: PathBuf,
    pub suggestions_path: PathBuf,
    db: Arc<EchoScribeDb>,

    /// Shared global (default-language) entries: phrase -> record.
    pub words: HashMap<String, WordRecord>,
    /// Language scope -> phrase -> record (non-default scopes only).
    pub lang_words: HashMap<String, HashMap<String, WordRecord>>,
    /// Speaker -> language scope -> phrase -> record.
    pub speaker_words: HashMap<String, HashMap<String, HashMap<String, WordRecord>>>,
    /// `trigger -> expansion`.
    pub snippets: HashMap<String, String>,
    /// `phrase -> suggestion object` (arbitrary keys, matching the Python dict).
    pub suggestions: HashMap<String, Value>,
    /// Casing/macro patterns surfaced through `get_all` (not applied directly).
    pub patterns: Vec<Value>,
}

impl CorrectionDictionary {
    /// Build a dictionary, loading from SQLite (preferred) or JSON fallback.
    pub fn new(
        db: Arc<EchoScribeDb>,
        filepath: impl Into<PathBuf>,
        snippets_path: impl Into<PathBuf>,
        suggestions_path: impl Into<PathBuf>,
    ) -> Self {
        let mut cd = Self {
            filepath: filepath.into(),
            snippets_path: snippets_path.into(),
            suggestions_path: suggestions_path.into(),
            db,
            words: HashMap::new(),
            lang_words: HashMap::new(),
            speaker_words: HashMap::new(),
            snippets: HashMap::new(),
            suggestions: HashMap::new(),
            patterns: Vec::new(),
        };
        cd.load();
        cd.load_snippets();
        cd.load_suggestions();
        cd
    }

    /// Reset in-memory buckets (used by tests injecting an isolated store).
    pub fn clear_words(&mut self) {
        self.words.clear();
        self.lang_words.clear();
        self.speaker_words.clear();
    }

    // ---- loading / persistence --------------------------------------------

    fn load(&mut self) {
        let db_res = self.db.get_all_dictionary();
        if !db_res.words.is_empty() {
            self.words.clear();
            self.lang_words.clear();
            self.speaker_words.clear();
            for e in db_res.entries {
                let scope = normalize_language_scope(Some(&e.language));
                let speaker = if e.speaker_id.is_empty() {
                    DEFAULT_SPEAKER_SCOPE.to_string()
                } else {
                    normalize_speaker_scope(Some(&e.speaker_id)).unwrap_or_default()
                };
                let record = WordRecord {
                    replacement: e.replacement,
                    category: e.category,
                    added_via: e.added_via,
                    first_seen: None,
                    language: scope.clone(),
                    speaker_id: speaker.clone(),
                };
                if !speaker.is_empty() {
                    self.speaker_words
                        .entry(speaker)
                        .or_default()
                        .entry(scope)
                        .or_default()
                        .insert(e.phrase, record);
                } else if scope == DEFAULT_LANGUAGE_SCOPE {
                    self.words.insert(e.phrase, record);
                } else {
                    self.lang_words.entry(scope).or_default().insert(e.phrase, record);
                }
            }
            return;
        }

        if !self.filepath.exists() {
            if let Some(parent) = self.filepath.parent() {
                std::fs::create_dir_all(parent).ok();
            }
            self.save_defaults();
        }
        match std::fs::read_to_string(&self.filepath).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) {
            Some(data) => self.load_from_json_value(&data),
            None => {
                self.words.clear();
                self.lang_words.clear();
                self.speaker_words.clear();
                self.patterns.clear();
            }
        }
    }

    fn load_from_json_value(&mut self, data: &Value) {
        self.words.clear();
        self.lang_words.clear();
        self.speaker_words.clear();
        if let Some(Value::Object(raw_words)) = data.get("words") {
            for (k, v) in raw_words {
                match v {
                    Value::Object(_) => {
                        let scope = normalize_language_scope(v.get("language").and_then(|x| x.as_str()));
                        let speaker = match v.get("speaker_id").and_then(|x| x.as_str()) {
                            Some(s) => normalize_speaker_scope(Some(s)).unwrap_or_default(),
                            None => DEFAULT_SPEAKER_SCOPE.to_string(),
                        };
                        let record = WordRecord {
                            replacement: v.get("replacement").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                            category: v.get("category").and_then(|x| x.as_str()).unwrap_or("tech").to_string(),
                            added_via: v.get("added_via").and_then(|x| x.as_str()).unwrap_or("manual").to_string(),
                            first_seen: v.get("first_seen").and_then(|x| x.as_f64()),
                            language: scope.clone(),
                            speaker_id: speaker.clone(),
                        };
                        if !speaker.is_empty() {
                            self.speaker_words.entry(speaker).or_default().entry(scope).or_default().insert(k.clone(), record);
                        } else if scope == DEFAULT_LANGUAGE_SCOPE {
                            self.words.insert(k.clone(), record);
                        } else {
                            self.lang_words.entry(scope).or_default().insert(k.clone(), record);
                        }
                    }
                    _ => {
                        self.words.insert(
                            k.clone(),
                            WordRecord {
                                replacement: v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string()),
                                category: "code".to_string(),
                                added_via: "manual".to_string(),
                                first_seen: None,
                                language: DEFAULT_LANGUAGE_SCOPE.to_string(),
                                speaker_id: DEFAULT_SPEAKER_SCOPE.to_string(),
                            },
                        );
                    }
                }
            }
        }
        if let Some(Value::Object(raw_lang)) = data.get("lang_words") {
            for (scope, bucket) in raw_lang {
                if let Value::Object(entries) = bucket {
                    let norm = normalize_language_scope(Some(scope));
                    for (k, v) in entries {
                        let record = value_to_record(v, &norm, DEFAULT_SPEAKER_SCOPE);
                        self.lang_words.entry(norm.clone()).or_default().insert(k.clone(), record);
                    }
                }
            }
        }
        if let Some(Value::Object(raw_spk)) = data.get("speaker_words") {
            for (speaker, lang_map) in raw_spk {
                let norm_spk = match normalize_speaker_scope(Some(speaker)) {
                    Ok(s) if !s.is_empty() => s,
                    _ => continue,
                };
                if let Value::Object(scopes) = lang_map {
                    for (scope, bucket) in scopes {
                        if let Value::Object(entries) = bucket {
                            let norm = normalize_language_scope(Some(scope));
                            for (k, v) in entries {
                                let record = value_to_record(v, &norm, &norm_spk);
                                self.speaker_words.entry(norm_spk.clone()).or_default().entry(norm.clone()).or_default().insert(k.clone(), record);
                            }
                        }
                    }
                }
            }
        }
        if let Some(Value::Array(pats)) = data.get("patterns") {
            self.patterns = pats.clone();
        }
    }

    fn load_snippets(&mut self) {
        if !self.snippets_path.exists() {
            self.save_default_snippets();
        }
        if let Some(Value::Object(m)) = std::fs::read_to_string(&self.snippets_path)
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        {
            self.snippets = m
                .into_iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k, s.to_string())))
                .collect();
        }
    }

    fn load_suggestions(&mut self) {
        if self.suggestions_path.exists() {
            if let Some(Value::Object(m)) = std::fs::read_to_string(&self.suggestions_path)
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            {
                self.suggestions = m.into_iter().collect();
                return;
            }
        }
        self.suggestions = HashMap::new();
        self.suggestions.insert(
            "supabase".into(),
            json!({"proposed_replacement": "Supabase", "occurrences": 3, "category": "tech", "status": "pending"}),
        );
        self.suggestions.insert(
            "postgresql".into(),
            json!({"proposed_replacement": "PostgreSQL", "occurrences": 2, "category": "code", "status": "pending"}),
        );
        self.suggestions.insert(
            "tailwind".into(),
            json!({"proposed_replacement": "TailwindCSS", "occurrences": 2, "category": "code", "status": "pending"}),
        );
    }

    /// Persist auto-learned suggestions to disk.
    pub fn save_suggestions(&self) -> bool {
        if let Some(parent) = self.suggestions_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let obj: Map<String, Value> = self.suggestions.clone().into_iter().collect();
        serde_json::to_string_pretty(&Value::Object(obj))
            .ok()
            .and_then(|s| std::fs::write(&self.suggestions_path, s).ok())
            .is_some()
    }

    fn save_default_snippets(&mut self) {
        let defaults: HashMap<String, String> = [
            ("!sign", "Best regards,\nAthul\nLead Engineer"),
            ("!pr", "### Description\n- Implements speech-to-text integration with dictionary correction.\n\n### Testing\n- Tested with unittest suite.\n- Verified in browser."),
            ("!todo", "- [ ] **Action Item**: Implement task and verify against spec."),
            ("!bug", "### Bug Report\n**Expected:** Proper audio capture\n**Actual:** Truncated buffer\n**Fix:** Resample to 16kHz mono"),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        if let Some(parent) = self.snippets_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let obj: Map<String, Value> = defaults.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        if serde_json::to_string_pretty(&Value::Object(obj))
            .ok()
            .and_then(|s| std::fs::write(&self.snippets_path, s).ok())
            .is_some()
        {
            self.snippets = defaults;
        }
    }

    fn save_defaults(&mut self) {
        let default_data = json!({
            "version": "2.0",
            "words": {
                "fast api": {"replacement": "FastAPI", "category": "code"},
                "fastapi": {"replacement": "FastAPI", "category": "code"},
                "git hub": {"replacement": "GitHub", "category": "tech"},
                "github": {"replacement": "GitHub", "category": "tech"},
                "open ai": {"replacement": "OpenAI", "category": "tech"},
                "openai": {"replacement": "OpenAI", "category": "tech"},
                "whisper": {"replacement": "Whisper", "category": "tech"},
                "wispr flow": {"replacement": "Wispr Flow", "category": "tech"},
                "docker compose": {"replacement": "docker-compose", "category": "code"},
                "k eight s": {"replacement": "k8s", "category": "tech"},
                "kubernetes": {"replacement": "Kubernetes", "category": "tech"},
                "typescript": {"replacement": "TypeScript", "category": "code"},
                "javascript": {"replacement": "JavaScript", "category": "code"},
                "async await": {"replacement": "async/await", "category": "code"},
                "next js": {"replacement": "Next.js", "category": "code"},
                "vue js": {"replacement": "Vue.js", "category": "code"},
                "echoscribe": {"replacement": "EchoScribe", "category": "names"},
                "echo scribe": {"replacement": "EchoScribe", "category": "names"},
                "bridgemind": {"replacement": "BridgeMind", "category": "names"},
                "bridge mind": {"replacement": "BridgeMind", "category": "names"},
                "tauri": {"replacement": "Tauri", "category": "tech"},
                "pydantic": {"replacement": "Pydantic", "category": "code"},
                "uvicorn": {"replacement": "Uvicorn", "category": "code"},
                "pytest": {"replacement": "pytest", "category": "code"},
            },
            "patterns": [
                {"pattern": r"\bcamel\s+case\s+([a-zA-Z0-9_ ]+)\b", "action": "camelCase"},
                {"pattern": r"\bsnake\s+case\s+([a-zA-Z0-9_ ]+)\b", "action": "snake_case"},
                {"pattern": r"\bkebab\s+case\s+([a-zA-Z0-9_ ]+)\b", "action": "kebab-case"},
            ],
        });
        if let Ok(s) = serde_json::to_string_pretty(&default_data) {
            std::fs::write(&self.filepath, s).ok();
        }
    }

    /// Persist the dictionary JSON file.
    pub fn save(&self) -> bool {
        if let Some(parent) = self.filepath.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let payload = json!({
            "version": "2.2",
            "words": records_to_value(&self.words),
            "lang_words": nested_to_value(&self.lang_words),
            "speaker_words": double_nested_to_value(&self.speaker_words),
            "patterns": self.patterns,
        });
        serde_json::to_string_pretty(&payload)
            .ok()
            .and_then(|s| std::fs::write(&self.filepath, s).ok())
            .is_some()
    }

    // ---- auto-learning -----------------------------------------------------

    /// Detect candidate tech terms and stage them as suggestions.
    pub fn detect_potential_learnings(&mut self, text: &str) -> Vec<Value> {
        let mut discoveries = Vec::new();
        let lower = text.to_lowercase();
        for m in WORD_TOKEN_RX.find_iter(&lower) {
            let w = m.as_str();
            if let Some(replacement) = tech_candidate(w) {
                if self.words.contains_key(w) {
                    continue;
                }
                match self.suggestions.get_mut(w) {
                    Some(Value::Object(obj)) => {
                        let occ = obj.get("occurrences").and_then(|v| v.as_i64()).unwrap_or(0) + 1;
                        obj.insert("occurrences".into(), json!(occ));
                    }
                    _ => {
                        self.suggestions.insert(
                            w.to_string(),
                            json!({
                                "proposed_replacement": replacement,
                                "occurrences": 1,
                                "category": "auto-learned",
                                "status": "pending",
                            }),
                        );
                    }
                }
                discoveries.push(json!({"phrase": w, "replacement": replacement}));
            }
        }
        if !discoveries.is_empty() {
            self.save_suggestions();
        }
        discoveries
    }

    /// Pending suggestions for UI chips (each merged with its phrase).
    pub fn get_suggestions(&self) -> Vec<Value> {
        self.suggestions
            .iter()
            .filter(|(_, v)| v.get("status").and_then(|s| s.as_str()) == Some("pending"))
            .map(|(k, v)| {
                let mut m = Map::new();
                m.insert("phrase".into(), json!(k));
                if let Value::Object(obj) = v {
                    for (ik, iv) in obj {
                        m.insert(ik.clone(), iv.clone());
                    }
                }
                Value::Object(m)
            })
            .collect()
    }

    /// True when the shared global entry for `phrase` came from a pack
    /// (`CorrectionDictionary._is_pack_owned`).
    pub fn is_pack_owned(&self, phrase: &str) -> bool {
        self.words
            .get(phrase.trim().to_lowercase().as_str())
            .map(|r| r.is_pack_owned())
            .unwrap_or(false)
    }

    /// Accept a staged suggestion into the active dictionary.
    pub fn accept_suggestion(&mut self, phrase: &str, replacement: Option<&str>) -> bool {
        let key = phrase.trim().to_lowercase();
        let item = match self.suggestions.get(&key) {
            Some(v) => v.clone(),
            None => return false,
        };
        let target = replacement
            .map(|s| s.to_string())
            .or_else(|| item.get("proposed_replacement").and_then(|v| v.as_str()).map(|s| s.to_string()))
            .unwrap_or_else(|| capitalize(phrase));
        let category = item.get("category").and_then(|v| v.as_str()).unwrap_or("tech").to_string();
        let pack = item.get("pack").and_then(|v| v.as_str()).unwrap_or("");
        let added_via = if PACK_NAME_RX.is_match(pack) {
            format!("pack:{pack}")
        } else {
            "manual".to_string()
        };
        let language = item.get("language").and_then(|v| v.as_str()).unwrap_or(DEFAULT_LANGUAGE_SCOPE).to_string();
        let speaker_id = item.get("speaker_id").and_then(|v| v.as_str()).unwrap_or(DEFAULT_SPEAKER_SCOPE).to_string();
        self.add_word(&key, &target, &category, &added_via, &language, &speaker_id);
        if let Some(Value::Object(obj)) = self.suggestions.get_mut(&key) {
            obj.insert("status".into(), json!("accepted"));
        }
        self.save_suggestions();
        true
    }

    /// Dismiss a staged suggestion.
    pub fn dismiss_suggestion(&mut self, phrase: &str) -> bool {
        let key = phrase.trim().to_lowercase();
        if let Some(Value::Object(obj)) = self.suggestions.get_mut(&key) {
            obj.insert("status".into(), json!("dismissed"));
            self.save_suggestions();
            true
        } else {
            false
        }
    }

    // ---- CRUD --------------------------------------------------------------

    /// Add or update a word mapping; persists to JSON and SQLite.
    pub fn add_word(
        &mut self,
        spoken_phrase: &str,
        replacement: &str,
        category: &str,
        added_via: &str,
        language: &str,
        speaker_id: &str,
    ) -> bool {
        let scope = normalize_language_scope(Some(language));
        let speaker = if speaker_id.is_empty() {
            DEFAULT_SPEAKER_SCOPE.to_string()
        } else {
            match normalize_speaker_scope(Some(speaker_id)) {
                Ok(s) => s,
                Err(_) => return false,
            }
        };
        let clean_key = spoken_phrase.trim().to_lowercase();
        let clean_val = replacement.trim().to_string();
        if clean_key.is_empty() || clean_val.is_empty() {
            return false;
        }
        let record = WordRecord {
            replacement: clean_val.clone(),
            category: category.to_string(),
            added_via: added_via.to_string(),
            first_seen: Some(crate::transcript_memory::now_epoch()),
            language: scope.clone(),
            speaker_id: speaker.clone(),
        };
        if !speaker.is_empty() {
            self.speaker_words.entry(speaker.clone()).or_default().entry(scope.clone()).or_default().insert(clean_key.clone(), record);
        } else if scope == DEFAULT_LANGUAGE_SCOPE {
            self.words.insert(clean_key.clone(), record);
        } else {
            self.lang_words.entry(scope.clone()).or_default().insert(clean_key.clone(), record);
        }
        self.db.add_dictionary_word(&clean_key, &clean_val, category, added_via, &scope, &speaker);
        self.save()
    }

    /// Convenience auto-learn add (`add_word(..., "auto-learned", "auto")`),
    /// exposed for the server's `voice_text::AutoAddSink` implementation.
    pub fn add_auto_learned(&mut self, spoken: &str, replacement: &str) {
        self.add_word(spoken, replacement, "auto-learned", "auto", DEFAULT_LANGUAGE_SCOPE, DEFAULT_SPEAKER_SCOPE);
    }

    // ---- evidence-gated learning (Phase B) --------------------------------

    /// Observe one `wrong -> right` correction and decide what to do with it.
    ///
    /// Classifies the edit, records a correction event, and promotes it to an
    /// active learned rule only after enough independent observations (distinct
    /// surrounding contexts) with no conflicting correction. Rewrites and
    /// formatting/case edits never become vocabulary. Pack-owned terms are
    /// never overridden.
    ///
    /// Returns a JSON object with `status`, `kind`, `observations` and the
    /// detected `wrong`/`right`.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_correction(
        &mut self,
        wrong: &str,
        right: &str,
        source: &str,
        context: &str,
        language: Option<&str>,
        speaker_id: Option<&str>,
        session_id: Option<&str>,
        min_observations: i64,
    ) -> Value {
        let lang = normalize_language_scope(language);
        let spk = match speaker_id {
            Some(s) => normalize_speaker_scope(Some(s)).unwrap_or_default(),
            None => DEFAULT_SPEAKER_SCOPE.to_string(),
        };
        let wrong_key = wrong.trim().to_lowercase();
        let right_val = right.trim().to_string();
        let kind = crate::learning::classify(wrong, right);
        let ctx_hash = crate::learning::context_hash(context);

        let detected = json!({"wrong": wrong_key, "right": right_val});

        // Non-vocabulary edits are logged for metrics but never learned.
        if !kind.is_vocabulary() {
            self.db.record_correction_event(source, &wrong_key, &right_val, &ctx_hash, &lang, &spk, session_id, kind.as_str(), false);
            let status = if matches!(kind, crate::learning::CorrectionKind::Rewrite) {
                "ignored_rewrite"
            } else {
                "ignored_formatting"
            };
            return json!({"status": status, "kind": kind.as_str(), "observations": 0, "detected_correction": detected});
        }

        // Pack-owned terms are authoritative and never overridden by learning.
        if self.is_pack_owned(&wrong_key) {
            self.db.record_correction_event(source, &wrong_key, &right_val, &ctx_hash, &lang, &spk, session_id, kind.as_str(), false);
            return json!({"status": "conflict", "kind": kind.as_str(), "observations": 0, "pack_owned": true, "detected_correction": detected});
        }

        // Record the observation first so the evidence count includes it.
        self.db.record_correction_event(source, &wrong_key, &right_val, &ctx_hash, &lang, &spk, session_id, kind.as_str(), false);

        // Suppressed pairs (recently removed) are not re-learned.
        if self.db.is_suppressed(&wrong_key, &right_val, &lang, &spk) {
            let obs = self.db.distinct_context_count(&wrong_key, &right_val, &lang, &spk);
            return json!({"status": "observed", "kind": kind.as_str(), "observations": obs, "suppressed": true, "detected_correction": detected});
        }

        // A conflicting correction (same wrong, different right) blocks promotion.
        if self.db.has_conflicting_correction(&wrong_key, &right_val, &lang, &spk) {
            let obs = self.db.distinct_context_count(&wrong_key, &right_val, &lang, &spk);
            return json!({"status": "conflict", "kind": kind.as_str(), "observations": obs, "detected_correction": detected});
        }

        let obs = self.db.distinct_context_count(&wrong_key, &right_val, &lang, &spk);
        if obs >= min_observations.max(1) {
            self.add_word(&wrong_key, &right_val, "auto-learned", "learned", &lang, &spk);
            self.db.mark_pair_applied(&wrong_key, &right_val, &lang, &spk);
            return json!({"status": "promoted", "kind": kind.as_str(), "observations": obs, "detected_correction": detected});
        }
        json!({"status": "observed", "kind": kind.as_str(), "observations": obs, "detected_correction": detected})
    }

    /// List active learned/auto rules with their evidence from the events log.
    pub fn learned_rules(&self) -> Vec<Value> {
        let mut out = Vec::new();
        let mut push = |phrase: &str, rec: &WordRecord, lang: &str, spk: &str| {
            if rec.added_via == "learned" || rec.added_via == "auto" {
                let obs = self.db.distinct_context_count(phrase, &rec.replacement, lang, spk);
                out.push(json!({
                    "wrong": phrase,
                    "right": rec.replacement,
                    "added_via": rec.added_via,
                    "category": rec.category,
                    "language": lang,
                    "speaker_id": if spk.is_empty() { Value::Null } else { json!(spk) },
                    "evidence": obs,
                }));
            }
        };
        for (p, r) in &self.words {
            push(p, r, DEFAULT_LANGUAGE_SCOPE, DEFAULT_SPEAKER_SCOPE);
        }
        for (lang, bucket) in &self.lang_words {
            for (p, r) in bucket {
                push(p, r, lang, DEFAULT_SPEAKER_SCOPE);
            }
        }
        for (spk, langs) in &self.speaker_words {
            for (lang, bucket) in langs {
                for (p, r) in bucket {
                    push(p, r, lang, spk);
                }
            }
        }
        out.sort_by(|a, b| a["wrong"].as_str().unwrap_or("").cmp(b["wrong"].as_str().unwrap_or("")));
        out
    }

    /// Candidate queue from the events log (pending, with observations/conflicts).
    pub fn learning_candidates(&self) -> Vec<Value> {
        self.db.learning_candidates()
    }

    /// Accept a pending candidate into the active dictionary as a learned rule.
    /// `right` resolves the pair when several share one `wrong`.
    pub fn accept_candidate(&mut self, wrong: &str, right: Option<&str>) -> Option<Value> {
        let w = wrong.trim().to_lowercase();
        let cands = self.db.learning_candidates();
        let chosen = cands.iter().find(|c| {
            c["wrong"].as_str() == Some(w.as_str())
                && right.map(|r| c["right"].as_str() == Some(r)).unwrap_or(true)
        })?;
        let r = chosen["right"].as_str().unwrap_or("").to_string();
        let lang = chosen["language"].as_str().unwrap_or(DEFAULT_LANGUAGE_SCOPE).to_string();
        let spk = chosen["speaker_id"].as_str().unwrap_or("").to_string();
        if self.is_pack_owned(&w) {
            return None;
        }
        self.add_word(&w, &r, "auto-learned", "learned", &lang, &spk);
        self.db.mark_pair_applied(&w, &r, &lang, &spk);
        self.db.record_correction_event("suggestion_accept", &w, &r, "", &lang, &spk, None, "substitution", true);
        Some(json!({"wrong": w, "right": r, "language": lang, "status": "promoted"}))
    }

    /// Dismiss a pending candidate: records the choice and suppresses re-learning.
    pub fn dismiss_candidate(&mut self, wrong: &str, right: Option<&str>) -> Option<Value> {
        let w = wrong.trim().to_lowercase();
        let cands = self.db.learning_candidates();
        let chosen = cands.iter().find(|c| {
            c["wrong"].as_str() == Some(w.as_str())
                && right.map(|r| c["right"].as_str() == Some(r)).unwrap_or(true)
        })?;
        let r = chosen["right"].as_str().unwrap_or("").to_string();
        let lang = chosen["language"].as_str().unwrap_or(DEFAULT_LANGUAGE_SCOPE).to_string();
        let spk = chosen["speaker_id"].as_str().unwrap_or("").to_string();
        self.db.record_correction_event("suggestion_dismiss", &w, &r, "", &lang, &spk, None, "substitution", false);
        self.db.add_suppression(&w, &r, &lang, &spk, crate::learning::SUPPRESSION_DAYS);
        Some(json!({"wrong": w, "right": r, "status": "dismissed"}))
    }

    /// Remove a learned rule and suppress re-learning the exact pair for 30
    /// days (records a `rule_removed` event). Returns the removed replacement.
    pub fn remove_learned_rule(&mut self, phrase: &str, language: Option<&str>, speaker_id: Option<&str>) -> Option<String> {
        let key = phrase.trim().to_lowercase();
        let lang = normalize_language_scope(language);
        let spk = match speaker_id {
            Some(s) => normalize_speaker_scope(Some(s)).unwrap_or_default(),
            None => DEFAULT_SPEAKER_SCOPE.to_string(),
        };
        // Find the current replacement before removing it.
        let replacement = self.lookup_replacement(&key, &lang, &spk)?;
        if !self.remove_word(&key, language, speaker_id) {
            return None;
        }
        self.db.record_correction_event("rule_removed", &key, &replacement, "", &lang, &spk, None, "substitution", false);
        self.db.add_suppression(&key, &replacement, &lang, &spk, crate::learning::SUPPRESSION_DAYS);
        Some(replacement)
    }

    fn lookup_replacement(&self, key: &str, lang: &str, spk: &str) -> Option<String> {
        if !spk.is_empty() {
            if let Some(r) = self.speaker_words.get(spk).and_then(|m| m.get(lang)).and_then(|b| b.get(key)) {
                return Some(r.replacement.clone());
            }
        }
        if lang != DEFAULT_LANGUAGE_SCOPE {
            if let Some(r) = self.lang_words.get(lang).and_then(|b| b.get(key)) {
                return Some(r.replacement.clone());
            }
        }
        self.words.get(key).map(|r| r.replacement.clone())
    }

    /// Reset all learning state: learned/auto rules, correction events,
    /// suppressions. Pack and manual rules are left intact.
    pub fn reset_learning(&mut self) -> Value {
        let learned: Vec<(String, Option<String>, Option<String>)> = self
            .learned_rules()
            .iter()
            .map(|r| {
                let w = r["wrong"].as_str().unwrap_or("").to_string();
                let lang = r["language"].as_str().map(str::to_string);
                let spk = r["speaker_id"].as_str().map(str::to_string);
                (w, lang, spk)
            })
            .collect();
        let mut removed = 0i64;
        for (w, lang, spk) in &learned {
            if self.remove_word(w, lang.as_deref(), spk.as_deref()) {
                removed += 1;
            }
        }
        let (events, supp) = self.db.reset_learning_events();
        json!({"removed_rules": removed, "cleared_events": events, "cleared_suppressions": supp})
    }

    /// Post-paste auto-learn watcher (`detect_post_paste_correction`).
    pub fn detect_post_paste_correction(
        &mut self,
        original_inserted: &str,
        current_field_text: &str,
    ) -> Option<Value> {
        if original_inserted.is_empty()
            || current_field_text.is_empty()
            || original_inserted == current_field_text
        {
            return None;
        }
        let orig_words: Vec<&str> = original_inserted.trim().split_whitespace().collect();
        let curr_words: Vec<&str> = current_field_text.trim().split_whitespace().collect();
        let trim_punct = |s: &str| s.trim_matches(|c| ".,;:!?".contains(c)).to_string();

        if orig_words.len() == curr_words.len() {
            let mut diffs = Vec::new();
            for (o, c) in orig_words.iter().zip(curr_words.iter()) {
                let co = trim_punct(o);
                let cc = trim_punct(c);
                if co != cc {
                    diffs.push((co, cc));
                }
            }
            if diffs.len() == 1 {
                let (orig_term, new_term) = &diffs[0];
                if !orig_term.is_empty() && !new_term.is_empty() && orig_term != new_term {
                    if self.is_pack_owned(&orig_term.to_lowercase()) {
                        return None;
                    }
                    let spoken = orig_term.to_lowercase();
                    self.add_word(&spoken, new_term, "auto-learned", "auto", DEFAULT_LANGUAGE_SCOPE, DEFAULT_SPEAKER_SCOPE);
                    return Some(json!({"spoken": spoken, "replacement": new_term, "added_via": "auto"}));
                }
            }
        }

        if orig_words.len() == curr_words.len() + 1 {
            for i in 0..curr_words.len() {
                if i + 1 < orig_words.len() {
                    let candidate_spoken =
                        trim_punct(&format!("{} {}", orig_words[i], orig_words[i + 1])).to_lowercase();
                    let candidate_replace = trim_punct(curr_words[i]);
                    let prefix_match = orig_words[..i] == curr_words[..i];
                    let suffix_match = orig_words[i + 2..] == curr_words[i + 1..];
                    if prefix_match && suffix_match {
                        if self.is_pack_owned(&candidate_spoken) {
                            return None;
                        }
                        self.add_word(&candidate_spoken, &candidate_replace, "auto-learned", "auto", DEFAULT_LANGUAGE_SCOPE, DEFAULT_SPEAKER_SCOPE);
                        return Some(json!({"spoken": candidate_spoken, "replacement": candidate_replace, "added_via": "auto"}));
                    }
                }
            }
        }
        None
    }

    /// Remove mapping(s); mirrors `remove_word` scoping rules.
    pub fn remove_word(
        &mut self,
        spoken_phrase: &str,
        language: Option<&str>,
        speaker_id: Option<&str>,
    ) -> bool {
        let clean_key = spoken_phrase.trim().to_lowercase();
        let mut removed = false;

        if language.is_none() && speaker_id.is_none() {
            if self.words.remove(&clean_key).is_some() {
                removed = true;
            }
            let scopes: Vec<String> = self.lang_words.keys().cloned().collect();
            for scope in scopes {
                if let Some(bucket) = self.lang_words.get_mut(&scope) {
                    if bucket.remove(&clean_key).is_some() {
                        removed = true;
                    }
                    if bucket.is_empty() {
                        self.lang_words.remove(&scope);
                    }
                }
            }
            let speakers: Vec<String> = self.speaker_words.keys().cloned().collect();
            for speaker in speakers {
                let scopes: Vec<String> =
                    self.speaker_words.get(&speaker).map(|m| m.keys().cloned().collect()).unwrap_or_default();
                for scope in scopes {
                    if let Some(bucket) = self.speaker_words.get_mut(&speaker).and_then(|m| m.get_mut(&scope)) {
                        if bucket.remove(&clean_key).is_some() {
                            removed = true;
                        }
                        let empty = bucket.is_empty();
                        if empty {
                            self.speaker_words.get_mut(&speaker).map(|m| m.remove(&scope));
                        }
                    }
                }
                if self.speaker_words.get(&speaker).map(|m| m.is_empty()).unwrap_or(false) {
                    self.speaker_words.remove(&speaker);
                }
            }
            self.db.remove_dictionary_word(&clean_key, None, None);
            return if removed { self.save() } else { false };
        }

        if let Some(spk) = speaker_id {
            let speaker = match normalize_speaker_scope(Some(spk)) {
                Ok(s) if !s.is_empty() => s,
                _ => return false,
            };
            if self.speaker_words.contains_key(&speaker) {
                let scopes: Vec<String> = match language {
                    Some(l) => vec![normalize_language_scope(Some(l))],
                    None => self.speaker_words.get(&speaker).map(|m| m.keys().cloned().collect()).unwrap_or_default(),
                };
                for scope in scopes {
                    if let Some(bucket) = self.speaker_words.get_mut(&speaker).and_then(|m| m.get_mut(&scope)) {
                        if bucket.remove(&clean_key).is_some() {
                            removed = true;
                        }
                        if bucket.is_empty() {
                            self.speaker_words.get_mut(&speaker).map(|m| m.remove(&scope));
                        }
                    }
                }
                if self.speaker_words.get(&speaker).map(|m| m.is_empty()).unwrap_or(false) {
                    self.speaker_words.remove(&speaker);
                }
            }
            if removed {
                self.db.remove_dictionary_word(&clean_key, language, Some(&speaker));
                return self.save();
            }
            return false;
        }

        let scope = normalize_language_scope(language);
        if scope == DEFAULT_LANGUAGE_SCOPE {
            if self.words.remove(&clean_key).is_some() {
                removed = true;
            }
        } else if let Some(bucket) = self.lang_words.get_mut(&scope) {
            if bucket.remove(&clean_key).is_some() {
                removed = true;
            }
            if bucket.is_empty() {
                self.lang_words.remove(&scope);
            }
        }
        if removed {
            self.db.remove_dictionary_word(&clean_key, Some(&scope), None);
            return self.save();
        }
        false
    }

    /// Add or overwrite a snippet (`!`-prefixed trigger).
    pub fn add_snippet(&mut self, trigger: &str, expansion: &str) -> bool {
        let mut clean = trigger.trim().to_lowercase();
        if !clean.starts_with('!') {
            clean = format!("!{clean}");
        }
        self.snippets.insert(clean, expansion.trim().to_string());
        self.write_snippets()
    }

    /// Remove a snippet by trigger.
    pub fn remove_snippet(&mut self, trigger: &str) -> bool {
        let clean = trigger.trim().to_lowercase();
        if self.snippets.remove(&clean).is_some() {
            self.write_snippets()
        } else {
            false
        }
    }

    fn write_snippets(&self) -> bool {
        if let Some(parent) = self.snippets_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let obj: Map<String, Value> = self.snippets.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        serde_json::to_string_pretty(&Value::Object(obj))
            .ok()
            .and_then(|s| std::fs::write(&self.snippets_path, s).ok())
            .is_some()
    }

    /// Full dictionary snapshot for the `/api/dictionary` endpoint.
    pub fn get_all(&self) -> Value {
        let mut flat: Vec<(String, String)> =
            self.words.iter().map(|(k, v)| (k.clone(), v.replacement.clone())).collect();
        flat.sort();
        let scoped_count: usize = self.lang_words.values().map(|b| b.len()).sum();
        let speaker_count: usize = self
            .speaker_words
            .values()
            .flat_map(|m| m.values())
            .map(|b| b.len())
            .sum();

        let mut snip: Vec<(String, String)> =
            self.snippets.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        snip.sort();

        let rev_src = format!(
            "{}:{}:{}",
            self.words.len(),
            py_repr_pairs(&flat),
            py_repr_pairs(&snip)
        );
        let revision = sha256_hex16(&rev_src);

        let flat_words: Map<String, Value> = flat.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        let mut languages: Vec<String> = self.lang_words.keys().cloned().collect();
        languages.sort();
        let mut speakers: Vec<String> = self.speaker_words.keys().cloned().collect();
        speakers.sort();

        json!({
            "count": self.words.len() + scoped_count + speaker_count,
            "revision": revision,
            "words": flat_words,
            "words_detailed": records_to_value(&self.words),
            "lang_words": nested_to_value(&self.lang_words),
            "languages": languages,
            "speaker_words": double_nested_to_value(&self.speaker_words),
            "speakers": speakers,
            "patterns": self.patterns,
            "snippets": snippets_to_value(&self.snippets),
            "suggestions_count": self.get_suggestions().len(),
        })
    }

    // ---- apply -------------------------------------------------------------

    /// Apply dictionary rules, casing macros, snippets, and tone styling.
    pub fn apply(
        &mut self,
        text: &str,
        tone: &str,
        apply_snippets: bool,
        language: Option<&str>,
        speaker_id: Option<&str>,
    ) -> Value {
        if text.is_empty() {
            return json!({
                "original": "", "corrected": "", "replacements": [],
                "tone": tone, "language": "default", "speaker_id": Value::Null,
                "speaker_scope_applied": false,
            });
        }

        let scope = normalize_language_scope(language);
        let speaker = match speaker_id {
            Some(s) => normalize_speaker_scope(Some(s)).unwrap_or_default(),
            None => DEFAULT_SPEAKER_SCOPE.to_string(),
        };
        let mut corrected = text.to_string();
        let mut replacements: Vec<Value> = Vec::new();

        self.detect_potential_learnings(text);

        if tone == "raw" {
            return json!({
                "original": text, "corrected": text, "replacements": [],
                "tone": "raw", "language": scope,
                "speaker_id": speaker_or_null(&speaker), "speaker_scope_applied": false,
            });
        }

        // 1. Snippets.
        if apply_snippets {
            let lower_snips: Vec<(String, String)> =
                self.snippets.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            for (trigger, expansion) in lower_snips {
                if corrected.to_lowercase().contains(&trigger) {
                    let rx = Regex::new(&format!("(?i){}", regex::escape(&trigger))).unwrap();
                    corrected = rx.replace_all(&corrected, NoExpand(&expansion)).into_owned();
                    replacements.push(json!({"from": trigger, "to": "[Snippet Expansion]", "type": "snippet"}));
                }
            }
        }

        // 2. Dictionary substitution via the speaker -> language -> global overlay.
        let mut effective: Vec<(String, String, String, Option<String>)> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        let overlay = |key: &str, replacement: &str, lang: &str, spk: Option<&str>,
                           eff: &mut Vec<(String, String, String, Option<String>)>,
                           idx: &mut HashMap<String, usize>| {
            let entry = (key.to_string(), replacement.to_string(), lang.to_string(), spk.map(|s| s.to_string()));
            if let Some(&pos) = idx.get(key) {
                eff[pos] = entry;
            } else {
                idx.insert(key.to_string(), eff.len());
                eff.push(entry);
            }
        };

        for (key, rec) in sorted_by_len_desc(&self.words) {
            overlay(&key, &rec.replacement, DEFAULT_LANGUAGE_SCOPE, None, &mut effective, &mut index);
        }
        if scope != DEFAULT_LANGUAGE_SCOPE {
            if let Some(bucket) = self.lang_words.get(&scope) {
                for (key, rec) in sorted_by_len_desc(bucket) {
                    overlay(&key, &rec.replacement, &scope, None, &mut effective, &mut index);
                }
            }
        }
        let mut speaker_applied = false;
        if !speaker.is_empty() {
            if let Some(lang_map) = self.speaker_words.get(&speaker) {
                if let Some(bucket) = lang_map.get(DEFAULT_LANGUAGE_SCOPE) {
                    for (key, rec) in sorted_by_len_desc(bucket) {
                        overlay(&key, &rec.replacement, DEFAULT_LANGUAGE_SCOPE, Some(&speaker), &mut effective, &mut index);
                        speaker_applied = true;
                    }
                }
                if scope != DEFAULT_LANGUAGE_SCOPE {
                    if let Some(bucket) = lang_map.get(&scope) {
                        for (key, rec) in sorted_by_len_desc(bucket) {
                            overlay(&key, &rec.replacement, &scope, Some(&speaker), &mut effective, &mut index);
                            speaker_applied = true;
                        }
                    }
                }
            }
        }

        // Iterate longest phrase first (stable: overlay preserved insertion order).
        let mut ordered: Vec<(String, String, String, Option<String>)> = effective;
        ordered.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()));
        for (key, replacement, usage_lang, usage_spk) in ordered {
            let rx = word_regex(&key);
            if rx.is_match(&corrected) {
                let mut seen = HashSet::new();
                for m in rx.find_iter(&corrected) {
                    seen.insert(m.as_str().to_string());
                }
                for surface in &seen {
                    replacements.push(json!({"from": surface, "to": replacement, "type": "dictionary"}));
                    self.db.record_word_usage(surface, Some(&usage_lang), usage_spk.as_deref());
                }
                corrected = rx.replace_all(&corrected, NoExpand(&replacement)).into_owned();
            }
        }

        // 3. Casing macros.
        corrected = apply_casing(&CAMEL_RX, &corrected, to_camel, &mut replacements);
        corrected = apply_casing(&SNAKE_RX, &corrected, to_snake, &mut replacements);
        corrected = apply_casing(&KEBAB_RX, &corrected, to_kebab, &mut replacements);

        // 4. Tone.
        corrected = match tone {
            "clean" => tone_clean(&corrected),
            "professional" => tone_professional(&corrected),
            "bullets" => tone_bullets(&corrected),
            "code" => tone_code(&corrected),
            _ => corrected,
        };

        json!({
            "original": text,
            "corrected": corrected.trim(),
            "replacements": replacements,
            "tone": tone,
            "language": scope,
            "speaker_id": speaker_or_null(&speaker),
            "speaker_scope_applied": speaker_applied,
        })
    }

    /// Detect and apply an in-place voice edit against the prior transcript.
    pub fn detect_and_apply_in_place_edit(
        &mut self,
        prompt_text: &str,
        last_transcript: &str,
    ) -> Option<Value> {
        if last_transcript.is_empty() {
            return None;
        }
        let p = prompt_text.trim().to_lowercase();
        let any = |opts: &[&str]| opts.iter().any(|o| p.contains(o));

        if any(&["make this shorter", "make it shorter", "shorten this", "be concise", "condense this"]) {
            let shortened = FILLER_WORDS.replace_all(last_transcript, "").into_owned();
            let sentences: Vec<String> = Regex::new(r"[.!?]+")
                .unwrap()
                .split(&shortened)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let result = if sentences.len() > 1 {
                format!("{}.", sentences[..2].join(". "))
            } else if let Some(first) = sentences.first() {
                format!("{first}.")
            } else {
                last_transcript.to_string()
            };
            return Some(json!({
                "in_place_edit": true,
                "command": "shorten",
                "original": last_transcript,
                "corrected": result,
                "tone": "clean",
                "replacements": [{"from": last_transcript, "to": result, "type": "in_place_edit"}],
            }));
        }
        if any(&["make this formal", "make it formal", "professional tone", "more professional"]) {
            return Some(self.in_place_with_tone(last_transcript, "professional", "professional"));
        }
        if any(&["format as bullets", "make it bullet points", "convert to bullets", "bullet points"]) {
            return Some(self.in_place_with_tone(last_transcript, "bullets", "bullets"));
        }
        if any(&["fix grammar", "clean grammar", "fix the grammar", "clean this up"]) {
            return Some(self.in_place_with_tone(last_transcript, "clean", "fix_grammar"));
        }
        None
    }

    fn in_place_with_tone(&mut self, text: &str, tone: &str, command: &str) -> Value {
        let mut v = self.apply(text, tone, false, None, None);
        if let Value::Object(obj) = &mut v {
            obj.insert("in_place_edit".into(), json!(true));
            obj.insert("command".into(), json!(command));
        }
        v
    }
}

// ---- free helpers ---------------------------------------------------------

fn value_to_record(v: &Value, scope: &str, speaker: &str) -> WordRecord {
    if let Value::Object(m) = v {
        WordRecord {
            replacement: m.get("replacement").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            category: m.get("category").and_then(|x| x.as_str()).unwrap_or("tech").to_string(),
            added_via: m.get("added_via").and_then(|x| x.as_str()).unwrap_or("manual").to_string(),
            first_seen: m.get("first_seen").and_then(|x| x.as_f64()),
            language: scope.to_string(),
            speaker_id: speaker.to_string(),
        }
    } else {
        WordRecord {
            replacement: v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string()),
            category: "tech".to_string(),
            added_via: "manual".to_string(),
            first_seen: None,
            language: scope.to_string(),
            speaker_id: speaker.to_string(),
        }
    }
}

fn record_to_value(r: &WordRecord) -> Value {
    let mut m = Map::new();
    m.insert("replacement".into(), json!(r.replacement));
    m.insert("category".into(), json!(r.category));
    m.insert("added_via".into(), json!(r.added_via));
    if let Some(fs) = r.first_seen {
        m.insert("first_seen".into(), json!(fs));
    }
    m.insert("language".into(), json!(r.language));
    m.insert("speaker_id".into(), json!(r.speaker_id));
    Value::Object(m)
}

fn records_to_value(map: &HashMap<String, WordRecord>) -> Value {
    Value::Object(map.iter().map(|(k, v)| (k.clone(), record_to_value(v))).collect())
}

fn nested_to_value(map: &HashMap<String, HashMap<String, WordRecord>>) -> Value {
    Value::Object(map.iter().map(|(k, v)| (k.clone(), records_to_value(v))).collect())
}

fn double_nested_to_value(
    map: &HashMap<String, HashMap<String, HashMap<String, WordRecord>>>,
) -> Value {
    Value::Object(map.iter().map(|(k, v)| (k.clone(), nested_to_value(v))).collect())
}

fn snippets_to_value(map: &HashMap<String, String>) -> Value {
    Value::Object(map.iter().map(|(k, v)| (k.clone(), json!(v))).collect())
}

fn sorted_by_len_desc(map: &HashMap<String, WordRecord>) -> Vec<(String, WordRecord)> {
    let mut v: Vec<(String, WordRecord)> = map.iter().map(|(k, r)| (k.clone(), r.clone())).collect();
    v.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()).then_with(|| a.0.cmp(&b.0)));
    v
}

fn word_regex(key: &str) -> Regex {
    Regex::new(&format!(r"(?i)\b{}\b", regex::escape(key))).unwrap_or_else(|_| Regex::new("$^").unwrap())
}

fn speaker_or_null(speaker: &str) -> Value {
    if speaker.is_empty() {
        Value::Null
    } else {
        json!(speaker)
    }
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase(),
        None => String::new(),
    }
}

fn py_capitalize(s: &str) -> String {
    capitalize(s)
}

fn to_camel(group: &str) -> String {
    let words: Vec<&str> = group.split_whitespace().collect();
    if words.is_empty() {
        return String::new();
    }
    let mut out = words[0].to_lowercase();
    for w in &words[1..] {
        out.push_str(&py_capitalize(w));
    }
    out
}

fn to_snake(group: &str) -> String {
    group.split_whitespace().map(|w| w.to_lowercase()).collect::<Vec<_>>().join("_")
}

fn to_kebab(group: &str) -> String {
    group.split_whitespace().map(|w| w.to_lowercase()).collect::<Vec<_>>().join("-")
}

fn apply_casing(
    rx: &fancy_regex::Regex,
    input: &str,
    transform: fn(&str) -> String,
    reps: &mut Vec<Value>,
) -> String {
    let mut out = String::new();
    let mut last = 0;
    for caps in rx.captures_iter(input).flatten() {
        let whole = match caps.get(0) {
            Some(w) => w,
            None => continue,
        };
        let group = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        out.push_str(&input[last..whole.start()]);
        let res = transform(group.trim());
        reps.push(json!({"from": whole.as_str(), "to": res, "type": "casing_macro"}));
        out.push_str(&res);
        last = whole.end();
    }
    out.push_str(&input[last..]);
    out
}

fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(f) if f.is_lowercase() => f.to_uppercase().collect::<String>() + chars.as_str(),
        _ => s.to_string(),
    }
}

fn tone_clean(text: &str) -> String {
    let mut c = FILLER_WORDS.replace_all(text, "").into_owned();
    c = HWS_RX.replace_all(&c, " ").into_owned();
    c = BLANK_LINES_RX.replace_all(&c, "\n\n").trim().to_string();
    c = capitalize_first(&c);
    if let Some(last) = c.chars().last() {
        if !".!?`)]}".contains(last) {
            c.push('.');
        }
    }
    c
}

fn tone_professional(text: &str) -> String {
    let mut c = FILLER_WORDS.replace_all(text, "").into_owned();
    c = HWS_RX.replace_all(&c, " ").into_owned();
    c = BLANK_LINES_RX.replace_all(&c, "\n\n").trim().to_string();
    for (rx, repl) in PROF_REPLACEMENTS.iter() {
        c = rx.replace_all(&c, NoExpand(repl)).into_owned();
    }
    c = capitalize_first(&c);
    if let Some(last) = c.chars().last() {
        if !".!?".contains(last) {
            c.push('.');
        }
    }
    c
}

fn tone_bullets(text: &str) -> String {
    let sentences: Vec<String> = BULLET_SPLIT_RX
        .split(text)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if sentences.len() > 1 {
        sentences
            .iter()
            .map(|s| format!("- {}", capitalize_first_force(s)))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        format!("- {text}")
    }
}

fn capitalize_first_force(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(f) => f.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

fn tone_code(text: &str) -> String {
    let mut c = FILLER_WORDS.replace_all(text, "").into_owned();
    c = CODE_STATUS_RX.replace_all(&c, "`${1}`").into_owned();
    c = CODE_VERB_RX.replace_all(&c, "`${1}`").into_owned();
    c
}

fn py_repr_pairs(pairs: &[(String, String)]) -> String {
    let inner: Vec<String> = pairs
        .iter()
        .map(|(k, v)| format!("('{}', '{}')", k, v))
        .collect();
    format!("[{}]", inner.join(", "))
}

fn sha256_hex16(s: &str) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(s.as_bytes());
    hex::encode(digest)[..16].to_string()
}
