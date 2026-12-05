//! Port of `src/db.py`.
//!
//! Embedded SQLite store for Kelvra Voice: dictionary entries with
//! self-learning usage counts, household speaker profiles, dictation sessions
//! with FTS5 search + conversation-scoped transcript memory, snippets,
//! cumulative stats, and idempotency records. Same schema, same table and
//! column names, same idempotent migrations, and the same JSON migration the
//! Python service runs on first boot.
//!
//! The connection lives behind a `parking_lot::Mutex`, matching the Python
//! `check_same_thread=False` + autocommit (`isolation_level=None`) model: each
//! statement is its own transaction, and the mutex serializes access.

use std::collections::HashMap;
use std::path::Path;

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use regex::Regex;
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Map, Value};
use uuid::Uuid;

use crate::transcript_memory::{now_epoch, redact_text};

/// Global entry scope: fires for every language (backward compatible).
pub const DEFAULT_LANGUAGE_SCOPE: &str = "default";
/// Shared speaker scope: fires for every speaker (backward compatible).
pub const DEFAULT_SPEAKER_SCOPE: &str = "";

static SPEAKER_ID_RX: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^[a-z0-9][a-z0-9_-]{0,63}$").unwrap());

/// Handles reserved for the never-misattribute fallback; never enrollable.
pub const RESERVED_SPEAKER_IDS: [&str; 5] = ["unidentified", "unknown", "global", "all", "*"];

/// Normalize a speaker handle to a dictionary/speaker scope key.
///
/// `None`/empty -> `""` (shared). Otherwise lowercase + trim; `Err` when the
/// handle is reserved or not a valid profile id.
pub fn normalize_speaker_scope(value: Option<&str>) -> Result<String, String> {
    let s = match value {
        None => return Ok(DEFAULT_SPEAKER_SCOPE.to_string()),
        Some(v) => v.trim().to_lowercase(),
    };
    if s.is_empty() {
        return Ok(DEFAULT_SPEAKER_SCOPE.to_string());
    }
    if RESERVED_SPEAKER_IDS.contains(&s.as_str()) {
        return Err(format!("Reserved speaker id '{s}': cannot be enrolled or scoped."));
    }
    if !SPEAKER_ID_RX.is_match(&s) {
        return Err(format!(
            "Invalid speaker id '{s}': use 1-64 chars of [a-z0-9_-], starting alphanumeric."
        ));
    }
    Ok(s)
}

/// Normalize a language tag to a dictionary scope key.
///
/// `None`/empty/"default"/"global"/"all"/"*" -> `"default"`. Otherwise
/// lowercase, `_` -> `-`, primary subtag (`hi-IN` -> `hi`).
pub fn normalize_language_scope(value: Option<&str>) -> String {
    let s = match value {
        None => return DEFAULT_LANGUAGE_SCOPE.to_string(),
        Some(v) => v.trim().to_lowercase().replace('_', "-"),
    };
    if s.is_empty() || matches!(s.as_str(), "default" | "global" | "all" | "*") {
        return DEFAULT_LANGUAGE_SCOPE.to_string();
    }
    let primary = s.split('-').next().unwrap_or("");
    if primary.is_empty() {
        DEFAULT_LANGUAGE_SCOPE.to_string()
    } else {
        primary.to_string()
    }
}

/// One dictionary row, shaped for `CorrectionDictionary` consumption.
#[derive(Debug, Clone)]
pub struct DictEntry {
    pub phrase: String,
    pub replacement: String,
    pub category: String,
    pub added_via: String,
    pub usage_count: i64,
    pub last_used_at: Option<String>,
    pub language: String,
    pub speaker_id: String,
}

/// Result of [`EchoScribeDb::get_all_dictionary`].
#[derive(Debug, Clone)]
pub struct DictionaryData {
    /// Flat phrase -> replacement map (first scope seen wins the key).
    pub words: HashMap<String, String>,
    /// Every row, fully scoped.
    pub entries: Vec<DictEntry>,
    pub total_count: usize,
}

/// Embedded SQLite database handle (`db.py::EchoScribeDB`).
pub struct EchoScribeDb {
    conn: Mutex<Connection>,
    retention_days: f64,
    transcript_max_turns: i64,
}

impl EchoScribeDb {
    /// Open (creating if absent) the database at `path`. No JSON migration.
    pub fn open<P: AsRef<Path>>(path: P) -> anyhow::Result<Self> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).ok();
            }
        }
        let conn = Connection::open(path)?;
        Self::from_conn(conn)
    }

    /// Open a private in-memory database (tests).
    pub fn open_in_memory() -> anyhow::Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::from_conn(conn)
    }

    fn from_conn(conn: Connection) -> anyhow::Result<Self> {
        let db = Self {
            conn: Mutex::new(conn),
            retention_days: 30.0,
            transcript_max_turns: 500,
        };
        db.setup_pragmas()?;
        db.init_schema()?;
        db.ensure_language_scope()?;
        db.ensure_speaker_scope()?;
        db.ensure_transcript_memory()?;
        Ok(db)
    }

    /// Override retention defaults used when callers pass no explicit value
    /// (the server wires these from `Config`). Defaults: 30 days, 500 turns.
    pub fn set_retention_policy(&mut self, retention_days: f64, max_turns: i64) {
        self.retention_days = retention_days;
        self.transcript_max_turns = max_turns;
    }

    fn setup_pragmas(&self) -> rusqlite::Result<()> {
        let conn = self.conn.lock();
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;\
             PRAGMA synchronous = NORMAL;\
             PRAGMA foreign_keys = ON;",
        )
    }

    fn init_schema(&self) -> rusqlite::Result<()> {
        let conn = self.conn.lock();
        conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS dictionary_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                phrase TEXT NOT NULL,
                replacement TEXT NOT NULL,
                category TEXT DEFAULT 'tech',
                added_via TEXT DEFAULT 'manual',
                usage_count INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_used_at TIMESTAMP,
                language TEXT DEFAULT 'default',
                speaker_id TEXT DEFAULT '',
                UNIQUE(phrase, language, speaker_id)
            );
            CREATE INDEX IF NOT EXISTS idx_dict_phrase ON dictionary_entries(phrase);

            CREATE TABLE IF NOT EXISTS speaker_profiles (
                profile_id TEXT PRIMARY KEY,
                display_name TEXT DEFAULT '',
                embedding_json TEXT NOT NULL,
                embedding_dim INTEGER DEFAULT 0,
                sample_rate INTEGER DEFAULT 16000,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS dictation_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT UNIQUE NOT NULL,
                transcript TEXT NOT NULL,
                raw_transcript TEXT,
                engine TEXT,
                tone TEXT DEFAULT 'clean',
                word_count INTEGER DEFAULT 0,
                duration_seconds REAL DEFAULT 0.0,
                latency_ms REAL DEFAULT 0.0,
                timestamp REAL,
                conversation_id TEXT DEFAULT '',
                redacted INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_sessions_timestamp ON dictation_sessions(timestamp DESC);

            CREATE TABLE IF NOT EXISTS snippets (
                trigger TEXT PRIMARY KEY,
                replacement TEXT NOT NULL,
                description TEXT,
                category TEXT DEFAULT 'template'
            );

            CREATE TABLE IF NOT EXISTS stats (
                key TEXT PRIMARY KEY,
                value REAL DEFAULT 0.0
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS transcripts_fts USING fts5(
                transcript,
                content='dictation_sessions',
                content_rowid='id'
            );

            CREATE TRIGGER IF NOT EXISTS sessions_ai AFTER INSERT ON dictation_sessions BEGIN
                INSERT INTO transcripts_fts(rowid, transcript) VALUES (new.id, new.transcript);
            END;
            CREATE TRIGGER IF NOT EXISTS sessions_ad AFTER DELETE ON dictation_sessions BEGIN
                INSERT INTO transcripts_fts(transcripts_fts, rowid, transcript) VALUES('delete', old.id, old.transcript);
            END;
            CREATE TRIGGER IF NOT EXISTS sessions_au AFTER UPDATE ON dictation_sessions BEGIN
                INSERT INTO transcripts_fts(transcripts_fts, rowid, transcript) VALUES('delete', old.id, old.transcript);
                INSERT INTO transcripts_fts(rowid, transcript) VALUES (new.id, new.transcript);
            END;

            CREATE TABLE IF NOT EXISTS idempotency_records (
                key TEXT PRIMARY KEY,
                scope TEXT NOT NULL DEFAULT '',
                payload_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                response_json TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                expires_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_idempotency_expires ON idempotency_records(expires_at);
            CREATE INDEX IF NOT EXISTS idx_idempotency_scope ON idempotency_records(scope);

            -- Phase B: correction events log. Stores only the changed spans plus
            -- a hash of the surrounding sentence, never a full transcript.
            CREATE TABLE IF NOT EXISTS correction_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                source TEXT NOT NULL,
                wrong TEXT NOT NULL,
                "right" TEXT NOT NULL,
                context_hash TEXT,
                language TEXT DEFAULT 'default',
                speaker_id TEXT DEFAULT '',
                session_id TEXT,
                kind TEXT NOT NULL,
                applied INTEGER DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_corr_ts ON correction_events(ts DESC);
            CREATE INDEX IF NOT EXISTS idx_corr_pair ON correction_events(wrong, "right", language, speaker_id);

            -- Phase B: re-learning suppression after a learned rule is removed.
            CREATE TABLE IF NOT EXISTS learning_suppressions (
                wrong TEXT NOT NULL,
                "right" TEXT NOT NULL,
                language TEXT DEFAULT 'default',
                speaker_id TEXT DEFAULT '',
                until REAL NOT NULL,
                PRIMARY KEY (wrong, "right", language, speaker_id)
            );
            "#,
        )
    }

    /// Current retention window (days) for transcripts and correction events.
    pub fn retention_days(&self) -> f64 {
        self.retention_days
    }

    /// Current per-conversation turn cap.
    pub fn max_turns(&self) -> i64 {
        self.transcript_max_turns
    }

    // ---- idempotent migrations (preserve pre-existing Python DBs) ----------

    fn has_column(conn: &Connection, table: &str, column: &str) -> bool {
        let mut stmt = match conn.prepare(&format!("PRAGMA table_info({table});")) {
            Ok(s) => s,
            Err(_) => return false,
        };
        let names = stmt
            .query_map([], |row| row.get::<_, String>(1))
            .map(|rows| rows.filter_map(|r| r.ok()).collect::<Vec<_>>())
            .unwrap_or_default();
        names.iter().any(|n| n == column)
    }

    fn table_sql_compact(conn: &Connection, table: &str) -> String {
        conn.query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?;",
            params![table],
            |row| row.get::<_, Option<String>>(0),
        )
        .optional()
        .ok()
        .flatten()
        .flatten()
        .unwrap_or_default()
        .to_lowercase()
        .replace(' ', "")
    }

    fn ensure_language_scope(&self) -> rusqlite::Result<()> {
        let conn = self.conn.lock();
        if !Self::has_column(&conn, "dictionary_entries", "language") {
            conn.execute_batch(
                "ALTER TABLE dictionary_entries ADD COLUMN language TEXT DEFAULT 'default';\
                 UPDATE dictionary_entries SET language = 'default' WHERE language IS NULL OR TRIM(language) = '';\
                 CREATE INDEX IF NOT EXISTS idx_dict_language ON dictionary_entries(language);",
            )?;
        } else {
            conn.execute(
                "UPDATE dictionary_entries SET language = 'default' WHERE language IS NULL OR TRIM(language) = '';",
                [],
            )?;
        }
        let table_sql = Self::table_sql_compact(&conn, "dictionary_entries");
        let needs_rebuild = !table_sql.contains("unique(phrase,language)")
            && !table_sql.contains("unique(phrase,language,speaker_id)");
        if needs_rebuild {
            conn.execute_batch(
                r#"
                CREATE TABLE IF NOT EXISTS dictionary_entries_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    phrase TEXT NOT NULL,
                    replacement TEXT NOT NULL,
                    category TEXT DEFAULT 'tech',
                    added_via TEXT DEFAULT 'manual',
                    usage_count INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_used_at TIMESTAMP,
                    language TEXT DEFAULT 'default',
                    UNIQUE(phrase, language)
                );
                INSERT OR IGNORE INTO dictionary_entries_new
                    (id, phrase, replacement, category, added_via, usage_count, created_at, last_used_at, language)
                SELECT id, phrase, replacement, category, added_via, usage_count, created_at, last_used_at,
                       COALESCE(NULLIF(TRIM(language), ''), 'default')
                FROM dictionary_entries;
                DROP TABLE dictionary_entries;
                ALTER TABLE dictionary_entries_new RENAME TO dictionary_entries;
                CREATE INDEX IF NOT EXISTS idx_dict_phrase ON dictionary_entries(phrase);
                CREATE INDEX IF NOT EXISTS idx_dict_language ON dictionary_entries(language);
                "#,
            )?;
        }
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_dict_language ON dictionary_entries(language);",
            [],
        )
        .ok();
        Ok(())
    }

    fn ensure_speaker_scope(&self) -> rusqlite::Result<()> {
        let conn = self.conn.lock();
        if !Self::has_column(&conn, "dictionary_entries", "speaker_id") {
            conn.execute_batch(
                "ALTER TABLE dictionary_entries ADD COLUMN speaker_id TEXT DEFAULT '';\
                 UPDATE dictionary_entries SET speaker_id = '' WHERE speaker_id IS NULL OR TRIM(speaker_id) = '';\
                 CREATE INDEX IF NOT EXISTS idx_dict_speaker ON dictionary_entries(speaker_id);",
            )?;
        } else {
            conn.execute(
                "UPDATE dictionary_entries SET speaker_id = '' WHERE speaker_id IS NULL OR TRIM(speaker_id) = '';",
                [],
            )?;
        }
        let table_sql = Self::table_sql_compact(&conn, "dictionary_entries");
        if !table_sql.contains("unique(phrase,language,speaker_id)") {
            conn.execute_batch(
                r#"
                CREATE TABLE IF NOT EXISTS dictionary_entries_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    phrase TEXT NOT NULL,
                    replacement TEXT NOT NULL,
                    category TEXT DEFAULT 'tech',
                    added_via TEXT DEFAULT 'manual',
                    usage_count INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_used_at TIMESTAMP,
                    language TEXT DEFAULT 'default',
                    speaker_id TEXT DEFAULT '',
                    UNIQUE(phrase, language, speaker_id)
                );
                INSERT OR IGNORE INTO dictionary_entries_new
                    (id, phrase, replacement, category, added_via, usage_count, created_at, last_used_at, language, speaker_id)
                SELECT id, phrase, replacement, category, added_via, usage_count, created_at, last_used_at,
                       COALESCE(NULLIF(TRIM(language), ''), 'default'),
                       COALESCE(NULLIF(TRIM(speaker_id), ''), '')
                FROM dictionary_entries;
                DROP TABLE dictionary_entries;
                ALTER TABLE dictionary_entries_new RENAME TO dictionary_entries;
                CREATE INDEX IF NOT EXISTS idx_dict_phrase ON dictionary_entries(phrase);
                CREATE INDEX IF NOT EXISTS idx_dict_language ON dictionary_entries(language);
                CREATE INDEX IF NOT EXISTS idx_dict_speaker ON dictionary_entries(speaker_id);
                "#,
            )?;
        }
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_dict_speaker ON dictionary_entries(speaker_id);",
            [],
        )
        .ok();
        Ok(())
    }

    fn ensure_transcript_memory(&self) -> rusqlite::Result<()> {
        let conn = self.conn.lock();
        if !Self::has_column(&conn, "dictation_sessions", "conversation_id") {
            conn.execute(
                "ALTER TABLE dictation_sessions ADD COLUMN conversation_id TEXT DEFAULT '';",
                [],
            )?;
        }
        conn.execute(
            "UPDATE dictation_sessions SET conversation_id = '' WHERE conversation_id IS NULL;",
            [],
        )?;
        if !Self::has_column(&conn, "dictation_sessions", "redacted") {
            conn.execute(
                "ALTER TABLE dictation_sessions ADD COLUMN redacted INTEGER DEFAULT 0;",
                [],
            )?;
        }
        conn.execute(
            "UPDATE dictation_sessions SET redacted = 0 WHERE redacted IS NULL;",
            [],
        )?;
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sessions_conversation ON dictation_sessions(conversation_id, timestamp DESC);",
            [],
        )
        .ok();
        Ok(())
    }

    // ---- JSON migration ----------------------------------------------------

    /// Migrate legacy JSON files when the matching table is empty. Each path
    /// is optional; missing or unreadable files are skipped silently, exactly
    /// like `db.py::_migrate_from_json`.
    pub fn migrate_from_json(
        &self,
        dictionary_file: Option<&Path>,
        history_file: Option<&Path>,
        snippets_file: Option<&Path>,
        stats_file: Option<&Path>,
    ) {
        if let Some(path) = dictionary_file {
            if self.count("dictionary_entries") == 0 {
                self.migrate_dictionary_json(path);
            }
        }
        if let Some(path) = history_file {
            if self.count("dictation_sessions") == 0 {
                self.migrate_history_json(path);
            }
        }
        if let Some(path) = snippets_file {
            if self.count("snippets") == 0 {
                self.migrate_snippets_json(path);
            }
        }
        if let Some(path) = stats_file {
            if self.count("stats") == 0 {
                self.migrate_stats_json(path);
            }
        }
    }

    fn count(&self, table: &str) -> i64 {
        let conn = self.conn.lock();
        conn.query_row(&format!("SELECT COUNT(*) FROM {table};"), [], |r| r.get(0))
            .unwrap_or(0)
    }

    fn migrate_dictionary_json(&self, path: &Path) {
        let Ok(text) = std::fs::read_to_string(path) else { return };
        let Ok(data) = serde_json::from_str::<Value>(&text) else { return };
        let conn = self.conn.lock();
        let insert = |phrase: &str, rep: &Value, fallback_lang: &str| {
            let (rep_text, category, added_via, lang) = if let Value::Object(m) = rep {
                (
                    m.get("replacement").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    m.get("category").and_then(|v| v.as_str()).unwrap_or("tech").to_string(),
                    m.get("added_via").and_then(|v| v.as_str()).unwrap_or("manual").to_string(),
                    normalize_language_scope(m.get("language").and_then(|v| v.as_str()).or(Some(fallback_lang))),
                )
            } else {
                (
                    rep.as_str().map(|s| s.to_string()).unwrap_or_else(|| rep.to_string()),
                    "tech".to_string(),
                    "manual".to_string(),
                    fallback_lang.to_string(),
                )
            };
            conn.execute(
                "INSERT OR IGNORE INTO dictionary_entries (phrase, replacement, category, added_via, language) VALUES (?, ?, ?, ?, ?);",
                params![phrase.trim().to_lowercase(), rep_text, category, added_via, lang],
            )
            .ok();
        };
        if let Some(Value::Object(words)) = data.get("words") {
            for (phrase, rep) in words {
                insert(phrase, rep, "default");
            }
        }
        if let Some(Value::Object(lang_words)) = data.get("lang_words") {
            for (scope, scoped) in lang_words {
                if let Value::Object(bucket) = scoped {
                    let norm = normalize_language_scope(Some(scope));
                    for (phrase, rep) in bucket {
                        insert(phrase, rep, &norm);
                    }
                }
            }
        }
    }

    fn migrate_history_json(&self, path: &Path) {
        let Ok(text) = std::fs::read_to_string(path) else { return };
        let Ok(Value::Array(history)) = serde_json::from_str::<Value>(&text) else { return };
        let conn = self.conn.lock();
        for entry in &history {
            let transcript = entry.get("transcript").and_then(|v| v.as_str()).unwrap_or("");
            let s_id = entry
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| Uuid::new_v4().to_string());
            let raw = entry.get("raw_transcript").and_then(|v| v.as_str()).unwrap_or(transcript);
            let engine = entry.get("engine").and_then(|v| v.as_str()).unwrap_or("windows_local");
            let tone = entry.get("tone").and_then(|v| v.as_str()).unwrap_or("clean");
            let latency = entry.get("latency_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let ts = entry.get("timestamp").and_then(|v| v.as_f64()).unwrap_or_else(now_epoch);
            let wc = if transcript.is_empty() { 0 } else { transcript.split_whitespace().count() as i64 };
            conn.execute(
                "INSERT OR IGNORE INTO dictation_sessions (session_id, transcript, raw_transcript, engine, tone, word_count, latency_ms, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
                params![s_id, transcript, raw, engine, tone, wc, latency, ts],
            )
            .ok();
        }
    }

    fn migrate_snippets_json(&self, path: &Path) {
        let Ok(text) = std::fs::read_to_string(path) else { return };
        let Ok(Value::Object(snips)) = serde_json::from_str::<Value>(&text) else { return };
        let conn = self.conn.lock();
        for (trigger, val) in &snips {
            let (rep, desc) = match val {
                Value::String(s) => (s.clone(), String::new()),
                Value::Object(m) => (
                    m.get("replacement").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    m.get("description").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                ),
                _ => continue,
            };
            conn.execute(
                "INSERT OR IGNORE INTO snippets (trigger, replacement, description) VALUES (?, ?, ?);",
                params![trigger, rep, desc],
            )
            .ok();
        }
    }

    fn migrate_stats_json(&self, path: &Path) {
        let Ok(text) = std::fs::read_to_string(path) else { return };
        let Ok(Value::Object(stats)) = serde_json::from_str::<Value>(&text) else { return };
        let conn = self.conn.lock();
        for (k, v) in &stats {
            if let Some(f) = v.as_f64() {
                conn.execute(
                    "INSERT OR REPLACE INTO stats (key, value) VALUES (?, ?);",
                    params![k, f],
                )
                .ok();
            }
        }
    }

    // ---- dictionary repository --------------------------------------------

    /// Fetch all dictionary entries shaped for `CorrectionDictionary`.
    pub fn get_all_dictionary(&self) -> DictionaryData {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT phrase, replacement, category, added_via, usage_count, last_used_at, language, speaker_id \
                 FROM dictionary_entries ORDER BY usage_count DESC, phrase ASC;",
            )
            .expect("prepare get_all_dictionary");
        let entries: Vec<DictEntry> = stmt
            .query_map([], |row| {
                Ok(DictEntry {
                    phrase: row.get(0)?,
                    replacement: row.get(1)?,
                    category: row.get::<_, Option<String>>(2)?.unwrap_or_else(|| "tech".into()),
                    added_via: row.get::<_, Option<String>>(3)?.unwrap_or_else(|| "manual".into()),
                    usage_count: row.get::<_, Option<i64>>(4)?.unwrap_or(0),
                    last_used_at: row.get::<_, Option<String>>(5)?,
                    language: {
                        let raw: Option<String> = row.get(6)?;
                        normalize_language_scope(raw.as_deref())
                    },
                    speaker_id: {
                        let raw: Option<String> = row.get(7)?;
                        match raw.as_deref() {
                            Some(s) if !s.is_empty() => {
                                normalize_speaker_scope(Some(s)).unwrap_or_default()
                            }
                            _ => DEFAULT_SPEAKER_SCOPE.to_string(),
                        }
                    },
                })
            })
            .expect("query get_all_dictionary")
            .filter_map(|r| r.ok())
            .collect();

        let mut words = HashMap::new();
        for e in &entries {
            words.entry(e.phrase.clone()).or_insert_with(|| e.replacement.clone());
        }
        let total_count = entries.len();
        DictionaryData { words, entries, total_count }
    }

    /// Add or update a word mapping (per-language and per-speaker scope).
    pub fn add_dictionary_word(
        &self,
        phrase: &str,
        replacement: &str,
        category: &str,
        added_via: &str,
        language: &str,
        speaker_id: &str,
    ) -> bool {
        let norm_phrase = phrase.trim().to_lowercase();
        let norm_rep = replacement.trim().to_string();
        let norm_lang = normalize_language_scope(Some(language));
        let norm_spk = if speaker_id.is_empty() {
            DEFAULT_SPEAKER_SCOPE.to_string()
        } else {
            match normalize_speaker_scope(Some(speaker_id)) {
                Ok(s) => s,
                Err(_) => return false,
            }
        };
        if norm_phrase.is_empty() || norm_rep.is_empty() {
            return false;
        }
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO dictionary_entries (phrase, replacement, category, added_via, usage_count, language, speaker_id) \
             VALUES (?, ?, ?, ?, 1, ?, ?) \
             ON CONFLICT(phrase, language, speaker_id) DO UPDATE SET \
                replacement = excluded.replacement, category = excluded.category, added_via = excluded.added_via;",
            params![norm_phrase, norm_rep, category, added_via, norm_lang, norm_spk],
        )
        .is_ok()
    }

    /// Delete word mapping(s). `None`/`None` removes every scope.
    pub fn remove_dictionary_word(
        &self,
        phrase: &str,
        language: Option<&str>,
        speaker_id: Option<&str>,
    ) -> bool {
        let norm_phrase = phrase.trim().to_lowercase();
        let conn = self.conn.lock();
        let changed = match (language, speaker_id) {
            (None, None) => conn
                .execute("DELETE FROM dictionary_entries WHERE phrase = ?;", params![norm_phrase])
                .unwrap_or(0),
            (lang, None) => {
                let norm_lang = normalize_language_scope(lang);
                conn.execute(
                    "DELETE FROM dictionary_entries WHERE phrase = ? AND language = ? AND (speaker_id IS NULL OR speaker_id = '');",
                    params![norm_phrase, norm_lang],
                )
                .unwrap_or(0)
            }
            (lang, Some(spk)) => {
                let norm_spk = match normalize_speaker_scope(Some(spk)) {
                    Ok(s) => s,
                    Err(_) => return false,
                };
                match lang {
                    None => conn
                        .execute(
                            "DELETE FROM dictionary_entries WHERE phrase = ? AND speaker_id = ?;",
                            params![norm_phrase, norm_spk],
                        )
                        .unwrap_or(0),
                    Some(l) => {
                        let norm_lang = normalize_language_scope(Some(l));
                        conn.execute(
                            "DELETE FROM dictionary_entries WHERE phrase = ? AND language = ? AND speaker_id = ?;",
                            params![norm_phrase, norm_lang, norm_spk],
                        )
                        .unwrap_or(0)
                    }
                }
            }
        };
        changed > 0
    }

    /// Increment usage count and refresh `last_used_at` for a replacement.
    pub fn record_word_usage(&self, phrase: &str, language: Option<&str>, speaker_id: Option<&str>) {
        let norm_phrase = phrase.trim().to_lowercase();
        let conn = self.conn.lock();
        match (language, speaker_id) {
            (None, None) => {
                conn.execute(
                    "UPDATE dictionary_entries SET usage_count = usage_count + 1, last_used_at = CURRENT_TIMESTAMP WHERE phrase = ?;",
                    params![norm_phrase],
                )
                .ok();
            }
            (lang, None) => {
                let norm_lang = normalize_language_scope(lang);
                conn.execute(
                    "UPDATE dictionary_entries SET usage_count = usage_count + 1, last_used_at = CURRENT_TIMESTAMP WHERE phrase = ? AND language = ?;",
                    params![norm_phrase, norm_lang],
                )
                .ok();
            }
            (None, Some(spk)) => {
                if let Ok(norm_spk) = normalize_speaker_scope(Some(spk)) {
                    conn.execute(
                        "UPDATE dictionary_entries SET usage_count = usage_count + 1, last_used_at = CURRENT_TIMESTAMP WHERE phrase = ? AND speaker_id = ?;",
                        params![norm_phrase, norm_spk],
                    )
                    .ok();
                }
            }
            (Some(l), Some(spk)) => {
                if let Ok(norm_spk) = normalize_speaker_scope(Some(spk)) {
                    let norm_lang = normalize_language_scope(Some(l));
                    conn.execute(
                        "UPDATE dictionary_entries SET usage_count = usage_count + 1, last_used_at = CURRENT_TIMESTAMP WHERE phrase = ? AND language = ? AND speaker_id = ?;",
                        params![norm_phrase, norm_lang, norm_spk],
                    )
                    .ok();
                }
            }
        }
    }

    // ---- speaker profiles --------------------------------------------------

    /// Enroll or re-enroll a household speaker (local-only biometric store).
    pub fn upsert_speaker(
        &self,
        profile_id: &str,
        display_name: &str,
        embedding: &[f64],
        sample_rate: i64,
    ) -> bool {
        let pid = match normalize_speaker_scope(Some(profile_id)) {
            Ok(s) if !s.is_empty() => s,
            _ => return false,
        };
        let name: String = display_name.trim().chars().take(64).collect();
        let emb_json = serde_json::to_string(embedding).unwrap_or_else(|_| "[]".into());
        let sr = if sample_rate == 0 { 16000 } else { sample_rate };
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO speaker_profiles (profile_id, display_name, embedding_json, embedding_dim, sample_rate, updated_at) \
             VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP) \
             ON CONFLICT(profile_id) DO UPDATE SET display_name = excluded.display_name, embedding_json = excluded.embedding_json, \
                embedding_dim = excluded.embedding_dim, sample_rate = excluded.sample_rate, updated_at = CURRENT_TIMESTAMP;",
            params![pid, name, emb_json, embedding.len() as i64, sr],
        )
        .is_ok()
    }

    /// List enrolled household profiles (embeddings excluded unless asked).
    pub fn get_speakers(&self, include_embedding: bool) -> Vec<Value> {
        let conn = self.conn.lock();
        let cols = if include_embedding {
            "profile_id, display_name, embedding_dim, sample_rate, created_at, updated_at, embedding_json"
        } else {
            "profile_id, display_name, embedding_dim, sample_rate, created_at, updated_at"
        };
        let mut stmt = conn
            .prepare(&format!("SELECT {cols} FROM speaker_profiles ORDER BY profile_id ASC;"))
            .expect("prepare get_speakers");
        let rows = stmt
            .query_map([], |row| {
                let mut rec = Map::new();
                rec.insert("profile_id".into(), json!(row.get::<_, String>(0)?));
                rec.insert("display_name".into(), json!(row.get::<_, Option<String>>(1)?.unwrap_or_default()));
                rec.insert("embedding_dim".into(), json!(row.get::<_, Option<i64>>(2)?.unwrap_or(0)));
                rec.insert("sample_rate".into(), json!(row.get::<_, Option<i64>>(3)?.unwrap_or(16000)));
                rec.insert("created_at".into(), json!(row.get::<_, Option<String>>(4)?.unwrap_or_default()));
                rec.insert("updated_at".into(), json!(row.get::<_, Option<String>>(5)?.unwrap_or_default()));
                if include_embedding {
                    let raw: Option<String> = row.get(6)?;
                    let emb: Vec<f64> = raw
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<Vec<f64>>(s).ok())
                        .unwrap_or_default();
                    rec.insert("embedding".into(), json!(emb));
                }
                Ok(Value::Object(rec))
            })
            .expect("query get_speakers");
        rows.filter_map(|r| r.ok()).collect()
    }

    /// Delete one enrolled profile. Returns whether a row was removed.
    pub fn remove_speaker(&self, profile_id: &str) -> bool {
        let pid = match normalize_speaker_scope(Some(profile_id)) {
            Ok(s) if !s.is_empty() => s,
            _ => return false,
        };
        let conn = self.conn.lock();
        conn.execute("DELETE FROM speaker_profiles WHERE profile_id = ?;", params![pid])
            .unwrap_or(0)
            > 0
    }

    /// Delete every enrolled profile. Returns rows removed.
    pub fn purge_speakers(&self) -> i64 {
        let conn = self.conn.lock();
        conn.execute("DELETE FROM speaker_profiles;", []).unwrap_or(0) as i64
    }

    // ---- dictation sessions & FTS -----------------------------------------

    /// Store a finalized dictation session turn; returns its rowid (0 when the
    /// transcript is empty). Also increments cumulative stats.
    pub fn log_session(&self, entry: &Value) -> i64 {
        let transcript = entry.get("transcript").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        if transcript.is_empty() {
            return 0;
        }
        let s_id = entry
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        let raw = entry.get("raw_transcript").and_then(|v| v.as_str()).unwrap_or(&transcript).to_string();
        let engine = entry.get("engine").and_then(|v| v.as_str()).unwrap_or("windows_local");
        let tone = entry.get("tone").and_then(|v| v.as_str()).unwrap_or("clean");
        let word_count = entry
            .get("word_count")
            .and_then(|v| v.as_i64())
            .unwrap_or_else(|| transcript.split_whitespace().count() as i64);
        let duration = entry.get("duration_seconds").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let latency = entry.get("latency_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ts = entry.get("timestamp").and_then(|v| v.as_f64()).unwrap_or_else(now_epoch);
        let conv: String = entry
            .get("conversation_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .chars()
            .take(128)
            .collect();
        let redacted = match entry.get("redacted") {
            Some(Value::Bool(b)) => i64::from(*b),
            Some(v) => i64::from(v.as_i64().unwrap_or(0) != 0),
            None => 0,
        };

        let row_id = {
            let conn = self.conn.lock();
            conn.execute(
                "INSERT INTO dictation_sessions \
                 (session_id, transcript, raw_transcript, engine, tone, word_count, duration_seconds, latency_ms, timestamp, conversation_id, redacted) \
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                params![s_id, transcript, raw, engine, tone, word_count, duration, latency, ts, conv, redacted],
            )
            .ok();
            let rid = conn.last_insert_rowid();
            // Enforce the per-conversation turn cap: drop oldest beyond it.
            if self.transcript_max_turns > 0 && !conv.is_empty() {
                conn.execute(
                    "DELETE FROM dictation_sessions WHERE conversation_id = ? AND id NOT IN ( \
                        SELECT id FROM dictation_sessions WHERE conversation_id = ? ORDER BY timestamp DESC, id DESC LIMIT ?);",
                    params![conv, conv, self.transcript_max_turns],
                )
                .ok();
            }
            rid
        };
        self.increment_stats(word_count, duration);
        row_id
    }

    /// Recent sessions, newest first.
    pub fn get_recent_sessions(&self, limit: i64) -> Vec<Value> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT session_id, transcript, raw_transcript, engine, tone, word_count, duration_seconds, latency_ms, timestamp, conversation_id, redacted, created_at \
                 FROM dictation_sessions ORDER BY timestamp DESC LIMIT ?;",
            )
            .expect("prepare get_recent_sessions");
        let rows = stmt
            .query_map(params![limit], |row| Ok(full_turn_json(row)))
            .expect("query get_recent_sessions");
        rows.filter_map(|r| r.ok()).collect()
    }

    /// FTS5 search across stored transcripts; falls back to `LIKE` on error.
    pub fn search_sessions(&self, query: &str, limit: i64) -> Vec<Value> {
        let clean = query.trim();
        if clean.is_empty() {
            return self.get_recent_sessions(limit);
        }
        let fts_query = if clean.contains(' ') {
            format!("\"{clean}\"*")
        } else {
            format!("{clean}*")
        };
        let conn = self.conn.lock();
        let fts = conn.prepare(
            "SELECT s.session_id, s.transcript, s.engine, s.tone, s.word_count, s.timestamp, \
                    snippet(transcripts_fts, 0, '<mark class=\"fts-match\">', '</mark>', '...', 12) \
             FROM transcripts_fts f JOIN dictation_sessions s ON f.rowid = s.id \
             WHERE transcripts_fts MATCH ? ORDER BY rank LIMIT ?;",
        );
        if let Ok(mut stmt) = fts {
            if let Ok(rows) = stmt.query_map(params![fts_query, limit], |row| {
                let mut m = Map::new();
                m.insert("id".into(), json!(row.get::<_, String>(0)?));
                m.insert("transcript".into(), json!(row.get::<_, String>(1)?));
                m.insert("engine".into(), json!(row.get::<_, Option<String>>(2)?));
                m.insert("tone".into(), json!(row.get::<_, Option<String>>(3)?));
                m.insert("word_count".into(), json!(row.get::<_, Option<i64>>(4)?.unwrap_or(0)));
                m.insert("timestamp".into(), num_or_null(row.get::<_, Option<f64>>(5)?));
                m.insert("highlighted_snippet".into(), json!(row.get::<_, Option<String>>(6)?.unwrap_or_default()));
                Ok(Value::Object(m))
            }) {
                let collected: Vec<Value> = rows.filter_map(|r| r.ok()).collect();
                return collected;
            }
        }
        // LIKE fallback
        let mut stmt = conn
            .prepare(
                "SELECT session_id, transcript, engine, tone, word_count, timestamp \
                 FROM dictation_sessions WHERE transcript LIKE ? ORDER BY timestamp DESC LIMIT ?;",
            )
            .expect("prepare LIKE fallback");
        let like = format!("%{clean}%");
        let rows = stmt
            .query_map(params![like, limit], |row| {
                let mut m = Map::new();
                m.insert("id".into(), json!(row.get::<_, String>(0)?));
                m.insert("transcript".into(), json!(row.get::<_, String>(1)?));
                m.insert("engine".into(), json!(row.get::<_, Option<String>>(2)?));
                m.insert("tone".into(), json!(row.get::<_, Option<String>>(3)?));
                m.insert("word_count".into(), json!(row.get::<_, Option<i64>>(4)?.unwrap_or(0)));
                m.insert("timestamp".into(), num_or_null(row.get::<_, Option<f64>>(5)?));
                Ok(Value::Object(m))
            })
            .expect("query LIKE fallback");
        rows.filter_map(|r| r.ok()).collect()
    }

    // ---- transcript memory (P2-13) ----------------------------------------

    /// Fetch one stored turn by session id.
    pub fn get_turn(&self, session_id: &str) -> Option<Value> {
        if session_id.is_empty() {
            return None;
        }
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT session_id, transcript, raw_transcript, engine, tone, word_count, duration_seconds, latency_ms, timestamp, conversation_id, redacted, created_at \
             FROM dictation_sessions WHERE session_id = ?;",
            params![session_id],
            |row| Ok(full_turn_json(row)),
        )
        .optional()
        .ok()
        .flatten()
    }

    /// Turns of one conversation, oldest first. Empty id -> `[]`.
    pub fn get_conversation_turns(&self, conversation_id: &str, limit: i64) -> Vec<Value> {
        let conv = conversation_id.trim();
        if conv.is_empty() {
            return Vec::new();
        }
        let lim = limit.clamp(1, 10000);
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT session_id, transcript, raw_transcript, engine, tone, word_count, duration_seconds, latency_ms, timestamp, conversation_id, redacted, created_at \
                 FROM dictation_sessions WHERE conversation_id = ? ORDER BY timestamp ASC LIMIT ?;",
            )
            .expect("prepare get_conversation_turns");
        let rows = stmt
            .query_map(params![conv, lim], |row| Ok(full_turn_json(row)))
            .expect("query get_conversation_turns");
        rows.filter_map(|r| r.ok()).collect()
    }

    /// Most recent turn overall, or within one conversation when given.
    pub fn get_most_recent_turn(&self, conversation_id: &str) -> Option<Value> {
        let conv = conversation_id.trim();
        let conn = self.conn.lock();
        let base = "SELECT session_id, transcript, raw_transcript, engine, tone, word_count, duration_seconds, latency_ms, timestamp, conversation_id, redacted, created_at FROM dictation_sessions";
        if conv.is_empty() {
            conn.query_row(
                &format!("{base} ORDER BY timestamp DESC LIMIT 1;"),
                [],
                |row| Ok(full_turn_json(row)),
            )
            .optional()
            .ok()
            .flatten()
        } else {
            conn.query_row(
                &format!("{base} WHERE conversation_id = ? ORDER BY timestamp DESC LIMIT 1;"),
                params![conv],
                |row| Ok(full_turn_json(row)),
            )
            .optional()
            .ok()
            .flatten()
        }
    }

    /// Resolve a multi-turn correction against a prior turn.
    pub fn apply_multiturn_correction(
        &self,
        replacement: &str,
        prior_session_id: &str,
        conversation_id: &str,
        correction_raw: &str,
    ) -> Value {
        let new_text = replacement.trim().to_string();
        if new_text.is_empty() {
            return json!({"applied": false, "reason": "empty replacement"});
        }
        let prior = if !prior_session_id.trim().is_empty() {
            match self.get_turn(prior_session_id.trim()) {
                Some(p) => p,
                None => return json!({"applied": false, "reason": "prior turn not found"}),
            }
        } else {
            match self.get_most_recent_turn(conversation_id) {
                Some(p) => p,
                None => return json!({"applied": false, "reason": "no prior turn to correct"}),
            }
        };
        let prior_id = prior.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let prior_transcript = prior.get("transcript").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let prior_conv = prior.get("conversation_id").and_then(|v| v.as_str()).unwrap_or("");
        let conv = if !prior_conv.is_empty() {
            prior_conv.to_string()
        } else {
            conversation_id.trim().to_string()
        };
        let prior_tone = prior.get("tone").and_then(|v| v.as_str()).unwrap_or("clean").to_string();

        {
            let conn = self.conn.lock();
            conn.execute(
                "UPDATE dictation_sessions SET transcript = ?, word_count = ? WHERE session_id = ?;",
                params![new_text, new_text.split_whitespace().count() as i64, prior_id],
            )
            .ok();
        }
        let new_id = Uuid::new_v4().to_string();
        let raw = if correction_raw.is_empty() { new_text.clone() } else { correction_raw.to_string() };
        self.log_session(&json!({
            "id": new_id,
            "transcript": new_text,
            "raw_transcript": raw,
            "engine": "correction",
            "tone": prior_tone,
            "conversation_id": conv,
        }));
        json!({
            "applied": true,
            "prior_id": prior_id,
            "prior_transcript": prior_transcript,
            "resolved": new_text,
            "conversation_id": conv,
            "correction_id": new_id,
        })
    }

    /// Redact one stored turn in place (FTS follows via trigger).
    pub fn redact_session(&self, session_id: &str) -> Value {
        if session_id.trim().is_empty() {
            return json!({"applied": false, "reason": "missing session_id"});
        }
        let prior = match self.get_turn(session_id.trim()) {
            Some(p) => p,
            None => return json!({"applied": false, "reason": "turn not found"}),
        };
        let id = prior.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let transcript = prior.get("transcript").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let raw = prior.get("raw_transcript").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let redacted_text = redact_text(&transcript);
        let redacted_raw = redact_text(&raw);
        let changed = redacted_text != transcript || redacted_raw != raw;
        {
            let conn = self.conn.lock();
            // Redact both the refined transcript and the stored raw transcript.
            conn.execute(
                "UPDATE dictation_sessions SET transcript = ?, raw_transcript = ?, redacted = 1 WHERE session_id = ?;",
                params![redacted_text, redacted_raw, id],
            )
            .ok();
        }
        json!({
            "applied": true,
            "id": id,
            "redacted_transcript": redacted_text,
            "changed": changed,
        })
    }

    /// Delete one stored turn (FTS row follows via delete trigger).
    pub fn delete_session(&self, session_id: &str) -> bool {
        let sid = session_id.trim();
        if sid.is_empty() {
            return false;
        }
        let conn = self.conn.lock();
        conn.execute("DELETE FROM dictation_sessions WHERE session_id = ?;", params![sid])
            .unwrap_or(0)
            > 0
    }

    /// Explicit purge. Fail-closed: no scope and not `purge_all` deletes nothing.
    pub fn purge_transcripts(
        &self,
        conversation_id: &str,
        older_than: Option<f64>,
        purge_all: bool,
    ) -> Value {
        let conv = conversation_id.trim();
        if !purge_all && conv.is_empty() && older_than.is_none() {
            return json!({
                "purged": 0,
                "reason": "no scope given (pass conversation_id, older_than, or purge_all=true)"
            });
        }
        let mut clauses: Vec<String> = Vec::new();
        let mut params_vec: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();
        if !conv.is_empty() {
            clauses.push("conversation_id = ?".into());
            params_vec.push(Box::new(conv.to_string()));
        }
        if let Some(cutoff) = older_than {
            clauses.push("timestamp < ?".into());
            params_vec.push(Box::new(cutoff));
        }
        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", clauses.join(" AND "))
        };
        let conn = self.conn.lock();
        let refs: Vec<&dyn rusqlite::ToSql> = params_vec.iter().map(|b| b.as_ref()).collect();
        let purged = conn
            .execute(
                &format!("DELETE FROM dictation_sessions {where_sql};"),
                refs.as_slice(),
            )
            .unwrap_or(0);
        json!({ "purged": purged as i64 })
    }

    /// Delete turns older than the retention window. Returns counts.
    pub fn purge_expired(&self, retention_days: Option<f64>) -> Value {
        let days = retention_days.unwrap_or(self.retention_days);
        if days.is_nan() {
            return json!({"purged": 0, "reason": "invalid retention_days"});
        }
        // retention_days <= 0 means keep forever: never auto-delete.
        if days <= 0.0 {
            return json!({"purged": 0, "retention_days": days, "reason": "retention disabled (keep forever)"});
        }
        let cutoff = now_epoch() - days * 86400.0;
        let conn = self.conn.lock();
        let expired: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM dictation_sessions WHERE timestamp < ?;",
                params![cutoff],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let purged = conn
            .execute("DELETE FROM dictation_sessions WHERE timestamp < ?;", params![cutoff])
            .unwrap_or(0);
        json!({ "purged": purged as i64, "expired_found": expired, "retention_days": days })
    }

    /// Policy + counts for the retention endpoint (no deletion).
    pub fn get_retention_info(&self, retention_days: Option<f64>) -> Value {
        let days = retention_days.unwrap_or(self.retention_days);
        let cutoff = now_epoch() - days.max(0.0) * 86400.0;
        let conn = self.conn.lock();
        let (total, oldest, newest): (i64, Option<f64>, Option<f64>) = conn
            .query_row(
                "SELECT COUNT(*), MIN(timestamp), MAX(timestamp) FROM dictation_sessions;",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap_or((0, None, None));
        let expired: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM dictation_sessions WHERE timestamp < ?;",
                params![cutoff],
                |r| r.get(0),
            )
            .unwrap_or(0);
        json!({
            "retention_days": days,
            "max_turns": self.transcript_max_turns,
            "total_turns": total,
            "expired_turns": expired,
            "oldest_timestamp": num_or_null(oldest),
            "newest_timestamp": num_or_null(newest),
            "policy": "explicit purge only — nothing auto-deletes on read",
            "local_only": true,
        })
    }

    // ---- correction events & learning evidence (Phase B) ------------------

    /// Append one correction event. `wrong` is stored lowercased (phrase key);
    /// `right` keeps its casing. Returns the new rowid.
    #[allow(clippy::too_many_arguments)]
    pub fn record_correction_event(
        &self,
        source: &str,
        wrong: &str,
        right: &str,
        context_hash: &str,
        language: &str,
        speaker_id: &str,
        session_id: Option<&str>,
        kind: &str,
        applied: bool,
    ) -> i64 {
        let w = wrong.trim().to_lowercase();
        let r = right.trim().to_string();
        let lang = normalize_language_scope(Some(language));
        let spk = match normalize_speaker_scope(Some(speaker_id)) {
            Ok(s) => s,
            Err(_) => DEFAULT_SPEAKER_SCOPE.to_string(),
        };
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO correction_events (ts, source, wrong, \"right\", context_hash, language, speaker_id, session_id, kind, applied) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
            params![now_epoch(), source, w, r, context_hash, lang, spk, session_id, kind, i64::from(applied)],
        )
        .ok();
        conn.last_insert_rowid()
    }

    /// Distinct surrounding-context count for one `wrong -> right` pair in a
    /// scope (how much independent evidence the candidate has).
    pub fn distinct_context_count(&self, wrong: &str, right: &str, language: &str, speaker_id: &str) -> i64 {
        let (w, r, lang, spk) = self.norm_pair(wrong, right, language, speaker_id);
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT COUNT(DISTINCT COALESCE(context_hash, CAST(id AS TEXT))) FROM correction_events \
             WHERE wrong = ? AND \"right\" = ? AND language = ? AND speaker_id = ? \
               AND kind IN ('substitution','merge');",
            params![w, r, lang, spk],
            |row| row.get(0),
        )
        .unwrap_or(0)
    }

    /// True when the same `wrong` has a different `right` learned-kind event in
    /// the same scope (a conflicting correction that must block promotion).
    pub fn has_conflicting_correction(&self, wrong: &str, right: &str, language: &str, speaker_id: &str) -> bool {
        let (w, r, lang, spk) = self.norm_pair(wrong, right, language, speaker_id);
        let conn = self.conn.lock();
        let n: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM correction_events \
                 WHERE wrong = ? AND \"right\" != ? AND language = ? AND speaker_id = ? \
                   AND kind IN ('substitution','merge');",
                params![w, r, lang, spk],
                |row| row.get(0),
            )
            .unwrap_or(0);
        n > 0
    }

    /// Mark every event of one pair as applied (promoted to an active rule).
    pub fn mark_pair_applied(&self, wrong: &str, right: &str, language: &str, speaker_id: &str) {
        let (w, r, lang, spk) = self.norm_pair(wrong, right, language, speaker_id);
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE correction_events SET applied = 1 WHERE wrong = ? AND \"right\" = ? AND language = ? AND speaker_id = ?;",
            params![w, r, lang, spk],
        )
        .ok();
    }

    /// Suppress re-learning one exact pair for `days` (records a window end).
    pub fn add_suppression(&self, wrong: &str, right: &str, language: &str, speaker_id: &str, days: f64) {
        let (w, r, lang, spk) = self.norm_pair(wrong, right, language, speaker_id);
        let until = now_epoch() + days.max(0.0) * 86400.0;
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO learning_suppressions (wrong, \"right\", language, speaker_id, until) VALUES (?, ?, ?, ?, ?) \
             ON CONFLICT(wrong, \"right\", language, speaker_id) DO UPDATE SET until = excluded.until;",
            params![w, r, lang, spk, until],
        )
        .ok();
    }

    /// True when a pair is still within its suppression window.
    pub fn is_suppressed(&self, wrong: &str, right: &str, language: &str, speaker_id: &str) -> bool {
        let (w, r, lang, spk) = self.norm_pair(wrong, right, language, speaker_id);
        let conn = self.conn.lock();
        let until: Option<f64> = conn
            .query_row(
                "SELECT until FROM learning_suppressions WHERE wrong = ? AND \"right\" = ? AND language = ? AND speaker_id = ?;",
                params![w, r, lang, spk],
                |row| row.get(0),
            )
            .optional()
            .ok()
            .flatten();
        matches!(until, Some(u) if u > now_epoch())
    }

    fn norm_pair(&self, wrong: &str, right: &str, language: &str, speaker_id: &str) -> (String, String, String, String) {
        let w = wrong.trim().to_lowercase();
        let r = right.trim().to_string();
        let lang = normalize_language_scope(Some(language));
        let spk = normalize_speaker_scope(Some(speaker_id)).unwrap_or_default();
        (w, r, lang, spk)
    }

    /// Pending learning candidates: vocabulary pairs observed but not yet
    /// promoted. Each row carries observation count, conflict flag and scope.
    pub fn learning_candidates(&self) -> Vec<Value> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT wrong, \"right\", language, speaker_id, \
                        COUNT(DISTINCT COALESCE(context_hash, CAST(id AS TEXT))) AS obs, \
                        MIN(ts) AS first_seen, MAX(ts) AS last_seen \
                 FROM correction_events \
                 WHERE kind IN ('substitution','merge') AND applied = 0 \
                 GROUP BY wrong, \"right\", language, speaker_id \
                 ORDER BY obs DESC, last_seen DESC;",
            )
            .expect("prepare learning_candidates");
        let rows: Vec<(String, String, String, String, i64, f64, f64)> = stmt
            .query_map([], |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get::<_, Option<f64>>(5)?.unwrap_or(0.0),
                    row.get::<_, Option<f64>>(6)?.unwrap_or(0.0),
                ))
            })
            .expect("query learning_candidates")
            .filter_map(|r| r.ok())
            .collect();
        drop(stmt);
        rows.into_iter()
            .map(|(w, r, lang, spk, obs, first, last)| {
                let conflict: i64 = conn
                    .query_row(
                        "SELECT COUNT(*) FROM correction_events WHERE wrong = ? AND \"right\" != ? AND language = ? AND speaker_id = ? AND kind IN ('substitution','merge');",
                        params![w, r, lang, spk],
                        |row| row.get(0),
                    )
                    .unwrap_or(0);
                json!({
                    "wrong": w,
                    "right": r,
                    "language": lang,
                    "speaker_id": if spk.is_empty() { Value::Null } else { json!(spk) },
                    "observations": obs,
                    "conflict": conflict > 0,
                    "first_seen": num_or_null(Some(first)),
                    "last_seen": num_or_null(Some(last)),
                })
            })
            .collect()
    }

    /// Sum of `usage_count` for learned-origin dictionary rules (how often the
    /// learned vocabulary actually fired).
    pub fn learned_rule_hits(&self) -> i64 {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT COALESCE(SUM(usage_count), 0) FROM dictionary_entries WHERE added_via = 'learned';",
            [],
            |row| row.get(0),
        )
        .unwrap_or(0)
    }

    /// Per-day and total correction metrics over the last `days` days.
    pub fn correction_metrics(&self, days: i64) -> Value {
        let days = days.clamp(1, 3650);
        let since = now_epoch() - days as f64 * 86400.0;
        let conn = self.conn.lock();

        // Words dictated per day (UTC date bucket).
        let mut words_stmt = conn
            .prepare("SELECT date(timestamp, 'unixepoch') AS d, COALESCE(SUM(word_count),0) FROM dictation_sessions WHERE timestamp >= ? GROUP BY d;")
            .expect("prepare words_by_day");
        let words_by_day: HashMap<String, i64> = words_stmt
            .query_map(params![since], |row| Ok((row.get::<_, Option<String>>(0)?.unwrap_or_default(), row.get::<_, i64>(1)?)))
            .expect("query words_by_day")
            .filter_map(|r| r.ok())
            .collect();
        drop(words_stmt);

        // Corrections per day.
        let mut corr_stmt = conn
            .prepare("SELECT date(ts, 'unixepoch') AS d, COUNT(*) FROM correction_events WHERE ts >= ? GROUP BY d;")
            .expect("prepare corr_by_day");
        let corr_by_day: HashMap<String, i64> = corr_stmt
            .query_map(params![since], |row| Ok((row.get::<_, Option<String>>(0)?.unwrap_or_default(), row.get::<_, i64>(1)?)))
            .expect("query corr_by_day")
            .filter_map(|r| r.ok())
            .collect();
        drop(corr_stmt);

        // Regressions: a correction event whose pair already had an applied
        // (promoted) event at an earlier time — the learned rule did not hold.
        let mut reg_stmt = conn
            .prepare(
                "SELECT date(e.ts, 'unixepoch') AS d, COUNT(*) FROM correction_events e \
                 WHERE e.ts >= ? AND EXISTS ( \
                   SELECT 1 FROM correction_events p \
                   WHERE p.wrong = e.wrong AND p.language = e.language AND p.speaker_id = e.speaker_id \
                     AND p.applied = 1 AND p.ts < e.ts) \
                 GROUP BY d;",
            )
            .expect("prepare reg_by_day");
        let reg_by_day: HashMap<String, i64> = reg_stmt
            .query_map(params![since], |row| Ok((row.get::<_, Option<String>>(0)?.unwrap_or_default(), row.get::<_, i64>(1)?)))
            .expect("query reg_by_day")
            .filter_map(|r| r.ok())
            .collect();
        drop(reg_stmt);

        let mut days_set: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        days_set.extend(words_by_day.keys().cloned());
        days_set.extend(corr_by_day.keys().cloned());
        days_set.extend(reg_by_day.keys().cloned());

        let per_day: Vec<Value> = days_set
            .iter()
            .map(|d| {
                let w = *words_by_day.get(d).unwrap_or(&0);
                let c = *corr_by_day.get(d).unwrap_or(&0);
                let reg = *reg_by_day.get(d).unwrap_or(&0);
                let per100 = if w > 0 { round1(c as f64 * 100.0 / w as f64) } else { 0.0 };
                json!({"date": d, "words": w, "corrections": c, "corrections_per_100": per100, "regressions": reg})
            })
            .collect();

        let total_words: i64 = words_by_day.values().sum();
        let total_corr: i64 = corr_by_day.values().sum();
        let total_reg: i64 = reg_by_day.values().sum();

        let count_source = |src: &str| -> i64 {
            conn.query_row("SELECT COUNT(*) FROM correction_events WHERE ts >= ? AND source = ?;", params![since, src], |r| r.get(0)).unwrap_or(0)
        };
        let accepted = count_source("suggestion_accept");
        let dismissed = count_source("suggestion_dismiss");
        let acceptance_rate = if accepted + dismissed > 0 {
            round1(accepted as f64 * 100.0 / (accepted + dismissed) as f64)
        } else {
            0.0
        };
        let observed: i64 = conn
            .query_row(
                "SELECT COUNT(DISTINCT wrong || '|' || \"right\" || '|' || language || '|' || speaker_id) FROM correction_events WHERE kind IN ('substitution','merge') AND ts >= ?;",
                params![since],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let promoted: i64 = conn
            .query_row(
                "SELECT COUNT(DISTINCT wrong || '|' || \"right\" || '|' || language || '|' || speaker_id) FROM correction_events WHERE applied = 1;",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let dismissed_candidates: i64 = conn.query_row("SELECT COUNT(*) FROM learning_suppressions;", [], |r| r.get(0)).unwrap_or(0);

        json!({
            "days": days,
            "per_day": per_day,
            "totals": {
                "words": total_words,
                "corrections": total_corr,
                "corrections_per_100": if total_words > 0 { round1(total_corr as f64 * 100.0 / total_words as f64) } else { 0.0 },
                "regressions": total_reg,
                "candidates_observed": observed,
                "candidates_promoted": promoted,
                "candidates_dismissed": dismissed_candidates,
                "suggestion_accepted": accepted,
                "suggestion_dismissed": dismissed,
                "suggestion_acceptance_rate": acceptance_rate,
                "learned_rule_hits": self_learned_hits(&conn),
            },
            "local_only": true,
        })
    }

    /// Delete every correction event (suppressions kept). Returns count.
    pub fn purge_all_corrections(&self) -> i64 {
        let conn = self.conn.lock();
        conn.execute("DELETE FROM correction_events;", []).unwrap_or(0) as i64
    }

    /// Clear every correction event and suppression. Returns `(events, suppressions)`.
    pub fn reset_learning_events(&self) -> (i64, i64) {
        let conn = self.conn.lock();
        let events = conn.execute("DELETE FROM correction_events;", []).unwrap_or(0) as i64;
        let supp = conn.execute("DELETE FROM learning_suppressions;", []).unwrap_or(0) as i64;
        (events, supp)
    }

    /// Delete correction events older than the retention window. Returns count.
    pub fn purge_expired_corrections(&self, retention_days: Option<f64>) -> i64 {
        let days = retention_days.unwrap_or(self.retention_days);
        if days.is_nan() || days <= 0.0 {
            return 0;
        }
        let cutoff = now_epoch() - days * 86400.0;
        let conn = self.conn.lock();
        conn.execute("DELETE FROM correction_events WHERE ts < ?;", params![cutoff]).unwrap_or(0) as i64
    }

    // ---- stats -------------------------------------------------------------

    /// Cumulative usage metrics (`total_words`, `wpm`, `hours_saved`, ...).
    pub fn get_stats(&self) -> Value {
        let conn = self.conn.lock();
        let mut stmt = conn.prepare("SELECT key, value FROM stats;").expect("prepare stats");
        let map: HashMap<String, f64> = stmt
            .query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?)))
            .expect("query stats")
            .filter_map(|r| r.ok())
            .collect();
        let total_words = *map.get("total_words").unwrap_or(&0.0) as i64;
        let total_seconds = *map.get("total_duration_seconds").unwrap_or(&0.0);

        let wpm: i64 = if total_seconds > 10.0 {
            (total_words as f64 / (total_seconds / 60.0)) as i64
        } else {
            145
        };
        let mut hours_saved =
            round1((total_words as f64 / 40.0 - total_words as f64 / (wpm.max(100) as f64)) / 60.0);
        if hours_saved <= 0.0 {
            hours_saved = round1(total_words as f64 / 1400.0);
        }
        let final_hours = if total_words > 0 { hours_saved.max(0.1) } else { 0.0 };
        json!({
            "total_words": total_words,
            "total_duration_seconds": total_seconds,
            "wpm": wpm,
            "hours_saved": final_hours,
        })
    }

    /// Increment cumulative speech statistics.
    pub fn increment_stats(&self, word_count: i64, duration_seconds: f64) {
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO stats (key, value) VALUES ('total_words', ?) ON CONFLICT(key) DO UPDATE SET value = value + excluded.value;",
            params![word_count as f64],
        )
        .ok();
        conn.execute(
            "INSERT INTO stats (key, value) VALUES ('total_duration_seconds', ?) ON CONFLICT(key) DO UPDATE SET value = value + excluded.value;",
            params![duration_seconds],
        )
        .ok();
    }

    // ---- idempotency (Phase 11) -------------------------------------------

    /// Retrieve an idempotency record by key.
    pub fn get_idempotency_record(&self, key: &str) -> Option<Value> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT key, scope, payload_hash, status, response_json, created_at, updated_at, expires_at \
             FROM idempotency_records WHERE key = ?;",
            params![key],
            |row| {
                let mut m = Map::new();
                m.insert("key".into(), json!(row.get::<_, String>(0)?));
                m.insert("scope".into(), json!(row.get::<_, String>(1)?));
                m.insert("payload_hash".into(), json!(row.get::<_, String>(2)?));
                m.insert("status".into(), json!(row.get::<_, String>(3)?));
                m.insert("response_json".into(), json!(row.get::<_, Option<String>>(4)?));
                m.insert("created_at".into(), json!(row.get::<_, f64>(5)?));
                m.insert("updated_at".into(), json!(row.get::<_, f64>(6)?));
                m.insert("expires_at".into(), json!(row.get::<_, f64>(7)?));
                Ok(Value::Object(m))
            },
        )
        .optional()
        .ok()
        .flatten()
    }

    /// Atomically reserve a key with `IN_PROGRESS`. `false` when it exists.
    pub fn create_idempotency_record(
        &self,
        key: &str,
        scope: &str,
        payload_hash: &str,
        ttl_seconds: f64,
    ) -> bool {
        let now = now_epoch();
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO idempotency_records (key, scope, payload_hash, status, created_at, updated_at, expires_at) \
             VALUES (?, ?, ?, 'IN_PROGRESS', ?, ?, ?);",
            params![key, scope, payload_hash, now, now, now + ttl_seconds],
        )
        .is_ok()
    }

    /// Mark a record `COMPLETED` and persist its response JSON.
    pub fn update_idempotency_completed(&self, key: &str, response: &Value) {
        let now = now_epoch();
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE idempotency_records SET status = 'COMPLETED', response_json = ?, updated_at = ? WHERE key = ?;",
            params![response.to_string(), now, key],
        )
        .ok();
    }

    /// Mark a record `FAILED`.
    pub fn update_idempotency_failed(&self, key: &str, error_message: &str) {
        let now = now_epoch();
        let payload = json!({"error": error_message, "success": false}).to_string();
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE idempotency_records SET status = 'FAILED', response_json = ?, updated_at = ? WHERE key = ?;",
            params![payload, now, key],
        )
        .ok();
    }

    /// Refresh `updated_at` when resuming an interrupted in-progress record.
    pub fn touch_idempotency_record(&self, key: &str) {
        let now = now_epoch();
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE idempotency_records SET updated_at = ? WHERE key = ?;",
            params![now, key],
        )
        .ok();
    }

    /// Purge expired idempotency records. Returns rows removed.
    pub fn purge_expired_idempotency_records(&self) -> i64 {
        let now = now_epoch();
        let conn = self.conn.lock();
        conn.execute("DELETE FROM idempotency_records WHERE expires_at < ?;", params![now])
            .unwrap_or(0) as i64
    }

    /// Explicitly remove an idempotency record.
    pub fn delete_idempotency_record(&self, key: &str) -> bool {
        let conn = self.conn.lock();
        conn.execute("DELETE FROM idempotency_records WHERE key = ?;", params![key])
            .unwrap_or(0)
            > 0
    }

    /// Names of every table in the database (introspection helper).
    pub fn table_names_for_test(&self) -> Vec<String> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare("SELECT name FROM sqlite_master WHERE type = 'table';")
            .expect("prepare table list");
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .expect("query table list");
        rows.filter_map(|r| r.ok()).collect()
    }

    /// Raw insert of an idempotency record with explicit timestamps (used by
    /// the server and by tests that simulate interrupted/expired records).
    pub fn insert_idempotency_raw(
        &self,
        key: &str,
        scope: &str,
        payload_hash: &str,
        status: &str,
        created_at: f64,
        updated_at: f64,
        expires_at: f64,
    ) -> bool {
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO idempotency_records (key, scope, payload_hash, status, created_at, updated_at, expires_at) \
             VALUES (?, ?, ?, ?, ?, ?, ?);",
            params![key, scope, payload_hash, status, created_at, updated_at, expires_at],
        )
        .is_ok()
    }
}

fn self_learned_hits(conn: &Connection) -> i64 {
    conn.query_row(
        "SELECT COALESCE(SUM(usage_count), 0) FROM dictionary_entries WHERE added_via = 'learned';",
        [],
        |row| row.get(0),
    )
    .unwrap_or(0)
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

fn num_or_null(v: Option<f64>) -> Value {
    match v {
        Some(f) => json!(f),
        None => Value::Null,
    }
}

/// Build the full session-turn JSON object (12 columns, `session_id` as `id`).
fn full_turn_json(row: &rusqlite::Row) -> Value {
    let mut m = Map::new();
    m.insert("id".into(), json!(row.get::<_, String>(0).unwrap_or_default()));
    m.insert("transcript".into(), json!(row.get::<_, String>(1).unwrap_or_default()));
    m.insert("raw_transcript".into(), json!(row.get::<_, Option<String>>(2).unwrap_or(None)));
    m.insert("engine".into(), json!(row.get::<_, Option<String>>(3).unwrap_or(None)));
    m.insert("tone".into(), json!(row.get::<_, Option<String>>(4).unwrap_or(None)));
    m.insert("word_count".into(), json!(row.get::<_, Option<i64>>(5).unwrap_or(Some(0)).unwrap_or(0)));
    m.insert("duration_seconds".into(), json!(row.get::<_, Option<f64>>(6).unwrap_or(Some(0.0)).unwrap_or(0.0)));
    m.insert("latency_ms".into(), json!(row.get::<_, Option<f64>>(7).unwrap_or(Some(0.0)).unwrap_or(0.0)));
    m.insert("timestamp".into(), num_or_null(row.get::<_, Option<f64>>(8).unwrap_or(None)));
    m.insert("conversation_id".into(), json!(row.get::<_, Option<String>>(9).unwrap_or(None)));
    m.insert("redacted".into(), json!(row.get::<_, Option<i64>>(10).unwrap_or(Some(0)).unwrap_or(0)));
    m.insert("created_at".into(), json!(row.get::<_, Option<String>>(11).unwrap_or(None)));
    Value::Object(m)
}
