//! `AppState`: every singleton `server.py` builds at import time, wired once
//! and shared behind `Arc`.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use parking_lot::Mutex;
use serde_json::Value;
use tokio::sync::watch;
use voice_audio::{AudioCapture, AudioDeviceManager, SpeakerRecord, SpeakerRegistry, SpeakerStore, WakeWordDetector};
use voice_config::{Config, CredentialVault, LatencyTracker};
use voice_engines::transcription::{LocalAsrBackend, RegistryParts, WindowsLocalEngine};
use voice_engines::{EngineRegistry, Endpoints, TranscriberEngine, TtsManager};
use voice_store::{CorrectionDictionary, DictationPackManager, EchoScribeDb};
use voice_text::{
    ApiKeySource, FlowIntelligence, GroqChat, MobileRelay, NotetakerEngine, PartialsHub, StyleManager, TransformsEngine,
    VaultKeySource,
};

/// `MAX_HISTORY` in server.py.
pub const MAX_HISTORY: usize = 50;

/// In-memory history buffer plus the last finalized transcript (for in-place edits).
#[derive(Default)]
pub struct History {
    pub log: VecDeque<Value>,
    pub last_finalized: String,
}

/// Knobs a host (tests, the desktop shell) can set before the state is built.
pub struct StateOptions {
    /// Remote service roots. Tests point these at a dead local port.
    pub endpoints: Endpoints,
    /// Replace the probed on-device ASR backend (tests inject a scripted one).
    pub local_backend: Option<Arc<dyn LocalAsrBackend>>,
    /// Open the real input device on `/api/dictate/start` (cpal). The Python
    /// service never captured natively; default on, `KELVRA_NATIVE_MIC=0` turns it off.
    pub native_microphone: bool,
    /// Groq chat-completions URL used by transforms and notetaker.
    pub groq_chat_url: Option<String>,
}

impl Default for StateOptions {
    fn default() -> Self {
        let native = std::env::var("KELVRA_NATIVE_MIC")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
            .unwrap_or(true);
        Self { endpoints: Endpoints::default(), local_backend: None, native_microphone: native, groq_chat_url: None }
    }
}

/// Every server singleton.
pub struct AppState {
    pub config: Arc<Config>,
    pub vault: Arc<CredentialVault>,
    pub db: Arc<EchoScribeDb>,
    pub dictionary: Mutex<CorrectionDictionary>,
    pub packs: DictationPackManager,
    pub registry: Arc<EngineRegistry>,
    pub transcriber: Arc<TranscriberEngine>,
    pub capture: AudioCapture,
    pub devices: AudioDeviceManager,
    pub flow: FlowIntelligence,
    pub tts: Arc<TtsManager>,
    pub wake: WakeWordDetector,
    pub speakers: SpeakerRegistry,
    pub hub: Arc<PartialsHub>,
    pub relay: MobileRelay,
    pub latency: LatencyTracker,
    pub notetaker: NotetakerEngine,
    pub transforms: TransformsEngine,
    pub style: StyleManager,
    pub history: Mutex<History>,
    pub native_microphone: bool,
    pub http: reqwest::Client,
    pub(crate) idem_locks: Mutex<HashMap<String, watch::Receiver<bool>>>,
    /// Live per-session engine streams (chunk route and native capture).
    pub streams: crate::routes_stream::StreamSessions,
}

/// `SpeakerStore` over the SQLite `speaker_profiles` table.
pub struct DbSpeakerStore(pub Arc<EchoScribeDb>);

impl SpeakerStore for DbSpeakerStore {
    fn upsert_speaker(&self, profile_id: &str, display_name: &str, embedding: &[f64], sample_rate: u32) -> anyhow::Result<bool> {
        Ok(self.0.upsert_speaker(profile_id, display_name, embedding, sample_rate as i64))
    }

    fn get_speakers(&self, include_embedding: bool) -> anyhow::Result<Vec<SpeakerRecord>> {
        Ok(self
            .0
            .get_speakers(include_embedding)
            .into_iter()
            .map(|v| SpeakerRecord {
                profile_id: v["profile_id"].as_str().unwrap_or("").to_string(),
                display_name: v["display_name"].as_str().unwrap_or("").to_string(),
                embedding_dim: v["embedding_dim"].as_u64().unwrap_or(0) as usize,
                sample_rate: v["sample_rate"].as_u64().unwrap_or(16000) as u32,
                created_at: v["created_at"].as_str().unwrap_or("").to_string(),
                updated_at: v["updated_at"].as_str().unwrap_or("").to_string(),
                embedding: v.get("embedding").and_then(|e| serde_json::from_value::<Vec<f64>>(e.clone()).ok()),
            })
            .collect())
    }

    fn remove_speaker(&self, profile_id: &str) -> anyhow::Result<bool> {
        Ok(self.0.remove_speaker(profile_id))
    }

    fn purge_speakers(&self) -> anyhow::Result<usize> {
        Ok(self.0.purge_speakers().max(0) as usize)
    }
}

/// Whisper `prompt` biasing hint built from the local dictionary: the most-used
/// and most-recent replacement terms, scope-aware. No transcripts leave; only
/// vocabulary terms the user already stored. Reads the SQLite dictionary table
/// directly (never locks the `CorrectionDictionary` mutex from an engine call).
pub struct DictionaryHintProvider {
    pub db: Arc<EchoScribeDb>,
}

impl voice_engines::VocabularyHint for DictionaryHintProvider {
    fn hint(&self, language: Option<&str>) -> Option<String> {
        let scope = voice_store::normalize_language_scope(language);
        let data = self.db.get_all_dictionary();
        // Entries in the default scope plus the requested language scope.
        let mut entries: Vec<_> = data
            .entries
            .into_iter()
            .filter(|e| e.language == voice_store::DEFAULT_LANGUAGE_SCOPE || e.language == scope)
            .collect();
        // Most-used first, then most-recently used, then alphabetical.
        entries.sort_by(|a, b| {
            b.usage_count
                .cmp(&a.usage_count)
                .then_with(|| b.last_used_at.cmp(&a.last_used_at))
                .then_with(|| a.replacement.cmp(&b.replacement))
        });
        let mut seen = std::collections::HashSet::new();
        let mut terms = Vec::new();
        for e in entries {
            let term = e.replacement.trim().to_string();
            if term.is_empty() || !seen.insert(term.clone()) {
                continue;
            }
            terms.push(term);
            if terms.len() >= 64 {
                break;
            }
        }
        if terms.is_empty() {
            return None;
        }
        voice_engines::clamp_hint(Some(terms.join(", ")))
    }
}

/// Groq key for transforms/notetaker, withheld while local-only mode is on so
/// those engines take their offline heuristic path (no outbound call).
pub struct LocalOnlyGatedKeys {
    inner: VaultKeySource,
    transcriber: Arc<TranscriberEngine>,
}

impl ApiKeySource for LocalOnlyGatedKeys {
    fn groq_key(&self) -> Option<String> {
        if self.transcriber.local_only() {
            return None;
        }
        self.inner.groq_key()
    }
}

/// Build every singleton from `cfg` with production options.
pub fn build_state(cfg: Config) -> anyhow::Result<Arc<AppState>> {
    build_state_with(cfg, StateOptions::default())
}

/// Build every singleton with explicit options.
pub fn build_state_with(cfg: Config, opts: StateOptions) -> anyhow::Result<Arc<AppState>> {
    let paths = cfg.paths.clone();
    std::fs::create_dir_all(&paths.data_dir)?;
    let cfg = Arc::new(cfg);
    let vault = Arc::new(CredentialVault::new(&paths.data_dir));

    let mut db = EchoScribeDb::open(&paths.db_path)?;
    db.set_retention_policy(cfg.transcript_retention_days as f64, cfg.transcript_max_turns);
    db.migrate_from_json(
        Some(&paths.dictionary_file),
        Some(&paths.history_file),
        Some(&paths.snippets_file),
        Some(&paths.stats_file),
    );
    let db = Arc::new(db);

    // Retention sweep once at startup. retention_days <= 0 means keep forever
    // (both calls then no-op). Nothing auto-deletes again until the next boot.
    {
        let turns = db.purge_expired(None);
        let corr = db.purge_expired_corrections(None);
        let purged_turns = turns.get("purged").and_then(|v| v.as_i64()).unwrap_or(0);
        if purged_turns > 0 || corr > 0 {
            tracing::info!("Startup retention sweep: {purged_turns} turns, {corr} correction events purged.");
        }
    }

    let dictionary =
        CorrectionDictionary::new(db.clone(), &paths.dictionary_file, &paths.snippets_file, &paths.suggestions_file);
    let packs = DictationPackManager::new(&paths.packs_dir, paths.data_dir.join("dictation_packs.json"));

    let mut parts = RegistryParts::from_config(cfg.clone(), vault.clone(), &opts.endpoints);
    if let Some(backend) = opts.local_backend.clone() {
        parts.windows_local = Arc::new(WindowsLocalEngine::with_backend(backend));
    }
    let registry = Arc::new(EngineRegistry::from_parts(parts, "auto"));
    // Wire the vocabulary-hint provider into the cloud engines (Groq + OpenAI
    // cloud). It biases Whisper toward the user's stored domain terms; it is
    // only consulted when a cloud engine actually runs (blocked under local-only).
    {
        let hint: Arc<dyn voice_engines::VocabularyHint> = Arc::new(DictionaryHintProvider { db: db.clone() });
        registry.parts.groq_whisper.set_vocabulary_hint(hint.clone());
        registry.parts.model_api.set_vocabulary_hint(hint);
    }
    let transcriber = Arc::new(TranscriberEngine::new(&cfg, registry.clone()));

    let capture = AudioCapture::from_config(&cfg);
    let devices = AudioDeviceManager::from_config(&cfg);
    capture.sync_from_device_manager(&devices);

    let flow = FlowIntelligence::new(&paths.stats_file);
    let tts = Arc::new(TtsManager::new(cfg.clone(), vault.clone(), &opts.endpoints));
    let wake = WakeWordDetector::from_config(&cfg);
    let speakers = SpeakerRegistry::from_config(&cfg, Some(Arc::new(DbSpeakerStore(db.clone()))));
    let relay = MobileRelay::from_config(&cfg);

    let keys: Arc<dyn ApiKeySource> =
        Arc::new(LocalOnlyGatedKeys { inner: VaultKeySource::new(vault.clone()), transcriber: transcriber.clone() });
    let chat = match &opts.groq_chat_url {
        Some(u) => GroqChat::new(u.clone()),
        None => GroqChat::default(),
    };
    let notetaker = NotetakerEngine::new(NotetakerEngine::notes_path_in(&paths.data_dir), keys.clone(), chat.clone());
    let transforms = TransformsEngine::new(keys, chat);
    let style = StyleManager::new(StyleManager::file_in(&paths.data_dir));

    Ok(Arc::new(AppState {
        config: cfg,
        vault,
        db,
        dictionary: Mutex::new(dictionary),
        packs,
        registry,
        transcriber,
        capture,
        devices,
        flow,
        tts,
        wake,
        speakers,
        hub: Arc::new(PartialsHub::new()),
        relay,
        latency: LatencyTracker::new(),
        notetaker,
        transforms,
        style,
        history: Mutex::new(History::default()),
        native_microphone: opts.native_microphone,
        http: reqwest::Client::new(),
        idem_locks: Mutex::new(HashMap::new()),
        streams: Default::default(),
    }))
}

impl AppState {
    /// server.py `_log_history`: in-memory (newest first, 50), SQLite
    /// `log_session`, and `history.json` with the newest 20.
    pub fn log_history(&self, entry: Value) {
        let snapshot: Vec<Value> = {
            let mut h = self.history.lock();
            h.last_finalized = entry.get("transcript").and_then(Value::as_str).unwrap_or("").to_string();
            h.log.push_front(entry.clone());
            while h.log.len() > MAX_HISTORY {
                h.log.pop_back();
            }
            h.log.iter().take(20).cloned().collect()
        };
        self.db.log_session(&entry);
        let path = &self.config.paths.history_file;
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match serde_json::to_string_pretty(&snapshot) {
            Ok(text) => {
                if let Err(e) = std::fs::write(path, text) {
                    tracing::debug!("Could not persist history: {e}");
                }
            }
            Err(e) => tracing::debug!("Could not persist history: {e}"),
        }
    }

    pub fn last_finalized(&self) -> String {
        self.history.lock().last_finalized.clone()
    }

    /// Redact the in-memory history buffer and the `history.json` copy for one
    /// session id (the SQLite copy is redacted separately by `redact_session`).
    pub fn redact_history(&self, session_id: &str) {
        let snapshot: Vec<Value> = {
            let mut h = self.history.lock();
            for entry in h.log.iter_mut() {
                let is_match = entry.get("id").and_then(Value::as_str) == Some(session_id)
                    || entry.get("session_id").and_then(Value::as_str) == Some(session_id);
                if !is_match {
                    continue;
                }
                if let Value::Object(m) = entry {
                    for key in ["transcript", "raw_transcript"] {
                        if let Some(Value::String(s)) = m.get(key) {
                            let red = voice_store::redact_text(s);
                            m.insert(key.into(), Value::String(red));
                        }
                    }
                    m.insert("redacted".into(), Value::Bool(true));
                }
            }
            if h.last_finalized.is_empty() {
                // nothing
            }
            h.log.iter().take(20).cloned().collect()
        };
        let path = &self.config.paths.history_file;
        if let Ok(text) = serde_json::to_string_pretty(&snapshot) {
            let _ = std::fs::write(path, text);
        }
    }

    pub fn history_snapshot(&self) -> Vec<Value> {
        self.history.lock().log.iter().cloned().collect()
    }

    /// The air-gap guard for streaming paths: a cloud engine gets no audio
    /// while local-only mode is on.
    pub fn cloud_blocked(&self, engine: &dyn voice_engines::TranscriptionEngine) -> bool {
        self.transcriber.local_only() && engine.is_cloud()
    }
}
