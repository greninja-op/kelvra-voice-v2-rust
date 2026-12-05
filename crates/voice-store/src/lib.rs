//! Kelvra Voice local store.
//!
//! Port of the Python modules `db.py`, `dictionary.py`, `dictation_packs.py`,
//! and `transcript_memory.py`: an embedded SQLite store, the correction
//! dictionary, domain dictation packs, and conversation-scoped transcript
//! memory helpers. Everything is local-first and takes explicit paths plus an
//! `Arc<EchoScribeDb>`; there are no global singletons.

pub mod database;
pub mod dictation_packs;
pub mod dictionary;
pub mod learning;
pub mod phonetics;
pub mod transcript_memory;

pub use database::{
    normalize_language_scope, normalize_speaker_scope, DictEntry, DictionaryData, EchoScribeDb,
    DEFAULT_LANGUAGE_SCOPE, DEFAULT_SPEAKER_SCOPE,
};
pub use dictation_packs::{
    default_packs_dir, validate_pack, DictationPackManager, Pack, PackEntry, PackError,
    PACK_ADDED_VIA_PREFIX, PACK_FORMAT_VERSION,
};
pub use dictionary::{CorrectionDictionary, WordRecord};
pub use learning::{classify, context_hash, min_observations_from_env, CorrectionKind, DEFAULT_MIN_OBSERVATIONS, SUPPRESSION_DAYS};
pub use phonetics::{levenshtein, normalized_distance, phonetically_similar, soundex};
pub use transcript_memory::{
    is_correction, is_expired, normalize_conversation_id, now_epoch, parse_correction, redact_text,
    MAX_CONVERSATION_ID_LEN,
};
