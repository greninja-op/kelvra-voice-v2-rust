//! Port of `tests/test_db.py` — embedded SQLite database architecture.

use serde_json::json;
use voice_store::EchoScribeDb;

fn tmp_db() -> (EchoScribeDb, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let db = EchoScribeDb::open(dir.path().join("test_echoscribe.db")).unwrap();
    (db, dir)
}

#[test]
fn schema_initialization() {
    let (db, _dir) = tmp_db();
    let tables = db.table_names_for_test();
    for expected in ["dictionary_entries", "dictation_sessions", "snippets", "stats"] {
        assert!(tables.contains(&expected.to_string()), "missing table {expected}");
    }
}

#[test]
fn dictionary_crud_and_frequency() {
    let (db, _dir) = tmp_db();
    assert!(db.add_dictionary_word("fast api", "FastAPI", "code", "auto", "default", ""));

    let data = db.get_all_dictionary();
    assert_eq!(data.total_count, 1);
    assert_eq!(data.words.get("fast api").map(|s| s.as_str()), Some("FastAPI"));
    assert_eq!(data.entries[0].added_via, "auto");
    assert_eq!(data.entries[0].usage_count, 1);

    db.record_word_usage("fast api", None, None);
    db.record_word_usage("fast api", None, None);
    assert_eq!(db.get_all_dictionary().entries[0].usage_count, 3);

    assert!(db.remove_dictionary_word("fast api", None, None));
    assert_eq!(db.get_all_dictionary().total_count, 0);
}

#[test]
fn session_logging_and_fts_search() {
    let (db, _dir) = tmp_db();
    let id1 = db.log_session(&json!({
        "transcript": "Implemented OAuth2 authentication for FastAPI backend.",
        "engine": "windows_local", "tone": "clean", "word_count": 6, "duration_seconds": 3.2,
    }));
    let id2 = db.log_session(&json!({
        "transcript": "Refactored Docker Compose configuration with PostgreSQL database.",
        "engine": "macos_native", "tone": "code", "word_count": 7, "duration_seconds": 4.1,
    }));
    assert!(id1 > 0);
    assert!(id2 > 0);

    assert_eq!(db.get_recent_sessions(10).len(), 2);

    let r1 = db.search_sessions("OAuth2", 20);
    assert_eq!(r1.len(), 1);
    assert!(r1[0]["transcript"].as_str().unwrap().contains("OAuth2"));

    let r2 = db.search_sessions("PostgreSQL", 20);
    assert_eq!(r2.len(), 1);
    assert!(r2[0]["transcript"].as_str().unwrap().contains("PostgreSQL"));
}

#[test]
fn cumulative_statistics() {
    let (db, _dir) = tmp_db();
    db.increment_stats(500, 120.0);
    let stats = db.get_stats();
    assert_eq!(stats["total_words"].as_i64(), Some(500));
    assert!(stats["hours_saved"].as_f64().unwrap() > 0.0);
}

#[test]
fn auto_migration_from_json() {
    let dir = tempfile::tempdir().unwrap();
    let dict_file = dir.path().join("dictionary.json");
    std::fs::write(
        &dict_file,
        serde_json::to_string(&json!({
            "words": {
                "fast api": {"replacement": "FastAPI", "category": "code"},
                "git hub": {"replacement": "GitHub", "category": "tech"}
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let db = EchoScribeDb::open(dir.path().join("migrated.db")).unwrap();
    db.migrate_from_json(Some(&dict_file), None, None, None);
    assert!(db.get_all_dictionary().total_count > 0);
}
