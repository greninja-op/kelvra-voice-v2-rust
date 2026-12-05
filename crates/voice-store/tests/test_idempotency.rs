//! DB-level parts of `tests/test_idempotency.py`.
//!
//! The HTTP flow (first/duplicate request, 409 on payload mismatch, header
//! behavior, audio normalization) lives at the server layer and is not ported
//! here; only the idempotency-record store operations the server relies on are
//! covered (see the task report).

use serde_json::json;
use voice_store::{now_epoch, EchoScribeDb};

fn db() -> (EchoScribeDb, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let db = EchoScribeDb::open(dir.path().join("idem.db")).unwrap();
    (db, dir)
}

#[test]
fn create_reserves_and_rejects_duplicate() {
    let (db, _dir) = db();
    assert!(db.create_idempotency_record("k1", "default", "hash", 604800.0));
    // Second reservation of the same key must fail (key already exists).
    assert!(!db.create_idempotency_record("k1", "default", "hash2", 604800.0));
    let rec = db.get_idempotency_record("k1").unwrap();
    assert_eq!(rec["status"], "IN_PROGRESS");
    assert_eq!(rec["scope"], "default");
}

#[test]
fn complete_persists_response() {
    let (db, _dir) = db();
    db.create_idempotency_record("k2", "default", "hash", 604800.0);
    db.update_idempotency_completed("k2", &json!({"transcript": "done", "success": true}));
    let rec = db.get_idempotency_record("k2").unwrap();
    assert_eq!(rec["status"], "COMPLETED");
    assert!(rec["response_json"].as_str().unwrap().contains("done"));
}

#[test]
fn failed_marks_record() {
    let (db, _dir) = db();
    db.create_idempotency_record("k3", "default", "hash", 604800.0);
    db.update_idempotency_failed("k3", "boom");
    let rec = db.get_idempotency_record("k3").unwrap();
    assert_eq!(rec["status"], "FAILED");
    assert!(rec["response_json"].as_str().unwrap().contains("boom"));
}

#[test]
fn interrupted_processing_recovery() {
    // Mirror the Python test's DB setup: an old IN_PROGRESS record is resumed
    // (touched) and then completed.
    let (db, _dir) = db();
    let key = "interrupted";
    let old = now_epoch() - 120.0;
    assert!(db.insert_idempotency_raw(key, "default", "mockhash", "IN_PROGRESS", old, old, old + 86400.0));
    db.touch_idempotency_record(key);
    db.update_idempotency_completed(key, &json!({"success": true}));
    assert_eq!(db.get_idempotency_record(key).unwrap()["status"], "COMPLETED");
}

#[test]
fn purge_expired_idempotency_records() {
    let (db, _dir) = db();
    let old = now_epoch() - 2000.0;
    assert!(db.insert_idempotency_raw("expired", "default", "hash", "COMPLETED", old, old, old - 100.0));
    let purged = db.purge_expired_idempotency_records();
    assert!(purged >= 1);
    assert!(db.get_idempotency_record("expired").is_none());
}

#[test]
fn delete_record() {
    let (db, _dir) = db();
    db.create_idempotency_record("k4", "default", "hash", 604800.0);
    assert!(db.delete_idempotency_record("k4"));
    assert!(!db.delete_idempotency_record("k4"));
    assert!(db.get_idempotency_record("k4").is_none());
}
