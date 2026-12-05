//! Port of `tests/test_transcript_memory.py` — conversation-scoped memory.
//!
//! The pure-function and DB-level cases are ported. The `TestTranscriptMemoryHTTP`
//! class is a server-level concern (FastAPI `TestClient`) and belongs to the
//! `voice-server` crate; see the task report.

use serde_json::{json, Value};
use voice_store::{
    is_correction, is_expired, normalize_conversation_id, parse_correction, redact_text,
    EchoScribeDb,
};

fn turn(text: &str, conv: &str, ts: Option<f64>) -> Value {
    let id = uuid::Uuid::new_v4().to_string();
    let mut v = json!({
        "id": id,
        "transcript": text,
        "engine": "windows_local",
        "tone": "clean",
        "conversation_id": conv,
    });
    if let Some(t) = ts {
        v["timestamp"] = json!(t);
    } else {
        v["timestamp"] = json!(voice_store::now_epoch());
    }
    v
}

// ---- correction parser ----------------------------------------------------

#[test]
fn frames_resolve() {
    assert_eq!(parse_correction("no, I meant hello world").as_deref(), Some("hello world"));
    assert_eq!(parse_correction("No I meant  hello   ").as_deref(), Some("hello"));
    assert_eq!(parse_correction("sorry, I meant the second option").as_deref(), Some("the second option"));
    assert_eq!(parse_correction("sorry I mean blue").as_deref(), Some("blue"));
    assert_eq!(parse_correction("actually send the email").as_deref(), Some("send the email"));
    assert_eq!(parse_correction("actually, send the email").as_deref(), Some("send the email"));
    assert_eq!(parse_correction("correction: deploy on Friday").as_deref(), Some("deploy on Friday"));
    assert_eq!(parse_correction("no, it's Tuesday").as_deref(), Some("Tuesday"));
    assert_eq!(parse_correction("no — ship it today").as_deref(), Some("ship it today"));
    assert_eq!(parse_correction("scratch that, restart the server").as_deref(), Some("restart the server"));
}

#[test]
fn plain_dictation_is_not_correction() {
    for plain in [
        "no",
        "no.",
        "notes from the meeting",
        "noble gases are inert",
        "notify the team tomorrow",
        "I said no such thing",
        "the answer is no doubt correct",
        "",
        "   ",
    ] {
        assert!(parse_correction(plain).is_none(), "should not fire on {plain:?}");
        assert!(!is_correction(plain));
    }
}

#[test]
fn empty_replacement_is_not_correction() {
    assert!(parse_correction("no, I meant ").is_none());
    assert!(parse_correction("actually ").is_none());
    assert!(parse_correction("correction: ").is_none());
}

// ---- redaction ------------------------------------------------------------

#[test]
fn email_phone_secret_number() {
    let out = redact_text("mail me at ada@example.com tomorrow");
    assert!(out.contains("[redacted:email]"));
    assert!(!out.contains("ada@example.com"));

    let out = redact_text("call +1 (555) 123-4567 now");
    assert!(out.contains("[redacted:phone]"));
    assert!(!out.contains("555"));

    let out = redact_text("key sk-live-abc123XYZ789 here");
    assert!(out.contains("[redacted:secret]"));

    let out = redact_text("order 123456 confirmed");
    assert!(out.contains("[redacted:number]"));

    assert_eq!(redact_text("in 2026 we ship 5 features"), "in 2026 we ship 5 features");
}

#[test]
fn idempotent_and_safe() {
    let once = redact_text("a@b.com 123456");
    assert_eq!(redact_text(&once), once);
    assert_eq!(redact_text("plain dictation"), "plain dictation");
}

// ---- conversation id + expiry ---------------------------------------------

#[test]
fn normalize() {
    assert_eq!(normalize_conversation_id(None).unwrap(), "");
    assert_eq!(normalize_conversation_id(Some("   ")).unwrap(), "");
    assert_eq!(normalize_conversation_id(Some("  convo-1 ")).unwrap(), "convo-1");
    assert!(normalize_conversation_id(Some(&"x".repeat(129))).is_err());
}

#[test]
fn is_expired_cases() {
    let now = voice_store::now_epoch();
    assert!(is_expired(now - 31.0 * 86400.0, 30.0, Some(now)));
    assert!(!is_expired(now - 29.0 * 86400.0, 30.0, Some(now)));
    assert!(!is_expired(-5.0, 30.0, Some(now)));
    assert!(is_expired(now - 1.0, 0.0, Some(now)));
}

// ---- DB-level transcript memory -------------------------------------------

fn mem_db() -> (EchoScribeDb, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let db = EchoScribeDb::open(dir.path().join("p213.db")).unwrap();
    (db, dir)
}

#[test]
fn conversation_scoping() {
    let (db, _dir) = mem_db();
    db.log_session(&turn("first in alpha", "alpha", None));
    db.log_session(&turn("second in alpha", "alpha", None));
    db.log_session(&turn("lonely beta", "beta", None));
    db.log_session(&turn("ungrouped legacy", "", None));

    let alpha = db.get_conversation_turns("alpha", 100);
    assert_eq!(alpha.len(), 2);
    assert!(alpha[0]["timestamp"].as_f64().unwrap() <= alpha[1]["timestamp"].as_f64().unwrap());
    assert_eq!(db.get_conversation_turns("beta", 100)[0]["transcript"], "lonely beta");
    assert!(db.get_conversation_turns("", 100).is_empty());
    assert!(db.get_conversation_turns("missing", 100).is_empty());
}

#[test]
fn legacy_rows_still_readable() {
    let (db, _dir) = mem_db();
    db.log_session(&json!({"transcript": "legacy turn, no conversation key"}));
    let recent = db.get_recent_sessions(5);
    assert!(recent.iter().any(|r| r["transcript"] == "legacy turn, no conversation key"));
}

#[test]
fn multiturn_correction_resolves_prior() {
    let (db, _dir) = mem_db();
    let prior = turn("deploy on Monday", "c1", None);
    let prior_id = prior["id"].as_str().unwrap().to_string();
    db.log_session(&prior);
    let res = db.apply_multiturn_correction("deploy on Friday", "", "c1", "no, I meant deploy on Friday");
    assert_eq!(res["applied"], true);
    assert_eq!(res["prior_id"].as_str().unwrap(), prior_id);
    assert_eq!(res["resolved"], "deploy on Friday");
    let updated = db.get_turn(&prior_id).unwrap();
    assert_eq!(updated["transcript"], "deploy on Friday");
    assert_eq!(updated["raw_transcript"], "deploy on Monday");
    let convo = db.get_conversation_turns("c1", 100);
    assert_eq!(convo.len(), 2);
    assert_eq!(convo.last().unwrap()["transcript"], "deploy on Friday");
}

#[test]
fn correction_by_prior_id() {
    let (db, _dir) = mem_db();
    let a = turn("first", "c2", None);
    let b = turn("second", "c2", None);
    let a_id = a["id"].as_str().unwrap().to_string();
    let b_id = b["id"].as_str().unwrap().to_string();
    db.log_session(&a);
    db.log_session(&b);
    let res = db.apply_multiturn_correction("first, revised", &a_id, "", "");
    assert_eq!(res["applied"], true);
    assert_eq!(db.get_turn(&a_id).unwrap()["transcript"], "first, revised");
    assert_eq!(db.get_turn(&b_id).unwrap()["transcript"], "second");
}

#[test]
fn correction_no_history_fails_honestly() {
    let (db, _dir) = mem_db();
    assert_eq!(db.apply_multiturn_correction("whatever", "", "empty-convo", "")["applied"], false);
    assert_eq!(db.apply_multiturn_correction("   ", "", "c1", "")["applied"], false);
    assert_eq!(db.apply_multiturn_correction("x", "does-not-exist", "", "")["applied"], false);
}

#[test]
fn redact_session() {
    let (db, _dir) = mem_db();
    let t = turn("contact ada@example.com about order 123456", "c3", None);
    let id = t["id"].as_str().unwrap().to_string();
    db.log_session(&t);
    let res = db.redact_session(&id);
    assert_eq!(res["applied"], true);
    assert_eq!(res["changed"], true);
    let stored = db.get_turn(&id).unwrap();
    assert!(stored["transcript"].as_str().unwrap().contains("[redacted:email]"));
    assert!(!stored["transcript"].as_str().unwrap().contains("ada@example.com"));
    assert_eq!(stored["redacted"].as_i64(), Some(1));
    assert_eq!(db.search_sessions("ada@example.com", 20).len(), 0);
}

#[test]
fn redact_missing_is_honest() {
    let (db, _dir) = mem_db();
    assert_eq!(db.redact_session("nope")["applied"], false);
    assert_eq!(db.redact_session("")["applied"], false);
}

#[test]
fn delete_and_purge() {
    let (db, _dir) = mem_db();
    let a = turn("keep me", "keep", None);
    let b = turn("drop me", "drop", None);
    let a_id = a["id"].as_str().unwrap().to_string();
    let b_id = b["id"].as_str().unwrap().to_string();
    db.log_session(&a);
    db.log_session(&b);
    assert!(db.delete_session(&b_id));
    assert!(db.get_turn(&b_id).is_none());
    assert!(!db.delete_session(&b_id));
    assert_eq!(db.purge_transcripts("", None, false)["purged"].as_i64(), Some(0));
    assert!(db.get_turn(&a_id).is_some());

    db.log_session(&turn("x1", "tmp", None));
    db.log_session(&turn("x2", "tmp", None));
    assert_eq!(db.purge_transcripts("tmp", None, false)["purged"].as_i64(), Some(2));
    assert!(db.get_conversation_turns("tmp", 100).is_empty());
}

#[test]
fn retention_info_and_expiry() {
    let (db, _dir) = mem_db();
    let now = voice_store::now_epoch();
    db.log_session(&turn("old turn", "r", Some(now - 40.0 * 86400.0)));
    db.log_session(&turn("fresh turn", "r", Some(now)));
    let info = db.get_retention_info(Some(30.0));
    assert_eq!(info["retention_days"].as_f64(), Some(30.0));
    assert_eq!(info["total_turns"].as_i64(), Some(2));
    assert_eq!(info["expired_turns"].as_i64(), Some(1));
    assert_eq!(info["policy"], "explicit purge only — nothing auto-deletes on read");
    assert_eq!(db.get_retention_info(Some(30.0))["total_turns"].as_i64(), Some(2));
    let purged = db.purge_expired(Some(30.0));
    assert_eq!(purged["purged"].as_i64(), Some(1));
    let remaining = db.get_recent_sessions(10);
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0]["transcript"], "fresh turn");
}

// ---- Phase B privacy fixes ------------------------------------------------

#[test]
fn redact_also_scrubs_raw_transcript() {
    let (db, _dir) = mem_db();
    let id = uuid::Uuid::new_v4().to_string();
    // Both the refined and the raw transcript carry PII.
    db.log_session(&json!({
        "id": id,
        "transcript": "email ada@example.com now",
        "raw_transcript": "email ada@example.com now please",
        "conversation_id": "c-redact",
        "timestamp": voice_store::now_epoch(),
    }));
    let res = db.redact_session(&id);
    assert_eq!(res["applied"], true);
    let stored = db.get_turn(&id).unwrap();
    assert!(!stored["transcript"].as_str().unwrap().contains("ada@example.com"));
    assert!(
        !stored["raw_transcript"].as_str().unwrap().contains("ada@example.com"),
        "raw_transcript must be redacted too: {}",
        stored["raw_transcript"]
    );
    assert!(stored["raw_transcript"].as_str().unwrap().contains("[redacted:email]"));
}

#[test]
fn max_turns_enforced_on_insert() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = EchoScribeDb::open(dir.path().join("cap.db")).unwrap();
    db.set_retention_policy(30.0, 3); // cap of 3 turns per conversation
    let now = voice_store::now_epoch();
    for i in 0..6 {
        db.log_session(&turn(&format!("turn {i}"), "capped", Some(now + i as f64)));
    }
    let turns = db.get_conversation_turns("capped", 100);
    assert_eq!(turns.len(), 3, "only the newest 3 turns are kept");
    // The oldest (turn 0,1,2) were dropped; newest survive.
    let texts: Vec<&str> = turns.iter().map(|t| t["transcript"].as_str().unwrap()).collect();
    assert!(texts.contains(&"turn 5"));
    assert!(!texts.contains(&"turn 0"));
}
