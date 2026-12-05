//! Port of `test_transcript_memory.py` TestTranscriptMemoryHTTP, plus route
//! coverage for the dictionary/snippets/packs, static UI, 404/405/422 shapes,
//! and the local-only guarantee for transforms and notetaker.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use axum::routing::post;
use axum::Router;
use common::*;
use serde_json::{json, Value};
use voice_engines::Endpoints;
use voice_server::{build_state_with, router, StateOptions};

// ---------------------------------------------------------------- transcript memory

#[tokio::test]
async fn test_correct_rejects_non_correction_without_error() {
    let app = TestApp::new();
    let r = app.post_json("/api/history/correct", json!({"text": "notes from the meeting", "conversation_id": "http-c1"})).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["is_correction"], false);
}

#[tokio::test]
async fn test_correct_404_without_prior() {
    let app = TestApp::new();
    let r = app.post_json("/api/history/correct", json!({"text": "no, I meant hello", "conversation_id": sid("no-prior")})).await;
    assert_eq!(r.status, 404);
}

#[tokio::test]
async fn test_conversation_empty_id_returns_empty() {
    let app = TestApp::new();
    let r = app.get("/api/history/conversation?conversation_id=").await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json(), json!([]));
}

#[tokio::test]
async fn test_retention_endpoint_shape() {
    let app = TestApp::new();
    let r = app.get("/api/history/retention").await;
    assert_eq!(r.status, 200);
    let b = r.json();
    for key in ["retention_days", "max_turns", "total_turns", "expired_turns", "policy", "local_only"] {
        assert!(b.get(key).is_some(), "missing {key}");
    }
    assert_eq!(b["local_only"], true);
}

#[tokio::test]
async fn test_purge_fail_closed() {
    let app = TestApp::new();
    let r = app.post_json("/api/history/purge", json!({})).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["purged"], 0);
}

#[tokio::test]
async fn test_correction_redact_delete_roundtrip() {
    let app = TestApp::new();
    let conv = sid("conv");
    let turn_id = uuid::Uuid::new_v4().to_string();
    app.state.db.log_session(&json!({
        "id": turn_id, "transcript": "call me at 555-123-4567", "engine": "windows_local",
        "tone": "clean", "conversation_id": conv, "timestamp": voice_store::now_epoch(),
    }));
    let c = app.post_json("/api/history/correct", json!({"text": "no, I meant call me tomorrow", "conversation_id": conv})).await;
    assert_eq!(c.status, 200, "{}", c.text());
    assert_eq!(c.json()["is_correction"], true);
    assert_eq!(c.json()["prior_id"], turn_id.as_str());
    let turns = app.get(&format!("/api/history/conversation?conversation_id={conv}")).await.json();
    assert_eq!(turns.as_array().unwrap().len(), 2);
    let red = app.post_json("/api/history/redact", json!({"session_id": turn_id})).await;
    assert_eq!(red.status, 200);
    assert_eq!(red.json()["applied"], true);
    assert_eq!(app.post_json("/api/history/redact", json!({"session_id": "nope"})).await.status, 404);
    assert_eq!(app.delete(&format!("/api/history/session/{turn_id}")).await.status, 200);
    assert_eq!(app.delete(&format!("/api/history/session/{turn_id}")).await.status, 404);
    let purged = app.post_json("/api/history/purge", json!({"purge_all": true})).await.json();
    assert!(purged["purged"].as_i64().unwrap() >= 1);
}

// ---------------------------------------------------------------- dictionary, snippets, packs

#[tokio::test]
async fn test_dictionary_crud_and_etag() {
    let app = TestApp::new();
    let add = app.post_json("/api/dictionary", json!({"phrase": "kelvra bench", "replacement": "Kelvra Bench"})).await;
    assert_eq!(add.status, 200);
    assert_eq!(add.json(), json!({"success": true, "phrase": "kelvra bench", "replacement": "Kelvra Bench", "category": "code", "language": "default", "speaker_id": ""}));
    let all = app.get("/api/dictionary").await;
    assert_eq!(all.status, 200);
    let etag = all.header("etag").expect("ETag");
    let rev = all.json()["revision"].as_str().unwrap().to_string();
    assert_eq!(etag, format!("\"{rev}\""));
    assert_eq!(all.json()["words"]["kelvra bench"], "Kelvra Bench");
    let cached = app.get_with("/api/dictionary/entries", &[("if-none-match", &etag)]).await;
    assert_eq!(cached.status, 304);
    let bad = app.post_json("/api/dictionary", json!({"phrase": "  ", "replacement": "x"})).await;
    assert_eq!(bad.status, 400);
    let missing = app.post_json("/api/dictionary", json!({})).await;
    assert_eq!(missing.status, 422);
    assert_eq!(missing.json()["detail"].as_array().unwrap().len(), 2, "pydantic reports every missing field");
    assert_eq!(app.delete("/api/dictionary/kelvra%20bench").await.status, 200);
    let gone = app.delete("/api/dictionary/kelvra%20bench").await;
    assert_eq!(gone.status, 404);
    assert_eq!(gone.json()["detail"], "Phrase 'kelvra bench' not found in dictionary.");
}

#[tokio::test]
async fn test_snippets_first_registration_semantics() {
    let app = TestApp::with_real_data();
    let all = app.get("/api/snippets").await.json();
    assert!(all.get("!sign").is_some(), "GET returns the bare map");
    let add = app.post_json("/api/snippets", json!({"trigger": "addr", "expansion": "1 Main St"})).await;
    assert_eq!(add.status, 200);
    assert_eq!(add.json(), json!({"success": true, "trigger": "addr", "expansion": "1 Main St"}));
    assert_eq!(app.get("/api/snippets").await.json()["!addr"], "1 Main St");
    assert_eq!(app.delete("/api/snippets/!addr").await.status, 200);
    let gone = app.delete("/api/snippets/!addr").await;
    assert_eq!(gone.status, 404);
    assert_eq!(gone.json()["detail"], "Snippet '!addr' not found.");
    let old_shape = app.post_json("/api/snippets", json!({"cue": "x", "content": "y"})).await;
    assert_eq!(old_shape.status, 422, "the shadowed {{cue, content}} model is not reachable");
    let path_cue = app.delete("/api/snippets/a/b").await;
    assert_eq!(path_cue.status, 404);
    assert_eq!(path_cue.json()["detail"], "Snippet cue not found");
}

#[tokio::test]
async fn test_packs_list_install_uninstall() {
    let app = TestApp::new();
    let packs = app.get("/api/dictionary/packs").await.json();
    let names: Vec<&str> = packs["packs"].as_array().unwrap().iter().map(|p| p["name"].as_str().unwrap_or("")).collect();
    assert!(names.contains(&"code"), "{names:?}");
    assert_eq!(app.get("/api/dictionary/packs/code").await.status, 200);
    assert_eq!(app.get("/api/dictionary/packs/nope").await.status, 404);
    assert_eq!(app.get("/api/dictionary/packs/BAD!").await.status, 400);
    assert_eq!(app.post("/api/dictionary/packs/code/enable").await.status, 400);
    let inst = app.post("/api/dictionary/packs/code/install").await;
    assert_eq!(inst.status, 200, "{}", inst.text());
    assert_eq!(inst.json()["mode"], "direct");
    let review = app.post_json("/api/dictionary/packs/medical/install", json!({"review": true})).await;
    assert_eq!(review.json()["mode"], "review");
    assert!(!app.get("/api/dictionary/suggestions").await.json().as_array().unwrap().is_empty());
    assert_eq!(app.post("/api/dictionary/packs/code/disable").await.status, 200);
    let un = app.post("/api/dictionary/packs/code/uninstall").await;
    assert_eq!(un.status, 200);
    assert_eq!(un.json()["action"], "uninstalled");
    assert_eq!(app.post_json("/api/dictionary/suggestions/accept", json!({"phrase": "zzz-not-there"})).await.status, 404);
}

// ---------------------------------------------------------------- engines and config

#[tokio::test]
async fn test_engines_listing_and_local_only_toggle() {
    let app = TestApp::new();
    let e = app.get("/api/transcription/engines").await.json();
    for key in ["active_engine_id", "preference", "active_engine_name", "system_default", "engines"] {
        assert!(e.get(key).is_some(), "missing {key}");
    }
    assert_eq!(e["engines"].as_array().unwrap().len(), 5);
    let off = app.post_json("/api/config/local-only", json!({"enabled": false})).await.json();
    assert_eq!(off, json!({"success": true, "local_only_mode": false, "network_egress_guarantee": "Cloud allowed"}));
    let on = app.post_json("/api/config/local-only", json!({})).await.json();
    assert_eq!(on["local_only_mode"], true);
    let sel = app.post_json("/api/transcription/engine/select", json!({"engine_id": "windows_local"})).await.json();
    assert_eq!(sel["active_engine_id"], "windows_local");
    let gs = app.get("/api/transcription/groq/status").await.json();
    assert_eq!(gs["model"], "whisper-large-v3-turbo");
    let usage = app.get("/api/transcription/groq/usage?days=3").await;
    assert_eq!(usage.status, 200);
    let langs = app.get("/api/transcription/sarvam/languages").await.json();
    assert!(langs["languages"].as_array().unwrap().len() >= 10);
    let sk = app.post_json("/api/transcription/sarvam/key", json!({"api_key": "sk_test_presence_only_123456"})).await.json();
    assert_eq!(sk["success"], true);
    assert!(!sk["masked_key"].as_str().unwrap().contains("presence_only"));
    assert_eq!(app.post("/api/transcription/sarvam/validate").await.json()["valid"], true);
    assert_eq!(app.delete("/api/transcription/sarvam/key").await.json()["success"], true);
    assert_eq!(app.post("/api/tts/sarvam/validate").await.json()["valid"], false);
}

#[tokio::test]
async fn test_tts_status_voices_select() {
    let app = TestApp::new();
    let st = app.get("/api/tts/status").await.json();
    for key in ["preferred_engine", "effective_engine", "fallback_active", "piper", "deepgram", "sarvam"] {
        assert!(st.get(key).is_some(), "missing {key}");
    }
    let voices = app.get("/api/tts/voices").await.json();
    assert!(voices["piper"]["voices"].is_array());
    assert_eq!(app.post_json("/api/tts/engine/select", json!({"engine": "nope"})).await.status, 400);
    assert_eq!(app.post_json("/api/tts/engine/select", json!({"engine": "piper"})).await.json()["preferred_engine"], "piper");
    let dl = app.get("/api/tts/piper/download/status?voice_id=en_US-lessac-medium").await;
    assert_eq!(dl.status, 200);
    assert_eq!(app.get("/api/tts/piper/download/status").await.status, 422);
}

// ---------------------------------------------------------------- flow, bridge, misc

#[tokio::test]
async fn test_flow_command_profiles_and_bridge() {
    let app = TestApp::new();
    let f = app.post_json("/api/flow/correct", json!({"text": "um, I I want to to deploy"})).await.json();
    assert_eq!(f["corrected"], "I want to deploy.");
    assert_eq!(f["strength"], "full");
    let c = app.post_json("/api/command/apply", json!({"selected_text": "apples, bananas, oranges", "instruction": "format as a bulleted list"})).await.json();
    assert_eq!(c["success"], true);
    assert!(app.get("/api/app-profiles").await.json()["profiles"]["code"]["apps"].is_array());
    let b = app.post_json("/api/bridge/dispatch", json!({"transcript": "ship it"})).await.json();
    assert_eq!(b["success"], false);
    assert_eq!(b["dispatched"], false);
    assert!(b["error"].as_str().unwrap().starts_with(&format!("Could not reach CLI-Workflow at {DEAD_URL}")));
}

#[tokio::test]
async fn test_notes_and_style() {
    let app = TestApp::new();
    let list = app.get("/api/notetaker/notes").await.json();
    assert!(list["notes"].is_array());
    let saved = app.post_json("/api/notetaker/notes", json!({"title": "T", "summary": "S"})).await.json();
    assert_eq!(saved["success"], true);
    let id = saved["note"]["id"].as_str().unwrap().to_string();
    assert_eq!(saved["note"]["points"], json!([]));
    assert_eq!(app.delete(&format!("/api/notetaker/notes/{id}")).await.status, 200);
    assert_eq!(app.delete(&format!("/api/notetaker/notes/{id}")).await.status, 404);
    let style = app.get("/api/style/settings").await.json();
    assert!(style.is_object());
    let upd = app.post_json("/api/style/settings", json!({"active_tone": "formal", "unknown_key": 1})).await.json();
    assert_eq!(upd["active_tone"], "formal");
    assert!(upd.get("unknown_key").is_none());
}

#[tokio::test]
async fn test_static_index_docs_and_error_shapes() {
    let app = TestApp::new();
    let idx = app.get("/").await;
    assert_eq!(idx.status, 200);
    assert!(idx.header("content-type").unwrap().starts_with("text/html"));
    assert!(idx.text().to_lowercase().contains("<html"));
    let css = app.get("/static/css/styles.css").await;
    assert_eq!(css.status, 200);
    assert!(css.header("content-type").unwrap().contains("css"));
    let nf = app.get("/api/does-not-exist").await;
    assert_eq!(nf.status, 404);
    assert_eq!(nf.json(), json!({"detail": "Not Found"}));
    let mna = app.delete("/api/status").await;
    assert_eq!(mna.status, 405);
    assert_eq!(mna.json(), json!({"detail": "Method Not Allowed"}));
    let bad_json = app
        .send(
            axum::http::Request::builder()
                .method("POST")
                .uri("/api/flow/correct")
                .header("content-type", "application/json")
                .body(axum::body::Body::from("{not json"))
                .unwrap(),
        )
        .await;
    assert_eq!(bad_json.status, 422);
    assert_eq!(bad_json.json()["detail"][0]["type"], "json_invalid");
    let wrong_type = app.post_json("/api/flow/correct", json!({"text": 5})).await;
    assert_eq!(wrong_type.status, 422);
    assert_eq!(wrong_type.json()["detail"][0]["type"], "string_type");
    assert_eq!(wrong_type.json()["detail"][0]["loc"], json!(["body", "text"]));
    let docs = app.get("/openapi.json").await.json();
    assert!(docs["paths"].get("/api/transcribe").is_some());
    let cors = app.get_with("/api/status", &[("origin", "http://example.test")]).await;
    assert!(cors.header("access-control-allow-origin").is_some());
}

// ---------------------------------------------------------------- local-only: transforms + notetaker stay offline

async fn groq_stub() -> (String, Arc<AtomicUsize>) {
    let hits = Arc::new(AtomicUsize::new(0));
    let h = hits.clone();
    let app = Router::new().route(
        "/chat",
        post(move || {
            let h = h.clone();
            async move {
                h.fetch_add(1, Ordering::SeqCst);
                axum::Json(json!({"choices": [{"message": {"content": "{\"title\": \"LLM title\", \"summary\": \"LLM summary\"}"}}]}))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}/chat"), hits)
}

#[tokio::test]
async fn test_local_only_transforms_and_notetaker_make_no_network_call() {
    let (url, hits) = groq_stub().await;
    let dir = tempfile::tempdir().unwrap();
    let cfg = test_config(dir.path());
    let state = build_state_with(
        cfg,
        StateOptions {
            endpoints: Endpoints::all_at(DEAD_URL),
            local_backend: None,
            native_microphone: false,
            groq_chat_url: Some(url),
        },
    )
    .unwrap();
    state.vault.set_key("groq", "gsk_test_fake_key_for_stub_only");
    let app = TestApp { dir, state: state.clone(), app: router(state.clone()) };
    assert!(state.transcriber.local_only());

    let t = app.post_json("/api/transforms/apply", json!({"text": "um so we need to deploy the server today", "transform": "concise"})).await;
    assert_eq!(t.status, 200);
    assert_eq!(t.json()["transform_type"], "concise");
    let n = app.post_json("/api/notetaker/summarize", json!({"transcript": "We will deploy tomorrow. The team agreed on the plan."})).await;
    assert_eq!(n.status, 200);
    assert_ne!(n.json()["title"], "LLM title");
    assert_eq!(hits.load(Ordering::SeqCst), 0, "local-only must not reach Groq");

    // With local-only off the same routes use the (stubbed) cloud path.
    app.post_json("/api/config/local-only", json!({"enabled": false})).await;
    let n2 = app.post_json("/api/notetaker/summarize", json!({"transcript": "We will deploy tomorrow."})).await.json();
    assert_eq!(n2["title"], "LLM title");
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    let _ = Value::Null;
}
