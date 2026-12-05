//! Port of the HTTP classes of `test_partials_stream.py` (TestPartialsStreamAPI),
//! `test_streaming_st_part1_transport.py` (TestST1API),
//! `test_streaming_st_part4_gating.py` (TestST4API) and
//! `test_streaming_st_part5_metrics.py` (TestST5API).

mod common;

use common::*;
use serde_json::Value;

async fn chunk(app: &TestApp, sid: &str) -> Resp {
    app.post_bytes(&format!("/api/transcribe/chunk?session={sid}"), window_pcm()).await
}

// ---------------------------------------------------------------- TestPartialsStreamAPI

#[tokio::test]
async fn test_chunk_partials_then_final_in_order() {
    let app = TestApp::new();
    let sid = sid("p17");
    let r1 = chunk(&app, &sid).await;
    assert_eq!(r1.status, 200, "{}", r1.text());
    let j1 = r1.json();
    assert_eq!(j1["session"], sid.as_str());
    assert_eq!(j1["events"].as_array().unwrap().len(), 1);
    assert_eq!(j1["events"][0]["seq"], 1);

    let r2 = chunk(&app, &sid).await;
    assert_eq!(r2.json()["events"][0]["seq"], 2);

    let fin = app.post(&format!("/api/transcribe/finalize?session={sid}")).await;
    assert_eq!(fin.status, 200, "{}", fin.text());
    let final_ev = fin.json()["final"].clone();
    assert_eq!(final_ev["type"], "final");
    assert_eq!(final_ev["seq"], 3);

    let poll = app.get(&format!("/api/transcribe/partials?session={sid}&since=0")).await;
    assert_eq!(poll.status, 200);
    let pj = poll.json();
    let kinds: Vec<&str> = pj["events"].as_array().unwrap().iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["partial", "partial", "final"]);
    let seqs: Vec<i64> = pj["events"].as_array().unwrap().iter().map(|e| e["seq"].as_i64().unwrap()).collect();
    assert_eq!(seqs, [1, 2, 3]);
    assert_eq!(pj["reconciled"]["is_final"], true);
    assert_eq!(pj["reconciled"]["text"], final_ev["text"]);
    assert_eq!(pj["closed"], true);
}

#[tokio::test]
async fn test_sse_body_emits_partials_then_final() {
    let app = TestApp::new();
    let sid = sid("p17");
    chunk(&app, &sid).await;
    chunk(&app, &sid).await;
    app.post(&format!("/api/transcribe/finalize?session={sid}")).await;
    let resp = app.get(&format!("/api/transcribe/stream?session={sid}")).await;
    assert_eq!(resp.status, 200);
    assert!(resp.header("content-type").unwrap().contains("text/event-stream"));
    assert_eq!(resp.header("cache-control").as_deref(), Some("no-cache"));
    assert_eq!(resp.header("x-accel-buffering").as_deref(), Some("no"));
    let body = resp.text();
    assert!(body.starts_with("retry: 3000\n\n"));
    let events = parse_sse(&body);
    let got: Vec<(String, i64)> =
        events.iter().map(|e| (e["type"].as_str().unwrap().to_string(), e["seq"].as_i64().unwrap())).collect();
    assert_eq!(got, [("partial".to_string(), 1), ("partial".to_string(), 2), ("final".to_string(), 3)]);
    for e in &events {
        assert!(e.get("text").is_some());
        assert_eq!(e["session"], sid.as_str());
    }
}

#[tokio::test]
async fn test_engine_fallback_keeps_seq_monotonic() {
    let app = TestApp::new();
    let sid = sid("p17");
    chunk(&app, &sid).await;
    app.state.transcriber.select_engine("model_api");
    let mid = chunk(&app, &sid).await;
    assert_eq!(mid.json()["events"], Value::Array(vec![]));
    app.state.transcriber.select_engine("windows_local");
    let after = chunk(&app, &sid).await;
    assert_eq!(after.json()["events"][0]["seq"], 2);
    app.post(&format!("/api/transcribe/finalize?session={sid}")).await;
    let poll = app.get(&format!("/api/transcribe/partials?session={sid}&since=0")).await.json();
    let seqs: Vec<i64> = poll["events"].as_array().unwrap().iter().map(|e| e["seq"].as_i64().unwrap()).collect();
    assert_eq!(seqs, [1, 2, 3]);
}

#[tokio::test]
async fn test_finalize_idempotent_and_chunk_after_final_gone() {
    let app = TestApp::new();
    let sid = sid("p17");
    chunk(&app, &sid).await;
    let f1 = app.post(&format!("/api/transcribe/finalize?session={sid}")).await.json()["final"].clone();
    let f2 = app.post(&format!("/api/transcribe/finalize?session={sid}")).await.json()["final"].clone();
    assert_eq!(f1, f2);
    let r = chunk(&app, &sid).await;
    assert_eq!(r.status, 410);
}

#[tokio::test]
async fn test_chunk_validation() {
    let app = TestApp::new();
    let sid = sid("p17");
    let r = app.post_bytes(&format!("/api/transcribe/chunk?session={sid}"), Vec::new()).await;
    assert_eq!(r.status, 400);
    let r2 = app.post("/api/transcribe/finalize").await;
    assert_eq!(r2.status, 400);
    assert_eq!(r2.json()["detail"], "Query param 'session' is required.");
    let big = app.post_bytes(&format!("/api/transcribe/chunk?session={sid}"), vec![0u8; 5 * 1024 * 1024 + 2]).await;
    assert_eq!(big.status, 413);
}

// ---------------------------------------------------------------- TestST1API

#[tokio::test]
async fn test_partials_and_finalize_carry_metrics() {
    let app = TestApp::new();
    let sid = sid("st1");
    let r = chunk(&app, &sid).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let poll = app.get(&format!("/api/transcribe/partials?session={sid}&since=0")).await.json();
    assert!(poll["metrics"]["partials"].as_i64().unwrap() >= 1);
    let fin = app.post(&format!("/api/transcribe/finalize?session={sid}")).await.json();
    assert!(!fin["metrics"]["latency_to_first_partial_ms"].is_null());
    assert_eq!(fin["final"]["confirmed"], fin["final"]["text"]);
    assert_eq!(fin["final"]["tentative"], "");
}

#[tokio::test]
async fn test_sse_event_carries_split() {
    let app = TestApp::new();
    let sid = sid("st1");
    chunk(&app, &sid).await;
    app.post(&format!("/api/transcribe/finalize?session={sid}")).await;
    let body = app.get(&format!("/api/transcribe/stream?session={sid}")).await.text();
    assert!(body.contains("confirmed"));
    assert!(body.contains("tentative"));
}

// ---------------------------------------------------------------- TestST4API

#[tokio::test]
async fn test_submit_refused_until_finalized() {
    let app = TestApp::new();
    let sid = sid("st4");
    app.state.hub.get_or_create(&sid);
    app.state.hub.publish_partial(&sid, "hello wor", "e", Some(""), Some("hello wor"));
    let resp = app.post(&format!("/api/transcribe/submit?session={sid}")).await;
    assert_eq!(resp.status, 409);
    assert!(resp.json()["detail"].as_str().unwrap().to_lowercase().contains("tentative"));
    let got = app.get(&format!("/api/transcribe/final?session={sid}")).await.json();
    assert_eq!(got["ready"], false);
    assert!(got["final_text"].is_null());
}

#[tokio::test]
async fn test_submit_after_finalize_returns_confirmed_final() {
    let app = TestApp::new();
    let sid = sid("st4");
    chunk(&app, &sid).await;
    let fin = app.post(&format!("/api/transcribe/finalize?session={sid}")).await.json();
    let expected = fin["final"]["text"].clone();
    let got = app.get(&format!("/api/transcribe/final?session={sid}")).await.json();
    assert_eq!(got["ready"], true);
    assert_eq!(got["final_text"], expected);
    let resp = app.post(&format!("/api/transcribe/submit?session={sid}")).await;
    assert_eq!(resp.status, 200, "{}", resp.text());
    assert_eq!(resp.json()["submitted"], expected);
}

#[tokio::test]
async fn test_tentative_tail_never_submitted() {
    let app = TestApp::new();
    let sid = sid("st4");
    app.state.hub.get_or_create(&sid);
    app.state.hub.publish_partial(&sid, "hello wor", "e", Some("hello"), Some("wor"));
    app.state.hub.publish_final(&sid, "hello world", "e");
    let resp = app.post(&format!("/api/transcribe/submit?session={sid}")).await.json();
    assert_eq!(resp["submitted"], "hello world");
}

#[tokio::test]
async fn test_required_session_query_is_422() {
    let app = TestApp::new();
    let r = app.post("/api/transcribe/submit").await;
    assert_eq!(r.status, 422);
    let d = r.json()["detail"].clone();
    assert_eq!(d[0]["type"], "missing");
    assert_eq!(d[0]["loc"], serde_json::json!(["query", "session"]));
    let r2 = app.get("/api/transcribe/partials?session=x&since=abc").await;
    assert_eq!(r2.status, 422);
    assert_eq!(r2.json()["detail"][0]["type"], "int_parsing");
}

// ---------------------------------------------------------------- TestST5API

#[tokio::test]
async fn test_metrics_endpoint_session_and_aggregate() {
    let app = TestApp::new();
    let sid = sid("st5");
    chunk(&app, &sid).await;
    let one = app.get(&format!("/api/transcribe/metrics?session={sid}")).await.json();
    assert_eq!(one["session"], sid.as_str());
    assert!(one.get("latency_to_first_partial_ms").is_some());
    assert!(one.get("revision_rate").is_some());
    let agg = app.get("/api/transcribe/metrics").await.json();
    assert!(agg.get("totals").is_some());
    assert!(agg.get("by_engine").is_some());
    let sids: Vec<&str> = agg["sessions"].as_array().unwrap().iter().map(|r| r["session"].as_str().unwrap()).collect();
    assert!(sids.contains(&sid.as_str()));
}

// ---------------------------------------------------------------- local-only streaming guard

#[tokio::test]
async fn test_local_only_streaming_never_feeds_cloud_engine() {
    let app = TestApp::new();
    assert!(app.state.transcriber.local_only());
    app.state.transcriber.select_engine("groq_whisper");
    let sid = sid("air");
    let r = chunk(&app, &sid).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["events"], Value::Array(vec![]));
    let fin = app.post(&format!("/api/transcribe/finalize?session={sid}")).await.json();
    assert_eq!(fin["final"]["text"], "");
}
