//! Phase A streaming contract: `/ws/transcribe` per-socket sessions,
//! partial frames with confirmed/tentative/seq, FINISH/CANCEL/ERROR, the
//! local-only guard with zero egress, Groq re-decode over the socket, and
//! native-capture streaming through `/api/dictate/start?session=`.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::Multipart;
use axum::routing::post;
use axum::{Json, Router};
use common::*;
use futures_util::{SinkExt, StreamExt};
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio_tungstenite::tungstenite::Message;
use voice_engines::transcription::local_backends::LocalBackendKind;
use voice_engines::transcription::LocalAsrBackend;
use voice_engines::Endpoints;
use voice_server::{build_state_with, router, StateOptions};

type Ws = tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

/// Reports the decoded length, so a final proves which audio it covered.
struct LengthBackend;

impl LocalAsrBackend for LengthBackend {
    fn name(&self) -> String {
        "length".into()
    }
    fn kind(&self) -> LocalBackendKind {
        LocalBackendKind::Other
    }
    fn transcribe(&self, samples_16k: &[f32]) -> anyhow::Result<String> {
        Ok(format!("hello world n{}", samples_16k.len()))
    }
}

fn app_with(backend: Arc<dyn LocalAsrBackend>, endpoints: Endpoints) -> TestApp {
    let dir = tempfile::tempdir().unwrap();
    let cfg = test_config(dir.path());
    let opts = StateOptions {
        endpoints,
        local_backend: Some(backend),
        native_microphone: false,
        groq_chat_url: Some(format!("{DEAD_URL}/groq/chat")),
    };
    let state = build_state_with(cfg, opts).unwrap();
    state.transcriber.select_engine("windows_local");
    let app = router(state.clone());
    TestApp { dir, state, app }
}

async fn serve(app: &TestApp) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = app.app.clone();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    format!("{addr}")
}

async fn connect(addr: &str, query: &str) -> Ws {
    tokio_tungstenite::connect_async(format!("ws://{addr}/ws/transcribe{query}")).await.unwrap().0
}

async fn next_json(ws: &mut Ws) -> Value {
    loop {
        let msg = tokio::time::timeout(Duration::from_secs(10), ws.next()).await.expect("frame in time").unwrap().unwrap();
        match msg {
            Message::Text(t) => return serde_json::from_str(&t).unwrap(),
            Message::Ping(_) | Message::Pong(_) => continue,
            other => panic!("unexpected {other:?}"),
        }
    }
}

/// Next frame that is not an empty ack.
async fn next_event(ws: &mut Ws) -> Value {
    loop {
        let v = next_json(ws).await;
        if v["ack"] == true {
            continue;
        }
        return v;
    }
}

async fn no_frame_within(ws: &mut Ws, ms: u64) -> bool {
    tokio::time::timeout(Duration::from_millis(ms), ws.next()).await.is_err()
}

async fn send_text(ws: &mut Ws, v: Value) {
    ws.send(Message::Text(v.to_string())).await.unwrap();
}

#[tokio::test]
async fn ws_without_session_streams_split_partials_with_monotonic_seq() {
    let app = TestApp::new();
    let addr = serve(&app).await;
    let mut ws = connect(&addr, "").await;
    let ready = next_json(&mut ws).await;
    assert_eq!(ready["type"], "STREAM_READY");
    let sid = ready["session"].as_str().unwrap().to_string();
    assert!(!sid.is_empty());
    assert_eq!(ready["streaming"], true);
    assert_eq!(ready["engine_id"], "windows_local");

    let mut seqs = Vec::new();
    let mut frames = Vec::new();
    for i in 1..=2u64 {
        ws.send(Message::Binary(window_pcm())).await.unwrap();
        let p = next_event(&mut ws).await;
        assert_eq!(p["type"], "PARTIAL_TRANSCRIPT", "{p}");
        assert_eq!(p["session"], sid.as_str());
        assert_eq!(p["chunk_index"], i);
        assert_eq!(p["is_final"], false);
        for k in ["text", "confirmed", "tentative", "seq"] {
            assert!(p.get(k).is_some(), "missing {k}");
        }
        seqs.push(p["seq"].as_i64().unwrap());
        frames.push(p);
    }
    assert_eq!(seqs, [1, 2]);
    assert_eq!(frames[0]["confirmed"], "");
    assert_eq!(frames[0]["tentative"], "hello world");
    assert_eq!(frames[1]["confirmed"], "hello");
    assert_eq!(frames[1]["tentative"], "world");
    // Same split again: no new text, no frame.
    ws.send(Message::Binary(window_pcm())).await.unwrap();
    assert!(no_frame_within(&mut ws, 400).await, "unchanged text must not be re-sent");
    // The hub saw the same events (SSE viewers get live text).
    let hub: Vec<i64> = app.state.hub.events_since(&sid, 0).iter().map(|e| e.seq).collect();
    assert_eq!(hub, [1, 2]);
}

#[tokio::test]
async fn ws_finish_uses_session_final_and_socket_serves_a_second_utterance() {
    let app = app_with(Arc::new(LengthBackend), Endpoints::all_at(DEAD_URL));
    let addr = serve(&app).await;
    let mut ws = connect(&addr, "?session=reuse-1").await;
    let ready = next_json(&mut ws).await;
    assert_eq!(ready["session"], "reuse-1");

    ws.send(Message::Binary(window_pcm())).await.unwrap();
    ws.send(Message::Binary(window_pcm())).await.unwrap();
    send_text(&mut ws, json!({"action": "FINISH", "tone": "clean"})).await;
    let mut fin = next_event(&mut ws).await;
    while fin["type"] == "PARTIAL_TRANSCRIPT" {
        fin = next_event(&mut ws).await;
    }
    assert_eq!(fin["type"], "FINAL_TRANSCRIPT", "{fin}");
    assert_eq!(fin["session"], "reuse-1");
    let p = &fin["payload"];
    assert_eq!(p["session"], "reuse-1");
    // Final decode covered the whole utterance: 2 x 48000 bytes = 48000 samples.
    assert_eq!(p["raw_transcript"], "hello world n48000");
    for key in ["transcript", "replacements", "tone", "engine", "language_code", "speaker_id", "timings", "timestamp"] {
        assert!(p.get(key).is_some(), "missing {key}");
    }
    let next = p["next_session"].as_str().unwrap().to_string();
    assert_ne!(next, "reuse-1");
    assert!(no_frame_within(&mut ws, 300).await, "exactly one final per FINISH");
    assert_eq!(app.state.hub.last_final("reuse-1").unwrap().text, p["transcript"].as_str().unwrap());

    // Second utterance on the same socket, fresh session and seq.
    ws.send(Message::Binary(window_pcm())).await.unwrap();
    let p2 = next_event(&mut ws).await;
    assert_eq!(p2["type"], "PARTIAL_TRANSCRIPT");
    assert_eq!(p2["session"], next.as_str());
    assert_eq!(p2["seq"], 1);
    assert_eq!(p2["chunk_index"], 1);
    send_text(&mut ws, json!({"action": "FINISH"})).await;
    let fin2 = next_event(&mut ws).await;
    assert_eq!(fin2["type"], "FINAL_TRANSCRIPT");
    assert_eq!(fin2["payload"]["session"], next.as_str());
    assert_eq!(fin2["payload"]["raw_transcript"], "hello world n24000");
    assert_eq!(app.state.history_snapshot().len(), 2);
}

#[tokio::test]
async fn ws_cancel_discards_without_history() {
    let app = TestApp::new();
    let addr = serve(&app).await;
    let mut ws = connect(&addr, "").await;
    let sid = next_json(&mut ws).await["session"].as_str().unwrap().to_string();
    ws.send(Message::Binary(window_pcm())).await.unwrap();
    assert_eq!(next_event(&mut ws).await["type"], "PARTIAL_TRANSCRIPT");
    send_text(&mut ws, json!({"action": "CANCEL"})).await;
    let c = next_event(&mut ws).await;
    assert_eq!(c["type"], "CANCELLED");
    assert_eq!(c["session"], sid.as_str());
    let next = c["next_session"].as_str().unwrap().to_string();
    assert!(app.state.history_snapshot().is_empty());
    assert_eq!(app.state.hub.last_final(&sid).unwrap().text, "");
    // The socket keeps working on the next session.
    ws.send(Message::Binary(window_pcm())).await.unwrap();
    let p = next_event(&mut ws).await;
    assert_eq!(p["session"], next.as_str());
    assert_eq!(p["seq"], 1);
}

#[tokio::test]
async fn ws_malformed_json_gets_error_and_socket_stays_open() {
    let app = TestApp::new();
    let addr = serve(&app).await;
    let mut ws = connect(&addr, "").await;
    next_json(&mut ws).await;
    ws.send(Message::Text("{not json".into())).await.unwrap();
    let e = next_json(&mut ws).await;
    assert_eq!(e["type"], "ERROR");
    assert_eq!(e["error"], "bad_json");
    assert!(e["detail"].as_str().unwrap().contains("Malformed"));
    ws.send(Message::Binary(window_pcm())).await.unwrap();
    assert_eq!(next_event(&mut ws).await["type"], "PARTIAL_TRANSCRIPT");
}

#[tokio::test]
async fn ws_reports_missing_local_model() {
    let app = TestApp::build(None, false);
    let addr = serve(&app).await;
    let mut ws = connect(&addr, "").await;
    let ready = next_json(&mut ws).await;
    assert_eq!(ready["streaming"], false);
    let e = next_json(&mut ws).await;
    assert_eq!(e["type"], "ERROR");
    assert_eq!(e["error"], "engine_unavailable");
    assert!(e["detail"].as_str().unwrap().contains("No local speech model"));
    send_text(&mut ws, json!({"action": "FINISH"})).await;
    let fin = next_event(&mut ws).await;
    assert_eq!(fin["type"], "FINAL_TRANSCRIPT");
    assert_eq!(fin["payload"]["transcript"], "");
    // Same error is not repeated for the next utterance.
    assert!(no_frame_within(&mut ws, 300).await);
}

// ---------------------------------------------------------------- cloud engines

#[derive(Default)]
struct GroqCalls {
    files: Mutex<Vec<Vec<u8>>>,
}

async fn groq_mock() -> (String, Arc<GroqCalls>, Arc<AtomicUsize>) {
    let calls = Arc::new(GroqCalls::default());
    let hits = Arc::new(AtomicUsize::new(0));
    let (c2, h2) = (calls.clone(), hits.clone());
    let router = Router::new().route(
        "/groq/openai/v1/audio/transcriptions",
        post(move |mut mp: Multipart| {
            let (c, h) = (c2.clone(), h2.clone());
            async move {
                h.fetch_add(1, Ordering::SeqCst);
                while let Ok(Some(field)) = mp.next_field().await {
                    if field.name() == Some("file") {
                        let bytes = field.bytes().await.unwrap_or_default().to_vec();
                        c.files.lock().push(bytes);
                    }
                }
                Json(json!({"text": "hello groq stream", "duration": 1.0}))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (base, calls, hits)
}

fn tone(frames: usize) -> Vec<Vec<u8>> {
    (0..frames)
        .map(|f| {
            (0..1600)
                .flat_map(|i| {
                    let t = (f * 1600 + i) as f64 / 16_000.0;
                    (((2.0 * std::f64::consts::PI * 300.0 * t).sin() * 9000.0) as i16).to_le_bytes()
                })
                .collect()
        })
        .collect()
}

#[tokio::test]
async fn ws_local_only_blocks_cloud_engine_with_zero_egress() {
    let (base, _calls, hits) = groq_mock().await;
    let app = app_with(Arc::new(ScriptedBackend("hello world".into())), Endpoints::all_at(&base));
    app.state.vault.set_key("groq", "gsk_mock_test_key_0000");
    assert!(app.state.transcriber.local_only());
    app.state.transcriber.select_engine("groq_whisper");
    let addr = serve(&app).await;
    let mut ws = connect(&addr, "").await;
    let ready = next_json(&mut ws).await;
    assert_eq!(ready["streaming"], false);
    let e = next_json(&mut ws).await;
    assert_eq!(e["type"], "ERROR");
    assert_eq!(e["error"], "local_only");
    for f in tone(12) {
        ws.send(Message::Binary(f)).await.unwrap();
    }
    send_text(&mut ws, json!({"action": "FINISH"})).await;
    let fin = next_event(&mut ws).await;
    assert_eq!(fin["type"], "FINAL_TRANSCRIPT");
    assert_eq!(fin["payload"]["transcript"], "");
    // ERROR for local-only is sent once per socket, not again for the next utterance.
    assert!(no_frame_within(&mut ws, 300).await);
    assert_eq!(hits.load(Ordering::SeqCst), 0, "no audio may leave the machine");
}

#[tokio::test]
async fn ws_groq_redecode_partials_and_wav_final_when_cloud_allowed() {
    let (base, calls, hits) = groq_mock().await;
    let app = app_with(Arc::new(ScriptedBackend("hello world".into())), Endpoints::all_at(&base));
    app.state.vault.set_key("groq", "gsk_mock_test_key_0000");
    app.state.transcriber.set_local_only(false);
    app.state.registry.parts.groq_whisper.set_redecode_interval(Duration::from_millis(250));
    app.state.transcriber.select_engine("groq_whisper");
    let addr = serve(&app).await;
    let mut ws = connect(&addr, "").await;
    let ready = next_json(&mut ws).await;
    assert_eq!(ready["streaming_type"], "redecode");
    let mut partial = None;
    for f in tone(15) {
        ws.send(Message::Binary(f)).await.unwrap();
        tokio::time::sleep(Duration::from_millis(60)).await;
    }
    for _ in 0..20 {
        match tokio::time::timeout(Duration::from_millis(300), ws.next()).await {
            Ok(Some(Ok(Message::Text(t)))) => {
                let v: Value = serde_json::from_str(&t).unwrap();
                if v["type"] == "PARTIAL_TRANSCRIPT" && v["ack"] != true {
                    partial = Some(v);
                    break;
                }
            }
            _ => continue,
        }
    }
    let partial = partial.expect("a re-decode partial");
    assert_eq!(partial["text"], "hello groq stream");
    send_text(&mut ws, json!({"action": "FINISH"})).await;
    let mut fin = next_event(&mut ws).await;
    while fin["type"] == "PARTIAL_TRANSCRIPT" {
        fin = next_event(&mut ws).await;
    }
    assert_eq!(fin["type"], "FINAL_TRANSCRIPT");
    assert_eq!(fin["payload"]["raw_transcript"], "hello groq stream");
    assert_eq!(fin["payload"]["streaming_type"], "redecode");
    let files = calls.files.lock();
    assert!(hits.load(Ordering::SeqCst) >= 2);
    for f in files.iter() {
        assert!(f.starts_with(b"RIFF") && &f[8..12] == b"WAVE", "uploads must be WAV");
    }
    assert!(files.iter().any(|f| f.len() == 44 + 15 * 3200), "final covers the whole utterance");
}

// ---------------------------------------------------------------- concurrency

#[tokio::test]
async fn concurrent_sockets_have_private_engine_state() {
    let app = app_with(Arc::new(LengthBackend), Endpoints::all_at(DEAD_URL));
    let addr = serve(&app).await;
    let mut a = connect(&addr, "").await;
    let mut b = connect(&addr, "").await;
    next_json(&mut a).await;
    next_json(&mut b).await;
    a.send(Message::Binary(window_pcm())).await.unwrap();
    a.send(Message::Binary(window_pcm())).await.unwrap();
    b.send(Message::Binary(window_pcm())).await.unwrap();
    send_text(&mut a, json!({"action": "FINISH"})).await;
    send_text(&mut b, json!({"action": "FINISH"})).await;
    let mut fa = next_event(&mut a).await;
    while fa["type"] != "FINAL_TRANSCRIPT" {
        fa = next_event(&mut a).await;
    }
    let mut fb = next_event(&mut b).await;
    while fb["type"] != "FINAL_TRANSCRIPT" {
        fb = next_event(&mut b).await;
    }
    assert_eq!(fa["payload"]["raw_transcript"], "hello world n48000");
    assert_eq!(fb["payload"]["raw_transcript"], "hello world n24000");
}

// ---------------------------------------------------------------- native capture

#[tokio::test]
async fn dictate_start_with_session_streams_native_frames_to_hub() {
    let app = TestApp::new();
    let sid = sid("native");
    let start = app.post(&format!("/api/dictate/start?mode=manual&session={sid}")).await;
    assert_eq!(start.status, 200, "{}", start.text());
    let sj = start.json();
    assert_eq!(sj["session"], sid.as_str());
    assert_eq!(sj["stream"]["engine_id"], "windows_local");
    // Native mic is off in tests: feed the capture buffer directly.
    assert!(app.state.capture.has_frame_tap());
    app.state.capture.feed_pcm_bytes(&window_pcm());
    app.state.capture.feed_pcm_bytes(&window_pcm());
    let mut events = Vec::new();
    for _ in 0..50 {
        let poll = app.get(&format!("/api/transcribe/partials?session={sid}&since=0")).await.json();
        events = poll["events"].as_array().unwrap().clone();
        if events.len() >= 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    assert_eq!(events.len(), 2, "partials published during capture");
    assert_eq!(events[0]["type"], "partial");
    assert_eq!(events[1]["confirmed"], "hello");

    let stop = app.post(&format!("/api/dictate/stop?session={sid}")).await;
    assert_eq!(stop.status, 200, "{}", stop.text());
    let p = stop.json();
    assert_eq!(p["success"], true);
    assert_eq!(p["session"], sid.as_str());
    assert_eq!(p["raw_transcript"], "hello world");
    assert!(p.get("capture_mode").is_some());
    assert!(!app.state.capture.has_frame_tap());
    let last = app.state.hub.last_final(&sid).unwrap();
    assert_eq!(last.text, p["transcript"].as_str().unwrap());
    assert_eq!(app.state.history_snapshot().len(), 1);
}

#[tokio::test]
async fn dictate_without_session_stays_batch() {
    let app = TestApp::new();
    let start = app.post("/api/dictate/start?mode=manual").await.json();
    assert!(start.get("session").is_none());
    assert!(!app.state.capture.has_frame_tap());
    app.state.capture.feed_pcm_bytes(&window_pcm());
    let p = app.post("/api/dictate/stop").await.json();
    assert_eq!(p["raw_transcript"], "hello world");
    assert!(p.get("session").is_none());
}

#[tokio::test]
async fn dictate_session_under_local_only_cloud_reports_stream_error() {
    let app = TestApp::new();
    app.state.vault.set_key("groq", "gsk_mock_test_key_0000");
    app.state.transcriber.select_engine("groq_whisper");
    let sid = sid("native-air");
    let start = app.post(&format!("/api/dictate/start?mode=manual&session={sid}")).await.json();
    assert_eq!(start["stream_error"]["error"], "local_only");
    assert!(!app.state.capture.has_frame_tap());
    app.state.capture.feed_pcm_bytes(&window_pcm());
    let p = app.post(&format!("/api/dictate/stop?session={sid}")).await.json();
    assert_eq!(p["session"], sid.as_str());
    assert_eq!(p["transcript"], "");
}
