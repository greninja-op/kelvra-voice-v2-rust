//! Port of the HTTP tests in `test_idempotency.py`, `test_live_api.py`,
//! `test_latency.py` (TestLatencyBreakdown) and the post-paste auto-add case of
//! `test_flow_intelligence.py`, plus the `/ws/transcribe` protocol.

mod common;

use common::*;
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio_tungstenite::tungstenite::Message;

fn sine_wav(freq: f64) -> Vec<u8> {
    wav(&sine(0.5, freq, 0.99, 0.0))
}

// ---------------------------------------------------------------- tiny FLAC writer (verbatim subframes)

fn crc8(data: &[u8]) -> u8 {
    let mut crc: u8 = 0;
    for &b in data {
        crc ^= b;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 { (crc << 1) ^ 0x07 } else { crc << 1 };
        }
    }
    crc
}

fn crc16(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &b in data {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 { (crc << 1) ^ 0x8005 } else { crc << 1 };
        }
    }
    crc
}

/// Mono 16-bit 16 kHz FLAC with VERBATIM subframes (valid per the FLAC spec).
fn flac_bytes(samples: &[i16]) -> Vec<u8> {
    const BLOCK: usize = 4096;
    let mut out = b"fLaC".to_vec();
    out.push(0x80); // last metadata block, STREAMINFO
    out.extend_from_slice(&[0, 0, 34]);
    let bs = BLOCK.min(samples.len()) as u16;
    out.extend_from_slice(&bs.to_be_bytes());
    out.extend_from_slice(&bs.to_be_bytes());
    out.extend_from_slice(&[0, 0, 0, 0, 0, 0]); // min/max frame size unknown
    // 20 bits sample rate, 3 bits channels-1, 5 bits bps-1, 36 bits total samples.
    let total = samples.len() as u64;
    let packed: u64 = (16000u64 << 44) | (0u64 << 41) | (15u64 << 36) | total;
    out.extend_from_slice(&packed.to_be_bytes());
    out.extend_from_slice(&[0u8; 16]); // MD5 unknown
    for (n, block) in samples.chunks(BLOCK).enumerate() {
        let mut frame = vec![0xFF, 0xF8, 0x70, 0x08, n as u8];
        frame.extend_from_slice(&((block.len() - 1) as u16).to_be_bytes());
        frame.push(crc8(&frame));
        frame.push(0x02); // VERBATIM subframe, no wasted bits
        for s in block {
            frame.extend_from_slice(&s.to_be_bytes());
        }
        let crc = crc16(&frame);
        frame.extend_from_slice(&crc.to_be_bytes());
        out.extend_from_slice(&frame);
    }
    out
}

// ---------------------------------------------------------------- idempotency

#[tokio::test]
async fn test_first_request_and_completed_duplicate() {
    let app = TestApp::new();
    let audio = sine_wav(440.0);
    let key = sid("test_key");
    let r1 = app.post_multipart("/api/transcribe", &[("file", "speech.wav", "audio/wav", &audio)], &[], &[("X-Idempotency-Key", &key)]).await;
    assert_eq!(r1.status, 200, "{}", r1.text());
    let d1 = r1.json();
    assert_eq!(d1["success"], true);
    assert_eq!(r1.header("x-idempotency-status").as_deref(), Some("COMMITTED"));

    let r2 = app.post_multipart("/api/transcribe", &[("file", "speech.wav", "audio/wav", &audio)], &[], &[("X-Idempotency-Key", &key)]).await;
    assert_eq!(r2.status, 200);
    assert_eq!(r2.header("x-cache-lookup").as_deref(), Some("HIT"));
    assert_eq!(r2.header("x-idempotency-status").as_deref(), Some("COMPLETED"));
    let d2 = r2.json();
    assert_eq!(d2["transcript"], d1["transcript"]);
    assert_eq!(d2["raw_transcript"], d1["raw_transcript"]);
}

#[tokio::test]
async fn test_key_reuse_with_different_payload_returns_409() {
    let app = TestApp::new();
    let key = sid("test_diff_payload");
    let a1 = sine_wav(440.0);
    let a2 = sine_wav(880.0);
    let r1 = app.post_multipart("/api/transcribe", &[("file", "speech.wav", "audio/wav", &a1)], &[], &[("X-Idempotency-Key", &key)]).await;
    assert_eq!(r1.status, 200);
    let r2 = app.post_multipart("/api/transcribe", &[("file", "speech.wav", "audio/wav", &a2)], &[], &[("X-Idempotency-Key", &key)]).await;
    assert_eq!(r2.status, 409);
    assert!(r2.json()["detail"].as_str().unwrap().contains("Idempotency key reused with different request payload"));
}

#[tokio::test]
async fn test_existing_clients_without_idempotency_header_succeed() {
    let app = TestApp::new();
    let audio = sine_wav(440.0);
    let r = app.post_multipart("/api/transcribe", &[("file", "speech.wav", "audio/wav", &audio)], &[], &[]).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["success"], true);
    assert!(r.header("x-idempotency-status").is_none());
}

#[tokio::test]
async fn test_invalid_idempotency_key_and_scope_mismatch() {
    let app = TestApp::new();
    let audio = sine_wav(440.0);
    let bad = app.post_multipart("/api/transcribe", &[("file", "s.wav", "audio/wav", &audio)], &[], &[("X-Idempotency-Key", "bad key!")]).await;
    assert_eq!(bad.status, 400);
    assert_eq!(bad.json()["detail"], "Invalid X-Idempotency-Key format");
    let key = sid("scope");
    app.post_multipart("/api/transcribe", &[("file", "s.wav", "audio/wav", &audio)], &[], &[("X-Idempotency-Key", &key)]).await;
    let other = app
        .post_multipart("/api/transcribe", &[("file", "s.wav", "audio/wav", &audio)], &[("speaker_id", "alice")], &[("X-Idempotency-Key", &key)])
        .await;
    assert_eq!(other.status, 403);
}

#[tokio::test]
async fn test_flac_audio_normalization_and_transcription() {
    let app = TestApp::new();
    let samples: Vec<i16> = sine(0.5, 440.0, 0.99, 0.0).iter().map(|v| (v * 32767.0) as i16).collect();
    let flac = flac_bytes(&samples);
    // The writer's output must decode (sanity check on the fixture itself).
    let decoded = voice_engines::decode_to_pcm16k_mono(&flac, None).expect("fixture FLAC decodes");
    assert_eq!(decoded.len(), samples.len());
    let key = sid("test_flac");
    let r = app.post_multipart("/api/transcribe", &[("file", "speech.flac", "audio/flac", &flac)], &[], &[("X-Idempotency-Key", &key)]).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["success"], true);
    assert!(r.json().get("transcript").is_some());
    assert_eq!(r.header("x-idempotency-status").as_deref(), Some("COMMITTED"));
}

#[tokio::test]
async fn test_interrupted_processing_recovery() {
    let app = TestApp::new();
    let key = sid("interrupted");
    let audio = sine_wav(440.0);
    let mut h = Sha256::new();
    h.update(&audio);
    for part in ["True", "clean", "True", "None", "None", "True"] {
        h.update(part.as_bytes());
    }
    let hash = hex::encode(h.finalize());
    let old = voice_store::now_epoch() - 120.0;
    assert!(app.state.db.insert_idempotency_raw(&key, "default", &hash, "IN_PROGRESS", old, old, old + 86400.0));
    let r = app.post_multipart("/api/transcribe", &[("file", "speech.wav", "audio/wav", &audio)], &[], &[("X-Idempotency-Key", &key)]).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["success"], true);
    let rec = app.state.db.get_idempotency_record(&key).unwrap();
    assert_eq!(rec["status"], "COMPLETED");
}

#[tokio::test]
async fn test_recent_in_progress_without_waiter_is_409() {
    let app = TestApp::new();
    let key = sid("inflight");
    let audio = sine_wav(440.0);
    let mut h = Sha256::new();
    h.update(&audio);
    for part in ["True", "clean", "True", "None", "None", "True"] {
        h.update(part.as_bytes());
    }
    let hash = hex::encode(h.finalize());
    let now = voice_store::now_epoch();
    app.state.db.insert_idempotency_raw(&key, "default", &hash, "IN_PROGRESS", now, now, now + 86400.0);
    let r = app.post_multipart("/api/transcribe", &[("file", "speech.wav", "audio/wav", &audio)], &[], &[("X-Idempotency-Key", &key)]).await;
    assert_eq!(r.status, 409);
    assert_eq!(r.json()["detail"], "Concurrent request in progress for this idempotency key");
}

#[tokio::test]
async fn test_transcribe_missing_or_empty_file() {
    let app = TestApp::new();
    let none = app.post_multipart("/api/transcribe", &[], &[("tone", "clean")], &[]).await;
    assert_eq!(none.status, 400);
    assert_eq!(none.json()["detail"], "No audio file uploaded.");
    let empty = app.post_multipart("/api/transcribe", &[("file", "a.wav", "audio/wav", b"")], &[], &[]).await;
    assert_eq!(empty.status, 400);
    assert_eq!(empty.json()["detail"], "Uploaded file is empty.");
    let badbool = app.post_multipart("/api/transcribe", &[("file", "a.wav", "audio/wav", b"RIFF")], &[("apply_dictionary", "maybe")], &[]).await;
    assert_eq!(badbool.status, 422);
}

#[tokio::test]
async fn test_transcribe_without_local_model_is_500_with_engine_error() {
    let app = TestApp::build(None, false);
    let audio = sine_wav(440.0);
    let r = app.post_multipart("/api/transcribe", &[("file", "s.wav", "audio/wav", &audio)], &[], &[]).await;
    assert_eq!(r.status, 500);
    assert_eq!(r.json()["success"], false);
    assert!(r.json()["error"].as_str().unwrap().contains("No local speech model"));
}

// ---------------------------------------------------------------- live API

#[tokio::test]
async fn test_status_endpoint() {
    let app = TestApp::new();
    let resp = app.get("/api/status").await;
    assert_eq!(resp.status, 200);
    let d = resp.json();
    assert_eq!(d["service"], "EchoScribe");
    assert_eq!(d["status"], "healthy");
    for key in [
        "version", "port", "active_engine", "local_only_mode", "network_egress_guarantee", "dictionary_word_count",
        "snippets_count", "pending_suggestions_count", "is_recording", "capture_mode", "vad_enabled", "vad_state",
        "audio_input_device", "audio_output_device", "audio_input_gain", "wake_word_enabled", "wake_word_state",
        "wake_word", "speaker_profiles_count", "speaker_embedder", "parakeet_ready", "openai_configured",
        "sarvam_api_configured", "stats", "bridge_target",
    ] {
        assert!(d.get(key).is_some(), "missing {key}");
    }
    assert_eq!(d["network_egress_guarantee"], "0 bytes outbound (air-gapped)");
    assert_eq!(app.get("/api/health").await.json()["service"], "EchoScribe");
}

#[tokio::test]
async fn test_milestones_and_10k_simulation() {
    let app = TestApp::new();
    let d = app.get("/api/milestones").await.json();
    assert!(d.get("total_words").is_some());
    assert!(d.get("progress_pct").is_some());
    let r2 = app.post_json("/api/milestones/simulate-10k", json!({"total_words": 10500})).await;
    assert_eq!(r2.status, 200);
    assert_eq!(r2.json()["stats"]["is_10k_unlocked"], true);
    let r3 = app.post("/api/milestones/simulate-10k").await;
    assert_eq!(r3.status, 200);
    assert_eq!(r3.json()["message"], "Total words updated to 10050. 10K Auto-Intent reasoning active!");
}

#[tokio::test]
async fn test_dictionary_and_tones() {
    let app = TestApp::with_real_data();
    let payload = json!({
        "text": "um, basically we gotta build a fast api endpoint with camel case user profile and !sign",
        "tone": "professional",
        "apply_snippets": true,
    });
    let resp = app.post_json("/api/dictionary/apply", payload).await;
    assert_eq!(resp.status, 200);
    let res = resp.json();
    let corrected = res["corrected"].as_str().unwrap();
    assert!(corrected.contains("FastAPI"), "{corrected}");
    assert!(corrected.contains("userProfile"), "{corrected}");
    assert!(corrected.contains("Athul"), "{corrected}");
    assert!(res.get("intent_prediction").is_some());
}

#[tokio::test]
async fn test_transcribe_endpoint() {
    let app = TestApp::new();
    let dummy: &[u8] = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00";
    let resp = app
        .post_multipart("/api/transcribe", &[("file", "test.wav", "audio/wav", dummy)], &[("tone", "clean"), ("apply_dictionary", "true")], &[])
        .await;
    assert_eq!(resp.status, 200, "{}", resp.text());
    let res = resp.json();
    assert_eq!(res["success"], true);
    assert!(res.get("transcript").is_some());
    for key in [
        "raw_transcript", "replacements", "tone", "engine", "language_code", "speaker_id", "speaker_confidence",
        "speaker_source", "latency_ms", "timings", "in_place_edit_applied", "intent_prediction", "timestamp",
    ] {
        assert!(res.get(key).is_some(), "missing {key}");
    }
}

// ---------------------------------------------------------------- latency

const SUM_SLACK_MS: f64 = 5.0;
const OVERHEAD_TOLERANCE_MS: f64 = 1000.0;

fn check_breakdown(t: &Value, required: &[&str]) {
    let m = t.as_object().expect("timings object");
    for stage in required {
        assert!(m.contains_key(*stage), "missing {stage}");
    }
    for (k, v) in m {
        assert!(v.as_f64().unwrap() >= 0.0, "{k} negative");
    }
    // first_partial_ms overlaps transcribe_ms (both start at the first chunk),
    // so it is not an additive stage. The Python check summed it and only held
    // because its simulated engine answered in ~0 ms.
    let parts: f64 = m
        .iter()
        .filter(|(k, _)| k.as_str() != "total_ms" && k.as_str() != "first_partial_ms")
        .map(|(_, v)| v.as_f64().unwrap())
        .sum();
    let total = m["total_ms"].as_f64().unwrap();
    assert!(parts <= total + SUM_SLACK_MS, "parts {parts} exceed total {total}");
    assert!(total - parts <= OVERHEAD_TOLERANCE_MS);
}

async fn latency_transcribe(app: &TestApp) -> Resp {
    let mut wavb = b"RIFF$\x00\x00\x00WAVEfmt Ocean".to_vec();
    wavb.extend(vec![0u8; 32000]);
    app.post_multipart("/api/transcribe", &[("file", "test.wav", "audio/wav", &wavb)], &[("tone", "clean"), ("apply_dictionary", "true")], &[])
        .await
}

#[tokio::test]
async fn test_transcribe_carries_timing_breakdown() {
    let app = TestApp::new();
    let resp = latency_transcribe(&app).await;
    assert_eq!(resp.status, 200, "{}", resp.text());
    let res = resp.json();
    assert_eq!(res["success"], true);
    assert!(res.get("latency_ms").is_some());
    check_breakdown(&res["timings"], &["transcribe_ms", "correct_ms", "total_ms"]);
}

#[tokio::test]
async fn test_stage_durations_sum_approx_total() {
    let app = TestApp::new();
    let t = latency_transcribe(&app).await.json()["timings"].clone();
    let parts = t["transcribe_ms"].as_f64().unwrap() + t["correct_ms"].as_f64().unwrap();
    assert!(parts <= t["total_ms"].as_f64().unwrap() + SUM_SLACK_MS);
}

#[tokio::test]
async fn test_stats_aggregates_update() {
    let app = TestApp::new();
    let before = app.get("/api/stats").await.json()["latency"]["count"].as_i64().unwrap();
    latency_transcribe(&app).await;
    let after = app.get("/api/stats").await.json();
    assert!(after.get("latency_budgets").is_some());
    let lat = &after["latency"];
    assert!(lat["count"].as_i64().unwrap() >= before + 1);
    for stage in ["transcribe_ms", "correct_ms", "total_ms"] {
        assert!(lat["last"].get(stage).is_some());
        assert!(lat["p50"].get(stage).is_some());
        assert!(!lat["last_n"][stage].as_array().unwrap().is_empty());
    }
}

#[tokio::test]
async fn test_chunk_finalize_carry_first_partial() {
    let app = TestApp::new();
    let sid = sid("p18");
    let before = app.get("/api/stats").await.json()["latency"]["count"].as_i64().unwrap();
    let chunk = app.post_bytes(&format!("/api/transcribe/chunk?session={sid}"), window_pcm()).await;
    assert_eq!(chunk.status, 200, "{}", chunk.text());
    let ct = chunk.json()["timings"].clone();
    check_breakdown(&ct, &["transcribe_ms", "total_ms"]);
    assert!(ct.get("first_partial_ms").is_some());
    assert!(ct["first_partial_ms"].as_f64().unwrap() <= voice_config::latency::FIRST_PARTIAL_MS_LOCAL);
    let fin = app.post(&format!("/api/transcribe/finalize?session={sid}")).await;
    assert_eq!(fin.status, 200);
    let ft = fin.json()["timings"].clone();
    check_breakdown(&ft, &["transcribe_ms", "total_ms"]);
    assert_eq!(ft["first_partial_ms"], ct["first_partial_ms"]);
    let lat = app.get("/api/stats").await.json()["latency"].clone();
    assert!(lat["count"].as_i64().unwrap() >= before + 2);
    assert!(lat["p50"].get("first_partial_ms").is_some());
}

// ---------------------------------------------------------------- flow intelligence auto-add

#[tokio::test]
async fn test_post_paste_auto_add_watcher_is_evidence_gated() {
    // Phase B: one observation stages a candidate; it is not promoted yet.
    let app = TestApp::new();
    let r = app
        .post_json(
            "/api/dictionary/auto-add",
            json!({"original_inserted": "we configured fast api", "current_field_text": "we configured FastAPI"}),
        )
        .await;
    assert_eq!(r.status, 200);
    let d = r.json();
    assert_eq!(d["success"], false, "one observation must not promote: {d}");
    assert_eq!(d["status"], "observed");
    assert_eq!(d["observations"], 1);
    assert_eq!(d["detected_correction"]["spoken"], "fast api");
    assert_eq!(d["detected_correction"]["replacement"], "FastAPI");

    // A second observation in a different context promotes the rule.
    let r2 = app
        .post_json(
            "/api/dictionary/auto-add",
            json!({"original_inserted": "the fast api layer", "current_field_text": "the FastAPI layer"}),
        )
        .await;
    let d2 = r2.json();
    assert_eq!(d2["status"], "promoted", "{d2}");
    assert_eq!(d2["success"], true);

    // No diff -> nothing learned, shape preserved.
    let none = app
        .post_json("/api/dictionary/auto-add", json!({"original_inserted": "same", "current_field_text": "same"}))
        .await;
    let nd = none.json();
    assert_eq!(nd["success"], false);
    assert_eq!(nd["detected_correction"], json!(null));
}

// ---------------------------------------------------------------- history persistence

#[tokio::test]
async fn test_history_buffer_db_and_file() {
    let app = TestApp::new();
    for _ in 0..3 {
        latency_transcribe(&app).await;
    }
    let hist = app.get("/api/history?limit=1").await.json();
    assert_eq!(hist.as_array().unwrap().len(), 3, "first /api/history registration ignores limit");
    assert_eq!(hist[0]["raw_transcript"], "hello world");
    let file = app.state.config.paths.history_file.clone();
    let on_disk: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    assert_eq!(on_disk.as_array().unwrap().len(), 3);
    let found = app.get("/api/history/search?q=hello").await.json();
    assert!(!found.as_array().unwrap().is_empty());
}

// ---------------------------------------------------------------- WebSocket

#[tokio::test]
async fn test_ws_transcribe_protocol() {
    let app = TestApp::new();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = app.app.clone();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    let sid = sid("ws");
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws/transcribe?session={sid}")).await.unwrap();
    let ready: Value = match ws.next().await.unwrap().unwrap() {
        Message::Text(t) => serde_json::from_str(&t).unwrap(),
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(ready["type"], "STREAM_READY");
    assert_eq!(ready["local_only"], true);
    assert!(ready["active_engine"].as_str().unwrap().contains("Whisper"));

    ws.send(Message::Binary(window_pcm())).await.unwrap();
    let partial: Value = match ws.next().await.unwrap().unwrap() {
        Message::Text(t) => serde_json::from_str(&t).unwrap(),
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(partial["type"], "PARTIAL_TRANSCRIPT");
    assert_eq!(partial["chunk_index"], 1);
    assert_eq!(partial["is_final"], false);
    assert_eq!(partial["text"], "hello world");

    ws.send(Message::Text(json!({"action": "FINISH", "tone": "clean"}).to_string())).await.unwrap();
    let fin: Value = match ws.next().await.unwrap().unwrap() {
        Message::Text(t) => serde_json::from_str(&t).unwrap(),
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(fin["type"], "FINAL_TRANSCRIPT");
    let p = &fin["payload"];
    assert_eq!(p["success"], true);
    assert_eq!(p["raw_transcript"], "hello world");
    for key in ["transcript", "replacements", "tone", "engine", "language_code", "speaker_id", "timings", "timestamp"] {
        assert!(p.get(key).is_some(), "missing {key}");
    }
    let _ = ws.close(None).await;

    let events = app.state.hub.events_since(&sid, 0);
    assert_eq!(events.last().unwrap().kind, "final");
    assert_eq!(app.state.history_snapshot().len(), 1);
}
