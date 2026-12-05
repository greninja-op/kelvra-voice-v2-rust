//! Port of the endpoint classes of `test_vad.py`, `test_wake_word.py`,
//! `test_speakers.py`, `test_audio_devices.py` and `test_tts_barge_in.py`.

mod common;

use std::sync::Arc;
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::{Method, Request};
use common::*;
use serde_json::{json, Value};
use tower::ServiceExt;
use voice_engines::tts::TtsEngine;
use voice_engines::TtsError;

// ---------------------------------------------------------------- VAD

async fn vad_app() -> TestApp {
    let app = TestApp::new();
    app.post_json("/api/vad/enable", json!({"enabled": true})).await;
    app
}

#[tokio::test]
async fn test_vad_status_shape_default_on() {
    let app = vad_app().await;
    let resp = app.get("/api/vad/status").await;
    assert_eq!(resp.status, 200);
    let d = resp.json();
    for key in [
        "enabled", "state", "threshold", "sample_rate", "frame_ms", "silence_ms_to_end", "min_utterance_ms",
        "pre_roll_ms", "max_utterance_s", "utterance_seconds", "local_only", "network_egress", "browser_api_used",
    ] {
        assert!(d.get(key).is_some(), "missing {key}");
    }
    assert_eq!(d["enabled"], true);
    assert_eq!(d["sample_rate"], 16000);
    assert_eq!(d["local_only"], true);
    assert_eq!(d["browser_api_used"], false);
}

#[tokio::test]
async fn test_vad_toggle_endpoint_state_machine() {
    let app = vad_app().await;
    let r1 = app.post_json("/api/vad/enable", json!({"enabled": false})).await;
    assert_eq!(r1.status, 200);
    assert_eq!(r1.json()["enabled"], false);
    assert_eq!(r1.json()["state"], "idle");
    assert_eq!(app.get("/api/vad/status").await.json()["enabled"], false);
    let r3 = app.post_json("/api/vad/enable", json!({"enabled": true})).await;
    assert_eq!(r3.json()["enabled"], true);
    assert_eq!(r3.json()["state"], "listening");
    let ack = app.post("/api/vad/acknowledge").await;
    assert_eq!(ack.status, 200);
}

#[tokio::test]
async fn test_vad_global_status_includes_vad_fields() {
    let app = vad_app().await;
    let d = app.get("/api/status").await.json();
    assert!(d.get("vad_enabled").is_some());
    assert!(d.get("vad_state").is_some());
    assert_eq!(d["vad_enabled"], true);
}

#[tokio::test]
async fn test_dictate_start_mode_manual_fallback() {
    let app = vad_app().await;
    let r1 = app.post("/api/dictate/start?mode=manual").await;
    assert_eq!(r1.status, 200);
    assert_eq!(r1.json()["capture_mode"], "manual");
    assert_eq!(app.state.capture.capture_mode(), "manual");
    let stop = app.post("/api/dictate/stop").await;
    assert_eq!(stop.status, 200);
    let sj = stop.json();
    assert_eq!(sj["success"], true);
    assert_eq!(sj["capture_mode"], "manual");
    assert!(sj.get("vad_state").is_some());
    let bad = app.post("/api/dictate/start?mode=bogus").await;
    assert_eq!(bad.status, 400);
}

#[tokio::test]
async fn test_vad_validation_422() {
    let app = TestApp::new();
    let r = app.post_json("/api/vad/enable", json!({})).await;
    assert_eq!(r.status, 422);
    assert_eq!(r.json()["detail"][0]["loc"], json!(["body", "enabled"]));
    let r2 = app.post_json("/api/vad/enable", json!({"enabled": "sure"})).await;
    assert_eq!(r2.status, 422);
    assert_eq!(r2.json()["detail"][0]["type"], "bool_type");
}

// ---------------------------------------------------------------- wake word

#[tokio::test]
async fn test_wake_status_shape_defaults_off() {
    let app = TestApp::new();
    let resp = app.get("/api/wake-word/status").await;
    assert_eq!(resp.status, 200);
    let d = resp.json();
    for key in [
        "enabled", "state", "wake_word", "threshold", "sample_rate", "spotter", "last_wake_at", "engine_hooks",
        "local_only", "network_egress", "browser_api_used",
    ] {
        assert!(d.get(key).is_some(), "missing {key}");
    }
    assert_eq!(d["enabled"], false);
    assert_eq!(d["state"], "idle");
    assert_eq!(d["sample_rate"], 16000);
    assert_eq!(d["local_only"], true);
    assert_eq!(d["browser_api_used"], false);
}

#[tokio::test]
async fn test_wake_toggle_endpoint_state_machine() {
    let app = TestApp::new();
    let r1 = app.post_json("/api/wake-word/enable", json!({"enabled": true})).await;
    assert_eq!(r1.status, 200);
    assert_eq!(r1.json()["enabled"], true);
    assert_eq!(r1.json()["state"], "listening");
    assert_eq!(app.get("/api/wake-word/status").await.json()["enabled"], true);
    let r3 = app.post_json("/api/wake-word/enable", json!({"enabled": false})).await;
    assert_eq!(r3.json()["enabled"], false);
    assert_eq!(r3.json()["state"], "idle");
    let cfg = app.post_json("/api/wake-word/enable", json!({"enabled": false, "wake_word": "jarvis", "threshold": 0.5})).await.json();
    assert_eq!(cfg["wake_word"], "jarvis");
    assert_eq!(app.post("/api/wake-word/acknowledge").await.status, 200);
}

#[tokio::test]
async fn test_wake_global_status_includes_wake_fields() {
    let app = TestApp::new();
    let d = app.get("/api/status").await.json();
    assert!(d.get("wake_word_enabled").is_some());
    assert!(d.get("wake_word_state").is_some());
    assert_eq!(d["wake_word_enabled"], false);
}

// ---------------------------------------------------------------- speakers

fn alice() -> Vec<u8> {
    pcm(&sine(0.6, 220.0, 0.5, 0.0))
}
fn bob() -> Vec<u8> {
    pcm(&sine(0.6, 440.0, 0.5, 0.0))
}
fn alice_variant() -> Vec<u8> {
    pcm(&sine(0.4, 220.0, 0.3, 1.1))
}
fn stranger() -> Vec<u8> {
    pcm(&sine(0.6, 330.0, 0.5, 0.0))
}

async fn enroll(app: &TestApp, pid: &str, clip: &[u8]) -> Resp {
    let name = pid.to_uppercase();
    app.post_multipart("/api/speakers/enroll", &[("file", "clip.wav", "audio/wav", clip)], &[("profile_id", pid), ("display_name", &name)], &[])
        .await
}

#[tokio::test]
async fn test_enroll_list_identify_remove_purge() {
    let app = TestApp::new();
    let a = sid("alice");
    let b = sid("bob");
    let r1 = enroll(&app, &a, &alice()).await;
    assert_eq!(r1.status, 200, "{}", r1.text());
    assert_eq!(r1.json()["profile_id"], a.as_str());
    assert_eq!(r1.json()["local_only"], true);
    let r2 = enroll(&app, &b, &bob()).await;
    assert_eq!(r2.status, 200, "{}", r2.text());

    let body = app.get("/api/speakers").await.json();
    assert_eq!(body["count"], 2);
    assert_eq!(body["unidentified_label"], "unidentified");
    assert_eq!(body["local_only"], true);
    let ids: Vec<&str> = body["profiles"].as_array().unwrap().iter().map(|p| p["profile_id"].as_str().unwrap()).collect();
    assert!(ids.contains(&a.as_str()) && ids.contains(&b.as_str()));
    for p in body["profiles"].as_array().unwrap() {
        assert!(p.get("embedding").is_none());
    }

    let ident = app.post_multipart("/api/speakers/identify", &[("file", "clip.wav", "audio/wav", &alice_variant())], &[], &[]).await;
    assert_eq!(ident.status, 200);
    assert_eq!(ident.json()["speaker_id"], a.as_str());
    assert!(ident.json()["confidence"].as_f64().unwrap() >= 0.85);
    assert!(ident.json().get("embedder").is_some());
    let s = app.post_multipart("/api/speakers/identify", &[("file", "clip.wav", "audio/wav", &stranger())], &[], &[]).await;
    assert_eq!(s.json()["speaker_id"], "unidentified");

    let rm = app.delete(&format!("/api/speakers/{a}")).await;
    assert_eq!(rm.status, 200);
    assert_eq!(app.get("/api/speakers").await.json()["count"], 1);
    let purged = app.post("/api/speakers/purge").await.json();
    assert_eq!(purged["purged"], 1);
    assert_eq!(app.get("/api/speakers").await.json()["count"], 0);
}

#[tokio::test]
async fn test_enroll_rejects_reserved_and_empty() {
    let app = TestApp::new();
    let bad = enroll(&app, "unidentified", &alice()).await;
    assert_eq!(bad.status, 400);
    let missing = app.delete("/api/speakers/nobody-here").await;
    assert_eq!(missing.status, 404);
    let empty = enroll(&app, "carol", b"").await;
    assert_eq!(empty.status, 400);
    let nofile = app.post_multipart("/api/speakers/identify", &[], &[("x", "y")], &[]).await;
    assert_eq!(nofile.status, 422);
    assert_eq!(nofile.json()["detail"][0]["loc"], json!(["body", "file"]));
}

#[tokio::test]
async fn test_transcribe_path_speaker_resolution_never_forced() {
    let app = TestApp::new();
    app.state.speakers.enroll("alice", &alice(), "").unwrap();
    app.state.speakers.enroll("bob", &bob(), "").unwrap();
    let explicit = voice_audio::resolve_speaker(&app.state.speakers, &alice(), Some("alice"), true);
    assert_eq!(explicit["speaker_source"], "explicit");
    assert_eq!(explicit["scope_speaker"], "alice");
    let bob_variant = pcm(&sine(0.8, 440.0, 0.7, 2.2));
    let identified = voice_audio::resolve_speaker(&app.state.speakers, &bob_variant, None, true);
    assert_eq!(identified["speaker_id"], "bob");
    assert_eq!(identified["speaker_source"], "identified");
    let unknown = voice_audio::resolve_speaker(&app.state.speakers, &stranger(), None, true);
    assert_eq!(unknown["speaker_id"], "unidentified");
    assert!(unknown["scope_speaker"].is_null());

    // Over HTTP: an enrolled voice is identified on /api/transcribe.
    let resp = app.post_multipart("/api/transcribe", &[("file", "b.wav", "audio/wav", &bob_variant)], &[], &[]).await;
    assert_eq!(resp.status, 200, "{}", resp.text());
    assert_eq!(resp.json()["speaker_id"], "bob");
    assert_eq!(resp.json()["speaker_source"], "identified");
}

#[tokio::test]
async fn test_global_status_includes_speaker_fields() {
    let app = TestApp::new();
    let d = app.get("/api/status").await.json();
    assert!(d.get("speaker_embedder").is_some());
    assert_eq!(d["speaker_profiles_count"], 0);
}

// ---------------------------------------------------------------- audio devices

#[tokio::test]
async fn test_devices_shape() {
    let app = TestApp::new();
    let resp = app.get("/api/audio/devices").await;
    assert_eq!(resp.status, 200);
    let d = resp.json();
    for key in ["inputs", "outputs", "selected", "gains", "gain_range", "source", "note", "echo_cancellation", "noise_suppression"] {
        assert!(d.get(key).is_some(), "missing {key}");
    }
    let source = d["source"].as_str().unwrap();
    assert!(source == "cpal" || source == "none", "{source}");
    if source == "none" {
        assert_eq!(d["inputs"], json!([]));
        assert_eq!(d["outputs"], json!([]));
    }
    assert!(d["selected"].get("input").is_some());
    assert!(d["selected"].get("output").is_some());
    assert_eq!(d["gain_range"], json!({"min": 0.0, "max": 4.0, "default": 1.0}));
    assert_eq!(d["echo_cancellation"]["server_side"], false);
    assert_eq!(d["noise_suppression"]["available"], false);
}

#[tokio::test]
async fn test_select_persists_and_status_reflects() {
    let app = TestApp::new();
    let r = app.post_json("/api/audio/device/select", json!({"kind": "input", "device_id": "headset-mic-test"})).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["success"], true);
    let st = app.get("/api/audio/status").await.json();
    assert_eq!(st["selected_input"], "headset-mic-test");
    assert_eq!(st["capture"]["input_device_id"], "headset-mic-test");
    assert!(st.get("vad_threshold").is_some());
    assert!(st.get("devices_source").is_some());
    let s = app.get("/api/status").await.json();
    assert_eq!(s["audio_input_device"], "headset-mic-test");
}

#[tokio::test]
async fn test_select_invalid_rejected() {
    let app = TestApp::new();
    assert_eq!(app.post_json("/api/audio/device/select", json!({"kind": "nope", "device_id": "mic"})).await.status, 400);
    assert_eq!(app.post_json("/api/audio/device/select", json!({"kind": "input", "device_id": ""})).await.status, 400);
    assert_eq!(app.post_json("/api/audio/device/select", json!({"kind": "input", "device_id": "   "})).await.status, 400);
}

#[tokio::test]
async fn test_gain_roundtrip_and_range() {
    let app = TestApp::new();
    app.post_json("/api/audio/device/select", json!({"kind": "input", "device_id": "gain-mic-test"})).await;
    let r = app.post_json("/api/audio/device/gain", json!({"device_id": "gain-mic-test", "gain": 1.75})).await;
    assert_eq!(r.status, 200);
    assert!((r.json()["gain"].as_f64().unwrap() - 1.75).abs() < 1e-9);
    let st = app.get("/api/audio/status").await.json();
    assert!((st["input_gain"].as_f64().unwrap() - 1.75).abs() < 1e-9);
    assert!((st["capture"]["input_gain"].as_f64().unwrap() - 1.75).abs() < 1e-9);
    for bad in [-1.0, 4.5, 99.0] {
        let rb = app.post_json("/api/audio/device/gain", json!({"device_id": "gain-mic-test", "gain": bad})).await;
        assert_eq!(rb.status, 400, "gain {bad} must be rejected");
    }
}

#[tokio::test]
async fn test_noise_floor_endpoint_on_synthetic_pcm() {
    let app = TestApp::new();
    let r = app.post_bytes("/api/audio/noise-floor", pcm(&silence(1.0))).await;
    assert_eq!(r.status, 200);
    let d = r.json();
    assert_eq!(d["success"], true);
    assert_eq!(d["suggested_vad_threshold"], 0.02);
    assert!(d.get("selected_input").is_some());
    let r2 = app.post_bytes("/api/audio/noise-floor", Vec::new()).await;
    assert_eq!(r2.status, 400);
}

// ---------------------------------------------------------------- TTS barge-in

struct SlowEngine(Duration);

#[async_trait::async_trait]
impl TtsEngine for SlowEngine {
    fn engine_id(&self) -> &'static str {
        "piper"
    }
    fn display_name(&self) -> &'static str {
        "Scripted Piper"
    }
    fn is_local(&self) -> bool {
        true
    }
    fn is_available(&self) -> bool {
        true
    }
    fn get_available_voices(&self) -> Vec<Value> {
        Vec::new()
    }
    async fn synthesize(&self, _text: &str, _voice_id: Option<&str>, _language: Option<&str>) -> Result<Vec<u8>, TtsError> {
        tokio::time::sleep(self.0).await;
        Ok(voice_audio::wav::encode_pcm16(&[0u8; 3200], 16000, 1))
    }
}

#[tokio::test]
async fn test_tts_stop_endpoint_idle_noop() {
    let app = TestApp::new();
    let resp = app.post("/api/tts/stop").await;
    assert_eq!(resp.status, 200);
    let d = resp.json();
    assert_eq!(d["success"], true);
    assert_eq!(d["cancel_requested"], true);
    assert_eq!(d["synthesis_active"], false);
    assert_eq!(d["stopped"], false);
    assert!(d.get("note").is_some());
}

#[tokio::test]
async fn test_dictate_start_stops_tts_first() {
    let app = TestApp::new();
    let resp = app.post("/api/dictate/start").await;
    assert_eq!(resp.status, 200);
    let d = resp.json();
    assert_eq!(d["success"], true);
    assert_eq!(d["status"], "recording");
    assert_eq!(d["tts_stop"]["cancel_requested"], true);
    app.state.capture.stop_recording();
}

#[tokio::test]
async fn test_tts_speak_headers_and_barge_in_cancel_409() {
    let app = TestApp::new();
    app.state.tts.set_synth_override("piper", Some(Arc::new(SlowEngine(Duration::from_millis(1)))));
    let okr = app.post_json("/api/tts/speak", json!({"text": "hello there"})).await;
    assert_eq!(okr.status, 200, "{}", okr.text());
    assert_eq!(okr.header("content-type").as_deref(), Some("audio/wav"));
    assert_eq!(okr.header("x-tts-engine").as_deref(), Some("piper"));
    assert_eq!(okr.header("x-tts-fallback").as_deref(), Some("false"));
    assert!(okr.header("x-tts-latency-ms").unwrap().parse::<u64>().is_ok());
    assert!(okr.header("access-control-expose-headers").unwrap().contains("X-TTS-Latency-Ms"));
    assert!(okr.body.starts_with(b"RIFF"));
    let empty = app.post_json("/api/tts/speak", json!({"text": "   "})).await;
    assert_eq!(empty.status, 400);

    app.state.tts.set_synth_override("piper", Some(Arc::new(SlowEngine(Duration::from_secs(5)))));
    let router = app.app.clone();
    let speak = tokio::spawn(async move {
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/tts/speak")
            .header("content-type", "application/json")
            .body(Body::from(json!({"text": "a long announcement"}).to_string()))
            .unwrap();
        let resp = router.oneshot(req).await.unwrap();
        let status = resp.status();
        let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap();
        (status, body)
    });
    let mut stopped = false;
    for _ in 0..50 {
        tokio::time::sleep(Duration::from_millis(20)).await;
        if app.state.tts.synthesis_active() {
            let s = app.post("/api/tts/stop").await.json();
            stopped = s["stopped"] == true;
            break;
        }
    }
    assert!(stopped, "stop must land during active synthesis");
    let (status, body) = tokio::time::timeout(Duration::from_secs(3), speak).await.unwrap().unwrap();
    assert_eq!(status, 409);
    assert!(body["detail"].as_str().unwrap().contains("cancelled (barge-in stop)"));
}
