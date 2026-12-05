//! Ports of:
//! - tests/test_transcription_engines.py
//! - tests/test_sarvam_multilingual.py (engine parts; dictionary parts live in voice-text/voice-store)
//! - tests/test_streaming_st_part2_sarvam.py
//! - tests/test_streaming_st_part3_local.py (engine parts; policy/buffer parts are unit tests in src/streaming_commit.rs)
//! - tests/test_latency.py (engine parts)
//! - tests/test_live_api.py (ignored: server-level)
//!
//! Every network hop goes to a local mock server; keys are obvious fakes.
mod common;

use axum::extract::{Multipart, State};
use axum::http::HeaderMap;
use axum::routing::{get, post};
use axum::{Json, Router};
use common::*;
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use voice_config::latency::{CORRECT_MS_LOCAL, FIRST_PARTIAL_MS_LOCAL, TOTAL_MS_LOCAL, TRANSCRIBE_MS_LOCAL};
use voice_config::{LatencyTracker, LATENCY_BUDGETS};
use voice_engines::sarvam_realtime::{parse_realtime_message, RealtimeTransport, SarvamRealtimeSession, WsFrame};
use voice_engines::transcription::local_backends::LocalBackendKind;
use voice_engines::transcription::{
    select_default_engine, select_default_engine_for, EngineRegistry, LocalAsrBackend, MacOSNativeEngine,
    ModelApiEngine, SarvamEngine, StreamingVad, TranscriptionEngine, WindowsLocalEngine,
};
use voice_engines::{Endpoints, TranscriberEngine};

const HINDI_RAW: &str = "namaste mera naam kelvra hai";
const EMPTY_WAV: &[u8] = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00";
/// 1.5 s of 16 kHz 16-bit silence = one 48000-byte window.
fn window_pcm() -> Vec<u8> {
    vec![0u8; 48_000]
}

// ---------------------------------------------------------------- helpers

/// Scripted local backend (Python tests replaced `_transcribe_buffer`).
struct ScriptedBackend {
    script: Mutex<VecDeque<String>>,
    repeat: Option<String>,
    calls: Mutex<Vec<usize>>,
}

impl ScriptedBackend {
    fn script(items: &[&str]) -> Arc<Self> {
        Arc::new(Self {
            script: Mutex::new(items.iter().map(|s| s.to_string()).collect()),
            repeat: None,
            calls: Mutex::new(Vec::new()),
        })
    }
    fn always(text: &str) -> Arc<Self> {
        Arc::new(Self { script: Mutex::new(VecDeque::new()), repeat: Some(text.into()), calls: Mutex::new(Vec::new()) })
    }
}

impl LocalAsrBackend for ScriptedBackend {
    fn name(&self) -> String {
        "scripted".into()
    }
    fn kind(&self) -> LocalBackendKind {
        LocalBackendKind::Other
    }
    fn transcribe(&self, samples_16k: &[f32]) -> anyhow::Result<String> {
        self.calls.lock().push(samples_16k.len());
        if let Some(r) = &self.repeat {
            return Ok(r.clone());
        }
        Ok(self.script.lock().pop_front().unwrap_or_default())
    }
}

#[derive(Default, Clone)]
struct Captured {
    headers: HashMap<String, String>,
    fields: HashMap<String, Vec<u8>>,
    file_mime: Option<String>,
    file_name: Option<String>,
}

type Calls = Arc<Mutex<Vec<Captured>>>;

async fn capture_multipart(headers: &HeaderMap, mut mp: Multipart) -> Captured {
    let mut c = Captured::default();
    for (k, v) in headers {
        c.headers.insert(k.as_str().to_string(), v.to_str().unwrap_or("").to_string());
    }
    while let Ok(Some(field)) = mp.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        if name == "file" {
            c.file_mime = field.content_type().map(str::to_string);
            c.file_name = field.file_name().map(str::to_string);
        }
        let bytes = field.bytes().await.unwrap_or_default().to_vec();
        c.fields.insert(name, bytes);
    }
    c
}

/// Mock Sarvam STT returning `reply`; records every request.
async fn sarvam_stt_mock(reply: Value) -> (String, Calls) {
    let calls: Calls = Arc::default();
    let st = (calls.clone(), reply);
    let router = Router::new()
        .route(
            "/stt",
            post(|State((calls, reply)): State<(Calls, Value)>, headers: HeaderMap, mp: Multipart| async move {
                let c = capture_multipart(&headers, mp).await;
                calls.lock().push(c);
                Json(reply)
            }),
        )
        .with_state(st);
    let base = spawn(router).await;
    (format!("{base}/stt"), calls)
}

fn field(c: &Captured, name: &str) -> String {
    String::from_utf8_lossy(c.fields.get(name).map(Vec::as_slice).unwrap_or_default()).to_string()
}

fn facade(env: &TestEnv, reg: EngineRegistry, local_only: bool) -> TranscriberEngine {
    TranscriberEngine::new(&env.cfg, Arc::new(reg)).with_local_only(local_only)
}

// ------------------------------------------------- test_transcription_engines.py

#[test]
fn default_engine_selection() {
    assert_eq!(select_default_engine_for("Darwin"), "macos_native");
    assert_eq!(select_default_engine_for("macos"), "macos_native");
    assert_eq!(select_default_engine_for("Windows"), "windows_local");
    assert_eq!(select_default_engine_for("Linux"), "windows_local");
    assert!(["windows_local", "macos_native"].contains(&select_default_engine()));
}

#[test]
fn engine_registry_lifecycle() {
    let env = TestEnv::new();
    let reg = EngineRegistry::from_parts(env.parts(&dead_endpoints()), "auto");
    let engines = reg.list_engines();
    // Python asserted 4, but its registry holds 5 engines (groq_whisper was added
    // later); the Rust registry matches the Python registry, not the stale count.
    assert_eq!(engines.len(), 5);
    let ids: Vec<&str> = engines.iter().map(|e| e["engine_id"].as_str().unwrap()).collect();
    for id in ["windows_local", "macos_native", "model_api", "sarvam", "groq_whisper"] {
        assert!(ids.contains(&id), "missing {id}");
    }
    assert_ne!(reg.active_engine_id(), "sarvam");
    for e in &engines {
        assert!(e.get("is_active").is_some() && e.get("is_system_default").is_some());
    }

    let res = reg.set_engine("windows_local");
    assert_eq!(res["success"], true);
    assert_eq!(reg.active_engine_id(), "windows_local");
    let res2 = reg.set_engine("model_api");
    assert_eq!(res2["success"], true);
    assert_eq!(reg.active_engine_id(), "model_api");
    assert_eq!(res2["preference"], "model_api");
    assert_eq!(res2["active_engine_id"], "model_api");
    assert!(res2.get("display_name").is_some() && res2.get("streaming_type").is_some());

    // Unknown ids resolve to windows_local but keep the preference.
    let res3 = reg.set_engine("nope");
    assert_eq!(res3["active_engine_id"], "windows_local");
    assert_eq!(reg.preference(), "nope");

    let listing = reg.engines_listing();
    for k in ["active_engine_id", "preference", "active_engine_name", "system_default", "engines"] {
        assert!(listing.get(k).is_some(), "listing missing {k}");
    }
}

#[tokio::test]
async fn windows_local_engine_without_model_reports_unavailable() {
    let env = TestEnv::new();
    let engine = WindowsLocalEngine::from_config(&env.cfg);
    assert_eq!(engine.engine_id(), "windows_local");
    assert_eq!(engine.streaming_type(), "chunked");
    assert!(!engine.is_ready());
    let info = engine.status_info();
    assert_eq!(info["available"], false);
    assert_eq!(info["is_local"], true);
    let reason = info["unavailable_reason"].as_str().unwrap();
    assert!(reason.contains("No local speech model available"), "{reason}");

    engine.start_session(None).await.unwrap();
    engine.feed_audio(&vec![0u8; 48_000]).await.unwrap();
    assert!(engine.pop_partial().is_none(), "no model must mean no partials");
    let err = engine.end_session(None).await.unwrap_err().to_string();
    assert!(err.contains("No local speech model available"), "{err}");
}

#[tokio::test]
async fn model_api_engine_status_and_ollama_probe() {
    let env = TestEnv::new();
    let engine = ModelApiEngine::from_config(&env.cfg, &dead_endpoints());
    assert_eq!(engine.engine_id(), "model_api");
    let status = engine.status_info();
    assert!(status.get("sub_mode").is_some());
    assert!(engine.is_cloud());

    let ollama = ModelApiEngine::new("ollama", None, "http://127.0.0.1:59999", "llama3:8b", DEAD);
    assert!(!ollama.check_ollama_alive().await);
    let st = ollama.ollama_status().await;
    assert_eq!(st["ollama_alive"], false);
    assert!(st.get("notice").is_some() && st.get("ollama_url").is_some());

    // No key: an error, never a canned transcript.
    engine.start_session(None).await.unwrap();
    engine.feed_audio(b"\x00\x00\x00\x00").await.unwrap();
    assert!(engine.end_session(None).await.is_err());
}

#[tokio::test]
async fn ollama_probe_against_mock_daemon() {
    let base = spawn(Router::new().route("/ollama/api/tags", get(|| async { Json(json!({"models": []})) }))).await;
    let engine = ModelApiEngine::new("ollama", None, &format!("{base}/ollama"), "llama3:8b", DEAD);
    assert!(engine.check_ollama_alive().await);
    assert!(!engine.is_cloud());
}

#[tokio::test]
async fn macos_native_engine_status_and_session() {
    let env = TestEnv::new();
    let engine = MacOSNativeEngine::from_config(&env.cfg);
    assert_eq!(engine.engine_id(), "macos_native");
    assert_eq!(engine.streaming_type(), "smooth");
    let status = engine.status_info();
    assert!(status.get("is_darwin").is_some());
    assert!(status.get("bridge_binary_exists").is_some());

    engine.start_session(None).await.unwrap();
    engine.feed_audio(&vec![0u8; 2000]).await.unwrap();
    let res = engine.end_session(None).await;
    if cfg!(target_os = "macos") {
        // Bridge not built in the temp base dir either way.
        assert!(res.is_err());
    } else {
        let err = res.unwrap_err().to_string();
        assert!(err.contains("macOS"), "{err}");
        assert_eq!(status["available"], false);
    }
}

#[tokio::test]
async fn transcriber_facade_integration() {
    let env = TestEnv::new();
    let reg = EngineRegistry::from_parts(env.parts(&dead_endpoints()), "windows_local");
    let f = facade(&env, reg, true);
    let status = f.get_status();
    for k in [
        "active_engine",
        "engine_id",
        "streaming_type",
        "local_only_mode",
        "network_egress_guarantee",
        "parakeet_files_found",
        "openai_api_configured",
        "sarvam_api_configured",
    ] {
        assert!(status.get(k).is_some(), "status missing {k}");
    }
    assert_eq!(status["local_only_mode"], true);
    assert_eq!(status["network_egress_guarantee"], "0 bytes outbound (air-gapped)");

    // Header-only WAV (< 1000 bytes) is silence: success with an empty transcript.
    let res = f.transcribe_audio_bytes(EMPTY_WAV, "audio.wav", None).await;
    assert_eq!(res["success"], true, "{res}");
    assert_eq!(res["transcript"], "");
    assert!(res["latency_ms"].as_f64().unwrap() >= 0.0);
    assert!(res.get("engine").is_some() && res.get("engine_id").is_some());

    // Real audio with no local model: an honest error, never a fake transcript.
    let res = f.transcribe_audio_bytes(&vec![0u8; 32_000], "audio.wav", None).await;
    assert_eq!(res["success"], false);
    assert_eq!(res["transcript"], "");
    assert!(res["error"].as_str().unwrap().contains("No local speech model available"));
    assert!(res.get("latency_ms").is_some());

    let lo = f.local_only_json();
    assert_eq!(lo["local_only_mode"], true);
    assert!(lo.get("network_egress_guarantee").is_some());
}

#[tokio::test]
async fn facade_uses_local_backend_when_present() {
    let env = TestEnv::new();
    let mut parts = env.parts(&dead_endpoints());
    parts.windows_local = Arc::new(WindowsLocalEngine::with_backend(ScriptedBackend::always("hello from local")));
    let f = facade(&env, EngineRegistry::from_parts(parts, "windows_local"), true);
    let wav = voice_engines::wav_from_pcm16(&vec![0u8; 32_000], 16_000, 1);
    let res = f.transcribe_audio_bytes(&wav, "test.wav", None).await;
    assert_eq!(res["success"], true, "{res}");
    assert_eq!(res["transcript"], "hello from local");
    assert_eq!(res["engine_id"], "windows_local");
    assert_eq!(res["streaming_type"], "chunked");
    assert!(res.get("language_code").is_none());
}

#[test]
fn set_local_only_moves_cloud_engine_back_to_auto() {
    let env = TestEnv::new();
    let f = facade(&env, EngineRegistry::from_parts(env.parts(&dead_endpoints()), "auto"), false);
    f.select_engine("groq_whisper");
    assert_eq!(f.registry.active_engine_id(), "groq_whisper");
    f.set_local_only(true);
    assert!(f.local_only());
    assert_eq!(f.registry.active_engine_id(), select_default_engine_resolved(&f));
    assert_ne!(f.registry.active_engine_id(), "groq_whisper");
}

fn select_default_engine_resolved(f: &TranscriberEngine) -> &'static str {
    // macos_native without a bridge resolves to windows_local.
    if f.registry.parts.macos_native.is_ready() {
        "macos_native"
    } else {
        "windows_local"
    }
}

// --------------------------------------------------- Groq (cloud, original bytes)

#[tokio::test]
async fn groq_sends_original_bytes_and_records_usage() {
    let calls: Calls = Arc::default();
    let c2 = calls.clone();
    let router = Router::new()
        .route(
            "/groq/openai/v1/audio/transcriptions",
            post(move |headers: HeaderMap, mp: Multipart| {
                let calls = c2.clone();
                async move {
                    let c = capture_multipart(&headers, mp).await;
                    calls.lock().push(c);
                    let mut h = HeaderMap::new();
                    h.insert("x-ratelimit-remaining-audio-seconds", "7000".parse().unwrap());
                    (h, Json(json!({"text": " hello groq ", "duration": 2.0})))
                }
            }),
        )
        .route(
            "/groq/openai/v1/models",
            get(|headers: HeaderMap| async move {
                let ok = headers.get("authorization").and_then(|v| v.to_str().ok()) == Some("Bearer gsk_mock_valid");
                if ok {
                    (axum::http::StatusCode::OK, "{}")
                } else {
                    (axum::http::StatusCode::UNAUTHORIZED, "{}")
                }
            }),
        );
    let base = spawn(router).await;
    let env = TestEnv::new();
    let endpoints = Endpoints::all_at(&base);
    let parts = env.parts(&endpoints);
    let groq = parts.groq_whisper.clone();
    assert!(!groq.is_ready());
    env.vault.set_key("groq", "gsk_mock_test_key_0000");
    assert!(groq.is_ready());

    let webm = vec![0x1A, 0x45, 0xDF, 0xA3, 9, 8, 7, 6, 5, 4, 3, 2, 1];
    let f = facade(&env, EngineRegistry::from_parts(parts, "groq_whisper"), false);
    let res = f.transcribe_audio_bytes(&webm, "audio.webm", None).await;
    assert_eq!(res["success"], true, "{res}");
    assert_eq!(res["transcript"], "hello groq");
    assert_eq!(res["engine_id"], "groq_whisper");

    let c = calls.lock()[0].clone();
    assert_eq!(c.fields["file"], webm, "cloud engines get the original bytes unchanged");
    assert_eq!(c.file_mime.as_deref(), Some("audio/webm"));
    assert_eq!(c.file_name.as_deref(), Some("audio.webm"));
    assert_eq!(field(&c, "model"), "whisper-large-v3-turbo");
    assert_eq!(field(&c, "response_format"), "verbose_json");
    assert_eq!(field(&c, "language"), "en");
    assert_eq!(c.headers["authorization"], "Bearer gsk_mock_test_key_0000");

    let summary = groq.usage.get_summary(1);
    assert_eq!(summary["today"]["requests"], 1);
    assert_eq!(summary["quota"]["remaining_audio_seconds"], 7000);

    let status = groq.groq_status(f.registry.active_engine_id());
    assert_eq!(status["configured"], true);
    assert_eq!(status["active"], true);
    assert!(!status["masked_key"].as_str().unwrap().contains("mock_test_key"));

    assert_eq!(groq.validate_api_key("").await["valid"], false);
    assert_eq!(groq.validate_api_key("sk-wrong").await["valid"], false);
    assert_eq!(groq.validate_api_key("gsk_mock_valid").await["valid"], true);
    let bad = groq.validate_api_key("gsk_mock_bad").await;
    assert_eq!(bad["valid"], false);
    assert!(bad["message"].as_str().unwrap().contains("Unauthorized"));

    // Local-only blocks Groq with no egress.
    let before = calls.lock().len();
    f.set_local_only(true);
    f.registry.force_active_engine_id("groq_whisper");
    let blocked = f.transcribe_audio_bytes(&webm, "audio.webm", None).await;
    assert_eq!(blocked["success"], false);
    assert!(blocked["error"].as_str().unwrap().to_lowercase().contains("local-only"));
    assert_eq!(calls.lock().len(), before);
}

// --------------------------------------------------- test_sarvam_multilingual.py

#[test]
fn sarvam_stt_unavailable_without_key() {
    let env = TestEnv::new();
    let engine = SarvamEngine::new(env.cfg.clone(), env.vault.clone(), &dead_endpoints()).without_env_keys();
    assert!(!engine.is_available());
    assert!(!engine.is_ready());
    let info = engine.status_info();
    assert_eq!(info["available"], false);
    assert!(info["unavailable_reason"].as_str().map(|s| !s.is_empty()).unwrap_or(false));
    assert_eq!(info["has_key"], false);
    let blob = info.to_string();
    assert!(!blob.contains(MOCK_KEY));
    assert!(!blob.to_lowercase().replace(' ', "").contains("api-subscription-key"));

    let langs = engine.languages_json();
    assert_eq!(langs["available"], false);
    assert!(langs["languages"].as_array().unwrap().iter().any(|l| l == "hi-IN"));
    assert_eq!(engine.validate_json()["valid"], false);
}

#[test]
fn local_first_posture() {
    let env = TestEnv::new();
    let reg = EngineRegistry::from_parts(env.parts(&dead_endpoints()), "auto");
    assert_ne!(reg.active_engine_id(), "sarvam");
    let list = reg.list_engines();
    let sarvam = list.iter().find(|e| e["engine_id"] == "sarvam").expect("sarvam listed");
    assert_eq!(sarvam["requires_explicit_opt_in"], true);
}

#[tokio::test]
async fn sarvam_stt_mock_transcribe_with_language_id() {
    let (url, calls) = sarvam_stt_mock(json!({
        "request_id": "mock-req-1",
        "transcript": HINDI_RAW,
        "language_code": "hi-IN",
        "language_probability": 0.97,
    }))
    .await;
    let env = TestEnv::new();
    let engine = SarvamEngine::new(env.cfg.clone(), env.vault.clone(), &dead_endpoints())
        .without_env_keys()
        .with_api_key(MOCK_KEY)
        .with_stt_url(&url);
    let audio = [1u8, 2u8].repeat(8000);
    let res = engine.transcribe_bytes(&audio, Some("hi-IN"), "audio.wav").await;
    assert_eq!(res["success"], true, "{res}");
    assert_eq!(res["transcript"], HINDI_RAW);
    assert_eq!(res["language_code"], "hi-IN");
    assert_eq!(res["language_probability"], 0.97);
    assert_eq!(res["request_id"], "mock-req-1");
    assert_eq!(res["engine_id"], "sarvam");
    let c = calls.lock()[0].clone();
    assert_eq!(c.headers["api-subscription-key"], MOCK_KEY);
    assert_eq!(field(&c, "language_code"), "hi-IN");
    assert_eq!(field(&c, "model"), "saaras:v3");
    assert_eq!(field(&c, "mode"), "transcribe");
    assert_eq!(c.fields["file"], audio, "bytes sent unchanged");
    assert_eq!(engine.last_request_id().as_deref(), Some("mock-req-1"));
}

#[tokio::test]
async fn sarvam_stt_mock_auto_detect_unknown() {
    let (url, calls) =
        sarvam_stt_mock(json!({"request_id": "mock-req-2", "transcript": HINDI_RAW, "language_code": "hi-IN"})).await;
    let env = TestEnv::new();
    let engine = SarvamEngine::new(env.cfg.clone(), env.vault.clone(), &dead_endpoints())
        .with_api_key(MOCK_KEY)
        .with_stt_url(&url);
    let res = engine.transcribe_bytes(&[1u8, 2u8].repeat(8000), None, "audio.wav").await;
    assert_eq!(res["success"], true);
    assert_eq!(res["language_code"], "hi-IN");
    assert_eq!(field(&calls.lock()[0], "language_code"), "unknown");
}

#[tokio::test]
async fn sarvam_stt_http_error_and_empty_audio() {
    let router = Router::new().route("/stt", post(|| async { (axum::http::StatusCode::FORBIDDEN, "nope") }));
    let base = spawn(router).await;
    let env = TestEnv::new();
    let engine = SarvamEngine::new(env.cfg.clone(), env.vault.clone(), &dead_endpoints())
        .with_api_key(MOCK_KEY)
        .with_stt_url(&format!("{base}/stt"));
    let res = engine.transcribe_bytes(b"\x01\x02\x03\x04", Some("hi-IN"), "audio.wav").await;
    assert_eq!(res["success"], false);
    assert_eq!(res["error"], "Sarvam STT returned HTTP 403");
    assert!(!res.to_string().contains(MOCK_KEY));
    let empty = engine.transcribe_bytes(b"", Some("hi-IN"), "audio.wav").await;
    assert_eq!(empty["error"], "Empty audio buffer.");
}

#[tokio::test]
async fn sarvam_via_facade_threads_language_and_detected_code() {
    let (url, calls) =
        sarvam_stt_mock(json!({"request_id": "r", "transcript": HINDI_RAW, "language_code": "hi-IN"})).await;
    let env = TestEnv::new();
    let mut parts = env.parts(&dead_endpoints());
    let sarvam = Arc::new(
        SarvamEngine::new(env.cfg.clone(), env.vault.clone(), &dead_endpoints())
            .with_api_key(MOCK_KEY)
            .with_stt_url(&url),
    );
    sarvam.set_realtime_enabled(Some(false));
    parts.sarvam = sarvam;
    let f = facade(&env, EngineRegistry::from_parts(parts, "sarvam"), false);
    assert_eq!(f.registry.active_engine_id(), "sarvam");
    assert_eq!(f.get_status()["sarvam_api_configured"], true);
    let res = f.transcribe_audio_bytes(&[1u8, 2u8].repeat(4000), "audio.wav", Some("hi-IN")).await;
    assert_eq!(res["success"], true, "{res}");
    assert_eq!(res["transcript"], HINDI_RAW);
    assert_eq!(res["language_code"], "hi-IN");
    assert_eq!(field(&calls.lock()[0], "language_code"), "hi-IN");
}

#[tokio::test]
async fn local_only_blocks_sarvam_without_egress() {
    let (url, calls) = sarvam_stt_mock(json!({"transcript": "x", "language_code": "hi-IN"})).await;
    let env = TestEnv::new();
    let mut parts = env.parts(&dead_endpoints());
    parts.sarvam = Arc::new(
        SarvamEngine::new(env.cfg.clone(), env.vault.clone(), &dead_endpoints())
            .with_api_key(MOCK_KEY)
            .with_stt_url(&url),
    );
    let reg = EngineRegistry::from_parts(parts, "auto");
    reg.force_active_engine_id("sarvam");
    let f = facade(&env, reg, true);
    let res = f.transcribe_audio_bytes(&[1u8, 2u8].repeat(4000), "audio.wav", Some("hi-IN")).await;
    assert_eq!(res["success"], false);
    assert!(res["error"].as_str().unwrap().to_lowercase().contains("local-only"));
    assert_eq!(res["engine_id"], "sarvam");
    assert!(res["language_code"].is_null());
    assert!(calls.lock().is_empty());
}

#[test]
fn mock_key_is_obviously_fake() {
    assert!(MOCK_KEY.contains("mock"));
}

// ------------------------------------------------ test_streaming_st_part2_sarvam.py

struct FakeTransport {
    messages: VecDeque<Value>,
    sent: Arc<Mutex<Vec<WsFrame>>>,
    closed: Arc<AtomicBool>,
}

fn fake_transport(messages: Vec<Value>) -> (Box<FakeTransport>, Arc<Mutex<Vec<WsFrame>>>, Arc<AtomicBool>) {
    let sent = Arc::new(Mutex::new(Vec::new()));
    let closed = Arc::new(AtomicBool::new(false));
    (
        Box::new(FakeTransport { messages: messages.into(), sent: sent.clone(), closed: closed.clone() }),
        sent,
        closed,
    )
}

#[async_trait::async_trait]
impl RealtimeTransport for FakeTransport {
    async fn send(&mut self, frame: WsFrame) -> anyhow::Result<()> {
        self.sent.lock().push(frame);
        Ok(())
    }
    async fn recv(&mut self) -> anyhow::Result<Option<Value>> {
        Ok(self.messages.pop_front())
    }
    async fn close(&mut self) -> anyhow::Result<()> {
        self.closed.store(true, Ordering::SeqCst);
        Ok(())
    }
}

fn text_frames(sent: &[WsFrame]) -> Vec<String> {
    sent.iter()
        .filter_map(|f| match f {
            WsFrame::Text(t) => Some(t.clone()),
            WsFrame::Binary(_) => None,
        })
        .collect()
}

#[test]
fn parse_partial_json_string() {
    let ev = parse_realtime_message(&Value::String(json!({"type": "partial", "text": "nam"}).to_string())).unwrap();
    assert_eq!(ev.kind, "partial");
    assert_eq!(ev.text, "nam");
    assert_eq!(ev.tentative, "nam");
    assert_eq!(ev.confirmed, "");
}

#[test]
fn parse_final_message() {
    let ev = parse_realtime_message(&json!({"type": "final", "transcript": "namaste"})).unwrap();
    assert_eq!(ev.kind, "final");
    assert_eq!(ev.confirmed, "namaste");
    assert_eq!(ev.tentative, "");
}

#[test]
fn parse_nested_data_and_is_final() {
    let ev = parse_realtime_message(&json!({"is_final": true, "data": {"text": "done"}})).unwrap();
    assert_eq!(ev.kind, "final");
    assert_eq!(ev.text, "done");
}

#[test]
fn parse_explicit_split() {
    let ev = parse_realtime_message(&json!({"type": "partial", "text": "a b", "confirmed": "a", "tentative": "b"})).unwrap();
    assert_eq!(ev.confirmed, "a");
    assert_eq!(ev.tentative, "b");
    let as_json = serde_json::to_value(&ev).unwrap();
    assert_eq!(as_json["type"], "partial");
}

#[test]
fn parse_empty_and_malformed() {
    assert!(parse_realtime_message(&json!({"type": "partial"})).is_none());
    assert!(parse_realtime_message(&Value::String("not json".into())).is_none());
    assert!(parse_realtime_message(&Value::Null).is_none());
    assert!(parse_realtime_message(&json!(123)).is_none());
    assert!(parse_realtime_message(&json!({"event": "vad.speech_start", "text": "x"})).is_none());
}

#[tokio::test]
async fn realtime_session_lifecycle() {
    let (t, sent, closed) = fake_transport(vec![
        json!({"type": "partial", "text": "na"}),
        json!({"type": "partial", "text": "name"}),
        json!({"type": "final", "text": "namaste duniya"}),
    ]);
    let mut sess = SarvamRealtimeSession::new("k", Some("ws://unused"), None, "hi-IN", Some(t), None);
    sess.start().await.unwrap();
    assert!(sess.started());
    sess.send_pcm(&[0u8, 1u8].repeat(100)).await.unwrap();
    let events = sess.poll().await;
    let final_text = sess.finish().await;
    let kinds: Vec<&str> = events.iter().map(|e| e.kind.as_str()).collect();
    assert_eq!(kinds, ["partial", "partial", "final"]);
    assert_eq!(final_text, "namaste duniya");
    assert!(closed.load(Ordering::SeqCst));
    let sent = sent.lock().clone();
    let texts = text_frames(&sent);
    assert!(texts.iter().any(|s| s.contains("\"config\"")));
    assert!(texts.iter().any(|s| s.contains("\"flush\"")));
    assert!(sent.iter().any(|f| matches!(f, WsFrame::Binary(b) if b.windows(2).any(|w| w == [0, 1]))));
}

#[tokio::test]
async fn realtime_vad_param_in_config() {
    let (t, sent, _) = fake_transport(vec![]);
    let mut sess = SarvamRealtimeSession::new("k", Some("ws://unused"), None, "hi-IN", Some(t), Some(400));
    sess.start().await.unwrap();
    assert!(text_frames(&sent.lock()).iter().any(|s| s.contains("vad_silence_ms")));
}

#[tokio::test]
async fn sarvam_engine_flag_off_uses_batch() {
    let env = TestEnv::new();
    let engine = SarvamEngine::new(env.cfg.clone(), env.vault.clone(), &dead_endpoints()).with_api_key("k");
    engine.set_realtime_enabled(Some(false));
    engine.start_session(Some("hi-IN")).await.unwrap();
    assert!(!engine.realtime_active().await);
}

#[tokio::test]
async fn sarvam_engine_flag_on_uses_realtime() {
    let env = TestEnv::new();
    let engine = SarvamEngine::new(env.cfg.clone(), env.vault.clone(), &dead_endpoints()).with_api_key("k");
    engine.set_realtime_enabled(Some(true));
    let (t, _, _) = fake_transport(vec![
        json!({"type": "partial", "text": "na", "confirmed": "", "tentative": "na"}),
        json!({"type": "final", "text": "namaste", "confirmed": "namaste", "tentative": ""}),
    ]);
    engine.set_realtime_transport(Some(t));
    engine.start_session(Some("hi-IN")).await.unwrap();
    assert!(engine.realtime_active().await);
    engine.feed_audio(&vec![0u8; 1000]).await.unwrap();
    let drained = engine.drain_partials();
    assert_eq!(drained.len(), 2);
    assert_eq!(drained[0].tentative(), Some("na"));
    assert_eq!(drained[0].to_json()["type"], "partial");
    let final_text = engine.end_session(None).await.unwrap();
    assert_eq!(final_text, "namaste");
}

/// Real tokio-tungstenite transport against a local websocket server.
#[tokio::test]
async fn realtime_ws_transport_against_local_server() {
    use axum::extract::ws::{Message, WebSocketUpgrade};
    let seen: Arc<Mutex<(Option<String>, Vec<String>, usize)>> = Arc::default();
    let s2 = seen.clone();
    let router = Router::new().route(
        "/ws",
        get(move |headers: HeaderMap, ws: WebSocketUpgrade| {
            let seen = s2.clone();
            async move {
                let key = headers.get("api-subscription-key").and_then(|v| v.to_str().ok()).map(str::to_string);
                seen.lock().0 = key;
                ws.on_upgrade(move |mut socket| async move {
                    while let Some(Ok(msg)) = socket.recv().await {
                        match msg {
                            Message::Text(t) => {
                                let is_config = t.contains("\"config\"");
                                seen.lock().1.push(t);
                                if is_config {
                                    let reply = json!({"type": "final", "text": "hello realtime"}).to_string();
                                    let _ = socket.send(Message::Text(reply)).await;
                                }
                            }
                            Message::Binary(b) => seen.lock().2 += b.len(),
                            Message::Close(_) => break,
                            _ => {}
                        }
                    }
                })
            }
        }),
    );
    let base = spawn(router).await;
    let url = format!("{}/ws", base.replace("http://", "ws://"));
    let mut sess = SarvamRealtimeSession::new(MOCK_KEY, Some(&url), None, "hi-IN", None, None);
    sess.start().await.unwrap();
    sess.send_pcm(&vec![0u8; 640]).await.unwrap();
    let mut events = Vec::new();
    for _ in 0..40 {
        events.extend(sess.poll().await);
        if !events.is_empty() {
            break;
        }
    }
    assert_eq!(events.len(), 1);
    assert!(events[0].is_final());
    assert_eq!(sess.finish().await, "hello realtime");
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let (key, texts, bin) = seen.lock().clone();
    assert_eq!(key.as_deref(), Some(MOCK_KEY));
    assert!(texts[0].contains("saaras:v3-realtime") && texts[0].contains("hi-IN"));
    assert_eq!(bin, 640);
}

// ------------------------------------------------ test_streaming_st_part3_local.py

#[tokio::test]
async fn windows_local_feed_emits_split_dicts() {
    let engine = WindowsLocalEngine::with_backend(ScriptedBackend::script(&["hello wor", "hello world", "hello world how"]));
    engine.start_session(None).await.unwrap();
    let mut partials = Vec::new();
    for _ in 0..3 {
        engine.feed_audio(&window_pcm()).await.unwrap();
        partials.extend(engine.drain_partials());
    }
    assert_eq!(partials.len(), 3);
    let js: Vec<Value> = partials.iter().map(|p| p.to_json()).collect();
    for p in &js {
        assert!(p.is_object());
        for k in ["text", "confirmed", "tentative"] {
            assert!(p.get(k).is_some(), "missing {k}");
        }
    }
    assert_eq!(js[0]["confirmed"], "");
    assert_eq!(js[1]["confirmed"], "hello");
    assert_eq!(js[2]["confirmed"], "hello world");
    assert!(js[2]["confirmed"].as_str().unwrap().starts_with(js[1]["confirmed"].as_str().unwrap()));
    assert_eq!(js[2]["text"], "hello world how");
    assert_eq!(engine.last_split(), (Some("hello world".into()), Some("how".into())));
}

#[tokio::test]
async fn windows_local_end_session_uses_full_audio() {
    let backend = ScriptedBackend::always("final text");
    let engine = WindowsLocalEngine::with_backend(backend.clone());
    engine.start_session(None).await.unwrap();
    engine.feed_audio(&window_pcm()).await.unwrap();
    let result = engine.end_session(None).await.unwrap();
    assert_eq!(result, "final text");
    // 48000 bytes of 16-bit PCM = 24000 samples: the full utterance, not the overlap tail.
    assert!(*backend.calls.lock().last().unwrap() >= 24_000);
}

struct FakeVad {
    started: Arc<AtomicUsize>,
    seen: Arc<AtomicUsize>,
}

impl StreamingVad for FakeVad {
    fn start_listening(&mut self) {
        self.started.fetch_add(1, Ordering::SeqCst);
    }
    fn process_pcm_bytes(&mut self, _pcm: &[u8]) -> bool {
        self.seen.fetch_add(1, Ordering::SeqCst);
        false
    }
}

#[tokio::test]
async fn windows_local_optional_vad_advances() {
    let engine = WindowsLocalEngine::with_backend(ScriptedBackend::script(&["a b c"]));
    let started = Arc::new(AtomicUsize::new(0));
    let seen = Arc::new(AtomicUsize::new(0));
    engine.set_vad(Some(Box::new(FakeVad { started: started.clone(), seen: seen.clone() })));
    engine.start_session(None).await.unwrap();
    engine.feed_audio(&window_pcm()).await.unwrap();
    assert_eq!(started.load(Ordering::SeqCst), 1);
    assert_eq!(seen.load(Ordering::SeqCst), 1);
}

// --------------------------------------------------------- test_latency.py (engine parts)

#[test]
fn latency_budget_constants_exist() {
    for v in [FIRST_PARTIAL_MS_LOCAL, TRANSCRIBE_MS_LOCAL, CORRECT_MS_LOCAL, TOTAL_MS_LOCAL] {
        assert!(v > 0.0);
    }
    let m: HashMap<&str, f64> = LATENCY_BUDGETS.iter().copied().collect();
    assert_eq!(m.len(), 4);
    assert_eq!(m["first_partial_ms_local"], FIRST_PARTIAL_MS_LOCAL);
    assert_eq!(m["transcribe_ms_local"], TRANSCRIBE_MS_LOCAL);
    assert_eq!(m["correct_ms_local"], CORRECT_MS_LOCAL);
    assert_eq!(m["total_ms_local"], TOTAL_MS_LOCAL);
}

#[tokio::test]
async fn local_chunk_yields_one_partial_within_first_partial_budget() {
    let env = TestEnv::new();
    let mut parts = env.parts(&dead_endpoints());
    parts.windows_local = Arc::new(WindowsLocalEngine::with_backend(ScriptedBackend::always("synthetic partial")));
    let f = facade(&env, EngineRegistry::from_parts(parts, "windows_local"), true);
    let tracker = LatencyTracker::new();
    let sid = format!("p18-budget-{}", uuid::Uuid::new_v4().simple());
    f.active_engine().start_session(None).await.unwrap();
    tracker.session_chunk(&sid);
    let res = f.transcribe_chunk_stream(&window_pcm(), &window_pcm(), 0).await;
    for k in ["is_final", "partial", "chunk_index", "engine"] {
        assert!(res.get(k).is_some(), "chunk result missing {k}");
    }
    assert_eq!(res["is_final"], false);
    assert_eq!(res["partial"], "synthetic partial");
    let measured = tracker.note_partial(&sid).unwrap();
    assert!(measured >= 0.0);
    assert!(measured <= FIRST_PARTIAL_MS_LOCAL, "first partial {measured}ms > {FIRST_PARTIAL_MS_LOCAL}ms");
    assert_eq!(tracker.get_first_partial(&sid), Some(measured));
    tracker.reset_session(&sid);
}

#[tokio::test]
async fn transcribe_result_latency_is_non_negative_number() {
    let env = TestEnv::new();
    let f = facade(&env, EngineRegistry::from_parts(env.parts(&dead_endpoints()), "windows_local"), true);
    for audio in [EMPTY_WAV.to_vec(), vec![0u8; 32_000]] {
        let res = f.transcribe_audio_bytes(&audio, "test.wav", None).await;
        let l = res["latency_ms"].as_f64().expect("latency_ms numeric");
        assert!(l >= 0.0);
    }
}

// ------------------------------------------------------------ test_live_api.py

#[tokio::test]
#[ignore = "test_live_api.py exercises HTTP routes (/api/status, /api/milestones, /api/dictionary/apply, \
/api/transcribe) and must be ported in voice-server; only the engine half of /api/transcribe is checked here"]
async fn live_api_transcribe_endpoint_engine_half() {
    let env = TestEnv::new();
    let f = facade(&env, EngineRegistry::from_parts(env.parts(&dead_endpoints()), "auto"), true);
    let res = f.transcribe_audio_bytes(EMPTY_WAV, "test.wav", None).await;
    assert_eq!(res["success"], true);
    assert!(res.get("transcript").is_some());
}
