//! Ports of tests/test_tts_manager.py, tests/test_tts_barge_in.py (engine parts)
//! and the TTS parts of tests/test_sarvam_multilingual.py, plus Piper
//! subprocess, download and persistence tests. Network hops go to local mocks.
mod common;

use async_trait::async_trait;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use common::*;
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use voice_engines::tts::piper::{pcm_chunks_to_wav, resolve_piper_binary};
use voice_engines::tts::{
    DeepgramEngine, PiperEngine, SarvamTtsEngine, TtsEngine, TtsError, TtsManager, TtsStopHandle, TtsStopState,
    DEEPGRAM_AURA_VOICES, PIPER_VOICE_CATALOG,
};
use voice_engines::Endpoints;

// ---------------------------------------------------------------- helpers

/// Stand-in for a patched `engine.synthesize` (Python `AsyncMock`).
struct FakeSynth {
    audio: Vec<u8>,
    calls: AtomicUsize,
    /// Fire a barge-in stop during the call (Python `_render_then_barge`).
    barge: Option<TtsStopHandle>,
    voices: Mutex<Vec<Option<String>>>,
}

impl FakeSynth {
    fn new(audio: Vec<u8>, barge: Option<TtsStopHandle>) -> Arc<Self> {
        Arc::new(Self { audio, calls: AtomicUsize::new(0), barge, voices: Mutex::new(Vec::new()) })
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl TtsEngine for FakeSynth {
    fn engine_id(&self) -> &'static str {
        "fake"
    }
    fn display_name(&self) -> &'static str {
        "Fake"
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
    async fn synthesize(&self, _text: &str, voice_id: Option<&str>, _language: Option<&str>) -> Result<Vec<u8>, TtsError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.voices.lock().push(voice_id.map(str::to_string));
        if let Some(h) = &self.barge {
            h.request_stop();
        }
        Ok(self.audio.clone())
    }
}

struct Tts {
    env: TestEnv,
    manager: TtsManager,
}

/// Isolated manager: temp dirs, throwaway vault, Piper executable forced
/// absent, Deepgram + Sarvam at `base` (or a dead port).
fn manager_at(base: Option<&str>) -> Tts {
    let env = TestEnv::new();
    let endpoints = base.map(Endpoints::all_at).unwrap_or_else(dead_endpoints);
    let piper = Arc::new(PiperEngine::new(&env.cfg, &endpoints));
    piper.set_binary_override(Some(None));
    let deepgram = Arc::new(DeepgramEngine::new(env.vault.clone(), &endpoints));
    let mut sarvam = SarvamTtsEngine::new(env.cfg.clone(), env.vault.clone()).without_env_keys();
    if let Some(b) = base {
        sarvam = sarvam.with_tts_url(&format!("{b}/sarvam/tts"));
    }
    let manager = TtsManager::with_engines(
        &env.cfg.paths.data_dir,
        &env.cfg.paths.tts_config_file,
        env.vault.clone(),
        piper,
        deepgram,
        Arc::new(sarvam),
    );
    Tts { env, manager }
}

fn fake_piper_exe() -> PathBuf {
    let exe = std::env::current_exe().expect("current exe");
    let debug_dir = exe.parent().and_then(Path::parent).expect("target profile dir");
    let name = if cfg!(windows) { "fake_piper.exe" } else { "fake_piper" };
    let p = debug_dir.join("examples").join(name);
    assert!(p.is_file(), "fake piper not built at {} (cargo test builds examples)", p.display());
    p
}

fn install_voice(dir: &Path, voice_id: &str, sample_rate: u32) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join(format!("{voice_id}.onnx")), vec![7u8; 2048]).unwrap();
    std::fs::write(
        dir.join(format!("{voice_id}.onnx.json")),
        json!({"audio": {"sample_rate": sample_rate}}).to_string(),
    )
    .unwrap();
}

#[derive(Default, Clone)]
struct DgSeen {
    auth: Vec<String>,
    query: Vec<HashMap<String, String>>,
    body: Vec<Value>,
}

/// Mock Deepgram `/speak`: `status` + `body`, optional barge-in during the request.
fn deepgram_router(status: StatusCode, body: Vec<u8>, seen: Arc<Mutex<DgSeen>>, barge: Option<TtsStopHandle>) -> Router {
    Router::new().route(
        "/deepgram/v1/speak",
        post(move |headers: HeaderMap, Query(q): Query<HashMap<String, String>>, Json(b): Json<Value>| {
            let seen = seen.clone();
            let body = body.clone();
            let barge = barge.clone();
            async move {
                {
                    let mut s = seen.lock();
                    s.auth.push(headers.get("authorization").and_then(|v| v.to_str().ok()).unwrap_or("").to_string());
                    s.query.push(q);
                    s.body.push(b);
                }
                if let Some(h) = barge {
                    h.request_stop();
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                (status, body)
            }
        }),
    )
}

// ------------------------------------------------------- test_tts_manager.py

#[test]
fn piper_engine_catalog_and_availability() {
    let t = manager_at(None);
    let voices = t.manager.piper.get_available_voices();
    assert_eq!(voices.len(), PIPER_VOICE_CATALOG.len());
    assert!(voices.iter().any(|v| v["id"] == "en_US-lessac-medium"));
    assert!(voices.iter().any(|v| v["id"] == "en_US-amy-medium"));
    for k in ["id", "name", "language", "gender", "quality", "size_mb", "downloaded", "is_default", "download_status", "progress_percent"] {
        assert!(voices[0].get(k).is_some(), "voice missing {k}");
    }
    assert!(!t.manager.piper.is_voice_downloaded("en_US-lessac-medium"));
    assert_eq!(voices[0]["download_status"], "not_downloaded");
    assert_eq!(voices[0]["progress_percent"], 0);
}

#[test]
fn deepgram_engine_voices_and_status() {
    let t = manager_at(None);
    let voices = t.manager.deepgram.get_available_voices();
    assert_eq!(voices.len(), DEEPGRAM_AURA_VOICES.len());
    assert!(voices.iter().any(|v| v["id"] == "aura-asteria-en"));
    assert!(!t.manager.deepgram.is_available());
}

#[test]
fn tts_manager_engine_and_voice_selection() {
    let t = manager_at(None);
    let m = &t.manager;
    assert_eq!(m.preferred_engine(), "piper");
    assert_eq!(m.active_piper_voice(), "en_US-lessac-medium");

    assert_eq!(m.select_engine("deepgram").unwrap(), json!({"success": true, "preferred_engine": "deepgram"}));
    assert_eq!(m.preferred_engine(), "deepgram");
    m.select_voice("piper", "en_US-amy-medium").unwrap();
    assert_eq!(m.active_piper_voice(), "en_US-amy-medium");
    let r = m.select_voice("deepgram", "aura-luna-en").unwrap();
    assert_eq!(r, json!({"success": true, "engine": "deepgram", "active_voice": "aura-luna-en"}));
    assert_eq!(m.active_deepgram_voice(), "aura-luna-en");

    // Sarvam speaker:lang split.
    let r = m.select_voice("sarvam", "arjun:ta-IN").unwrap();
    assert_eq!(r["active_voice"], "arjun");
    assert_eq!(m.active_sarvam_voice(), "arjun");
    assert_eq!(m.active_sarvam_language(), "ta-IN");
    m.select_voice("sarvam", ":ml-IN").unwrap();
    assert_eq!(m.active_sarvam_voice(), "arjun");
    assert_eq!(m.active_sarvam_language(), "ml-IN");

    let bad = m.select_engine("espeak").unwrap_err();
    assert!(matches!(bad, TtsError::Invalid(_)));
    assert_eq!(bad.http_status(), 400);
    assert!(m.select_voice("espeak", "x").is_err());
}

#[test]
fn tts_config_json_persists_and_survives_corruption() {
    let t = manager_at(None);
    t.manager.select_engine("sarvam").unwrap();
    t.manager.select_voice("piper", "en_GB-alan-medium").unwrap();
    let file = t.env.cfg.paths.tts_config_file.clone();
    let saved: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    assert_eq!(saved["preferred_engine"], "sarvam");
    assert_eq!(saved["auto_fallback"], true);

    let reloaded = TtsManager::with_engines(
        &t.env.cfg.paths.data_dir,
        &file,
        t.env.vault.clone(),
        t.manager.piper.clone(),
        t.manager.deepgram.clone(),
        t.manager.sarvam.clone(),
    );
    assert_eq!(reloaded.preferred_engine(), "sarvam");
    assert_eq!(reloaded.active_piper_voice(), "en_GB-alan-medium");
    assert_eq!(reloaded.active_sarvam_language(), "hi-IN");

    std::fs::write(&file, "{not json").unwrap();
    let defaults = TtsManager::with_engines(
        &t.env.cfg.paths.data_dir,
        &file,
        t.env.vault.clone(),
        t.manager.piper.clone(),
        t.manager.deepgram.clone(),
        t.manager.sarvam.clone(),
    );
    assert_eq!(defaults.preferred_engine(), "piper");
}

#[tokio::test]
async fn fallback_when_deepgram_has_no_key() {
    let t = manager_at(None);
    let m = &t.manager;
    m.select_engine("deepgram").unwrap();
    assert!(!m.deepgram.is_available());
    let dummy = dummy_wav(0.1, 22050);
    let piper = FakeSynth::new(dummy.clone(), None);
    m.set_synth_override("piper", Some(piper.clone()));
    let (audio, meta) = m.synthesize("Testing talkback fallback logic", None, None, None).await.unwrap();
    assert_eq!(audio, dummy);
    assert_eq!(meta["engine_used"], "piper");
    assert_eq!(meta["fallback_triggered"], true);
    assert!(meta["fallback_reason"].as_str().unwrap().contains("No Deepgram API key"));
    assert_eq!(meta["voice_id"], "en_US-lessac-medium");
    assert!(meta["latency_ms"].as_u64().is_some());
    let lf = m.last_fallback().expect("last_fallback set");
    assert_eq!(lf["engine_used"], "piper");
    assert!(lf["timestamp"].as_f64().unwrap() > 0.0);

    let status = m.get_status();
    assert_eq!(status["effective_engine"], "piper");
    assert_eq!(status["fallback_active"], true);
    assert_eq!(status["fallback_reason"], "No Deepgram API key configured in OS Keyring");
}

#[tokio::test]
async fn fallback_when_deepgram_fails() {
    let seen = Arc::new(Mutex::new(DgSeen::default()));
    let base = spawn(deepgram_router(
        StatusCode::SERVICE_UNAVAILABLE,
        b"503 Service Unavailable: Deepgram network drop".to_vec(),
        seen.clone(),
        None,
    ))
    .await;
    let t = manager_at(Some(&base));
    let m = &t.manager;
    m.select_engine("deepgram").unwrap();
    m.vault.set_key("deepgram", "dg-test-mock-key-1234");
    assert!(m.deepgram.is_available());
    let dummy = dummy_wav(0.1, 22050);
    m.set_synth_override("piper", Some(FakeSynth::new(dummy.clone(), None)));
    let (audio, meta) = m.synthesize("Network failure test", None, None, None).await.unwrap();
    assert_eq!(audio, dummy);
    assert_eq!(meta["engine_used"], "piper");
    assert_eq!(meta["fallback_triggered"], true);
    assert!(meta["fallback_reason"].as_str().unwrap().contains("Deepgram network drop"));
    assert_eq!(m.last_fallback().unwrap()["reason"], meta["fallback_reason"]);
    assert_eq!(seen.lock().auth[0], "Token dg-test-mock-key-1234");
}

#[tokio::test]
async fn deepgram_success_path() {
    let seen = Arc::new(Mutex::new(DgSeen::default()));
    let pcm = vec![3u8; 480];
    let base = spawn(deepgram_router(StatusCode::OK, pcm.clone(), seen.clone(), None)).await;
    let t = manager_at(Some(&base));
    let m = &t.manager;
    m.vault.set_key("deepgram", "dg-test-mock-key-1234");
    let piper = FakeSynth::new(vec![], None);
    m.set_synth_override("piper", Some(piper.clone()));
    let (audio, meta) = m.synthesize("hello", Some("deepgram"), None, None).await.unwrap();
    assert_eq!(audio, pcm);
    assert_eq!(meta["engine_used"], "deepgram");
    assert_eq!(meta["fallback_triggered"], false);
    assert!(meta["fallback_reason"].is_null());
    assert_eq!(meta["voice_id"], "aura-asteria-en");
    assert_eq!(piper.calls(), 0);
    let s = seen.lock().clone();
    assert_eq!(s.query[0]["model"], "aura-asteria-en");
    assert_eq!(s.query[0]["encoding"], "linear16");
    assert_eq!(s.query[0]["sample_rate"], "24000");
    assert_eq!(s.body[0], json!({"text": "hello"}));
    let status = m.get_status();
    assert_eq!(status["deepgram"]["has_key"], true);
    let masked = status["deepgram"]["masked_key"].as_str().unwrap();
    assert!(!masked.contains("mock-key"), "status must only carry the masked key");
}

#[tokio::test]
async fn deepgram_validate_key_against_mock() {
    let router = Router::new()
        .route(
            "/deepgram/v1/projects",
            get(|headers: HeaderMap| async move {
                if headers.get("authorization").and_then(|v| v.to_str().ok()) == Some("Token good-mock-key") {
                    (StatusCode::OK, Json(json!({"projects": [{"name": "Mock", "project_id": "p1"}]})))
                } else {
                    (StatusCode::UNAUTHORIZED, Json(json!({})))
                }
            }),
        )
        .route(
            "/deepgram/v1/projects/p1/balances",
            get(|| async { Json(json!({"balances": [{"amount": 12.5, "units": "USD"}]})) }),
        );
    let base = spawn(router).await;
    let t = manager_at(Some(&base));
    let (ok, msg, meta) = t.manager.deepgram.validate_key(Some("good-mock-key")).await;
    assert!(ok, "{msg}");
    let meta = meta.unwrap();
    assert_eq!(meta["project_name"], "Mock");
    assert_eq!(meta["balance"]["amount"], 12.5);
    let (bad, msg, _) = t.manager.deepgram.validate_key(Some("bad-mock-key")).await;
    assert!(!bad);
    assert!(msg.contains("Invalid Deepgram API key"));
    let (none, msg, _) = t.manager.deepgram.validate_key(None).await;
    assert!(!none);
    assert_eq!(msg, "No Deepgram API key provided.");
}

// ------------------------------------------- test_sarvam_multilingual.py (TTS parts)

#[test]
fn sarvam_tts_unavailable_without_key() {
    let t = manager_at(None);
    let s = &t.manager.sarvam;
    assert!(!s.is_available());
    let voices = s.get_available_voices();
    assert!(!voices.is_empty());
    assert!(!serde_json::to_string(&voices).unwrap().contains(MOCK_KEY));
    let (valid, msg, meta) = s.validate_key(None);
    assert!(!valid && meta.is_none());
    assert!(msg.contains("No Sarvam API key"));
}

#[tokio::test]
async fn tts_manager_falls_back_to_piper_without_sarvam_key() {
    let t = manager_at(None);
    let m = &t.manager;
    m.select_engine("sarvam").unwrap();
    let status = m.get_status();
    assert_eq!(status["preferred_engine"], "sarvam");
    assert_eq!(status["effective_engine"], "piper");
    assert_eq!(status["sarvam"]["available"], false);
    assert!(status["sarvam"]["unavailable_reason"].as_str().is_some());
    let dummy = dummy_wav(0.1, 22050);
    m.set_synth_override("piper", Some(FakeSynth::new(dummy.clone(), None)));
    let (audio, meta) = m.synthesize("\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947}", None, None, None).await.unwrap();
    assert_eq!(audio, dummy);
    assert_eq!(meta["engine_used"], "piper");
    assert_eq!(meta["fallback_triggered"], true);
}

#[tokio::test]
async fn sarvam_tts_mock_synthesis() {
    let wav = dummy_wav(0.1, 22050);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&wav);
    let seen: Arc<Mutex<Vec<(String, Value)>>> = Arc::default();
    let router = Router::new()
        .route(
            "/sarvam/tts",
            post(|State((seen, b64)): State<(Arc<Mutex<Vec<(String, Value)>>>, String)>, headers: HeaderMap, Json(body): Json<Value>| async move {
                let key = headers.get("api-subscription-key").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
                seen.lock().push((key, body));
                Json(json!({"audios": [b64]}))
            }),
        )
        .with_state((seen.clone(), b64));
    let base = spawn(router).await;
    let t = manager_at(None);
    let engine = SarvamTtsEngine::new(t.env.cfg.clone(), t.env.vault.clone())
        .with_api_key(MOCK_KEY)
        .with_tts_url(&format!("{base}/sarvam/tts"));
    let out = engine.synthesize("namaste, aap kaise hain?", Some("meera"), Some("hi-IN")).await.unwrap();
    assert_eq!(out, wav);
    let (key, body) = seen.lock()[0].clone();
    assert_eq!(key, MOCK_KEY);
    assert_eq!(body["speaker"], "meera");
    assert_eq!(body["target_language_code"], "hi-IN");
    assert_eq!(body["model"], "bulbul:v3");
    assert_eq!(body["output_audio_codec"], "wav");

    // Through the manager with a vault key: engine_used sarvam + language.
    let t2 = manager_at(Some(&base));
    t2.manager.vault.set_key("sarvam", MOCK_KEY);
    let (audio, meta) = t2.manager.synthesize("namaste", Some("sarvam"), Some("anushka:ta-IN"), None).await.unwrap();
    assert_eq!(audio, wav);
    assert_eq!(meta["engine_used"], "sarvam");
    assert_eq!(meta["voice_id"], "anushka:ta-IN");
    assert_eq!(meta["language"], "hi-IN");
}

// --------------------------------------------------- test_tts_barge_in.py

#[test]
fn idle_stop_is_noop() {
    let t = manager_at(None);
    let res = t.manager.request_stop();
    assert_eq!(res["cancel_requested"], true);
    assert_eq!(res["synthesis_active"], false);
    assert_eq!(res["stopped"], false);
}

#[tokio::test]
async fn stale_idle_stop_never_kills_next_synthesis() {
    let t = manager_at(None);
    let dummy = dummy_wav(0.1, 22050);
    t.manager.request_stop();
    let piper = FakeSynth::new(dummy.clone(), None);
    t.manager.set_synth_override("piper", Some(piper.clone()));
    let (audio, meta) = t.manager.synthesize("hello there", None, None, None).await.unwrap();
    assert_eq!(audio, dummy);
    assert_eq!(meta["engine_used"], "piper");
    assert_eq!(piper.calls(), 1);
}

#[tokio::test]
async fn mid_synthesis_stop_cancels_piper_path() {
    let t = manager_at(None);
    let dummy = dummy_wav(0.1, 22050);
    let barging = FakeSynth::new(dummy.clone(), Some(t.manager.stop_handle()));
    t.manager.set_synth_override("piper", Some(barging));
    let err = t.manager.synthesize("long announcement text", None, None, None).await.unwrap_err();
    assert!(err.is_cancelled(), "{err}");
    assert_eq!(err.http_status(), 409);
    assert!(!t.manager.synthesis_active());
    // Flag consumed: next synthesis starts clean.
    t.manager.set_synth_override("piper", Some(FakeSynth::new(dummy.clone(), None)));
    let (audio, _) = t.manager.synthesize("next turn", None, None, None).await.unwrap();
    assert_eq!(audio, dummy);
}

#[tokio::test]
async fn mid_synthesis_stop_cancels_deepgram_path() {
    // Bind first so the mock can hold the manager's stop handle.
    let (listener, base) = bind().await;
    let t = manager_at(Some(&base));
    let seen = Arc::new(Mutex::new(DgSeen::default()));
    serve(
        listener,
        deepgram_router(StatusCode::OK, dummy_wav(0.1, 22050), seen.clone(), Some(t.manager.stop_handle())),
    );
    t.manager.select_engine("deepgram").unwrap();
    t.manager.vault.set_key("deepgram", "dg-test-mock-key-1234");
    assert!(t.manager.deepgram.is_available());
    let piper = FakeSynth::new(vec![], None);
    t.manager.set_synth_override("piper", Some(piper.clone()));
    let err = t.manager.synthesize("cloud announcement", None, None, None).await.unwrap_err();
    assert!(err.is_cancelled(), "{err}");
    assert_eq!(piper.calls(), 0);
    assert!(!t.manager.synthesis_active());
    assert_eq!(seen.lock().auth.len(), 1);
}

#[tokio::test]
async fn normal_synthesis_unaffected() {
    let t = manager_at(None);
    let dummy = dummy_wav(0.1, 22050);
    t.manager.set_synth_override("piper", Some(FakeSynth::new(dummy.clone(), None)));
    let (audio, meta) = t.manager.synthesize("routine talkback", None, None, None).await.unwrap();
    assert_eq!(audio, dummy);
    assert_eq!(meta["fallback_triggered"], false);
    assert!(t.manager.last_fallback().is_none());
    assert!(!t.manager.synthesis_active());
}

#[test]
fn piper_chunk_loop_checks_stop_between_chunks() {
    let chunks = || (0..3).map(|_| [1u8, 2u8].repeat(160)).collect::<Vec<_>>();
    let stopped = TtsStopState::default();
    stopped.request_stop();
    let err = pcm_chunks_to_wav(chunks(), 22050, Some(&stopped)).unwrap_err();
    assert!(err.is_cancelled());
    assert!(!stopped.stop_pending(), "cancel consumes the flag");

    let clear = TtsStopState::default();
    let wav = pcm_chunks_to_wav(chunks(), 22050, Some(&clear)).unwrap();
    let (ch, rate, len) = wav_header(&wav);
    assert_eq!(ch, 1);
    assert_eq!(rate, 22050);
    assert!(len > 0);
}

#[test]
fn tts_stop_result_shape() {
    let s = TtsStopState::default();
    let r = s.request_stop();
    let keys: Vec<&String> = r.as_object().unwrap().keys().collect();
    assert_eq!(keys.len(), 3);
    for k in ["cancel_requested", "synthesis_active", "stopped"] {
        assert!(r.get(k).is_some());
    }
}

// --------------------------------------------------- Piper subprocess + downloads

#[tokio::test]
async fn piper_unavailable_reports_clear_status_and_fails_honestly() {
    let t = manager_at(None);
    let p = &t.manager.piper;
    assert!(!p.is_available());
    let reason = p.unavailable_reason().unwrap();
    assert!(reason.contains("Piper executable not found"), "{reason}");
    let status = t.manager.get_status();
    assert_eq!(status["piper"]["available"], false);
    assert_eq!(status["piper"]["is_local"], true);
    assert!(status["piper"]["unavailable_reason"].as_str().unwrap().contains("Piper executable not found"));
    assert_eq!(status["piper"]["downloaded_voices"], json!([]));
    assert!(status["piper"]["models_dir"].as_str().is_some());

    let err = t.manager.synthesize("hello", None, None, None).await.unwrap_err();
    assert!(matches!(err, TtsError::Failed(_)));
    assert!(err.to_string().starts_with("All TTS synthesis options failed. Piper error:"), "{err}");
}

#[tokio::test]
async fn piper_subprocess_renders_wav() {
    let t = manager_at(None);
    let p = &t.manager.piper;
    p.set_binary_override(Some(Some(fake_piper_exe())));
    assert!(!p.is_available(), "binary alone is not enough without a voice");
    assert!(p.unavailable_reason().unwrap().contains("No Piper voice downloaded"));
    install_voice(&p.models_dir, "en_US-lessac-medium", 16000);
    assert!(p.is_available());
    assert!(p.unavailable_reason().is_none());

    let wav = p.synthesize("hello world", None, None).await.unwrap();
    let (ch, rate, len) = wav_header(&wav);
    assert_eq!((ch, rate, len), (1, 16000, 4410));

    // Missing voice falls back to the downloaded default voice.
    let wav2 = p.synthesize("hello", Some("en_US-amy-medium"), None).await.unwrap();
    assert_eq!(wav_header(&wav2).1, 16000);

    // Through the manager: engine_used piper, the WAV comes back as-is.
    let (audio, meta) = t.manager.synthesize("talkback", None, None, None).await.unwrap();
    assert_eq!(wav_header(&audio).2, 4410);
    assert_eq!(meta["engine_used"], "piper");
    let status = t.manager.get_status();
    assert_eq!(status["piper"]["available"], true);
    assert_eq!(status["piper"]["downloaded_voices"], json!(["en_US-lessac-medium"]));

    let err = p.synthesize("please FAIL now", None, None).await.unwrap_err();
    assert!(err.to_string().contains("synthetic failure requested"), "{err}");
}

#[tokio::test]
async fn piper_barge_in_kills_slow_render() {
    let t = Arc::new(manager_at(None));
    t.manager.piper.set_binary_override(Some(Some(fake_piper_exe())));
    install_voice(&t.manager.piper.models_dir, "en_US-lessac-medium", 22050);
    let stop = t.manager.stop_handle();
    let t2 = t.clone();
    let started = Instant::now();
    let task = tokio::spawn(async move { t2.manager.synthesize("a SLOW announcement", None, None, None).await });
    for _ in 0..50 {
        if stop.synthesis_active() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    let r = stop.request_stop();
    assert_eq!(r["synthesis_active"], true);
    assert_eq!(r["stopped"], true);
    let err = task.await.unwrap().unwrap_err();
    assert!(err.is_cancelled(), "{err}");
    assert!(started.elapsed() < Duration::from_millis(1800), "render was not aborted early");
    assert!(!t.manager.synthesis_active());
}

#[test]
fn piper_binary_resolution_order() {
    let tmp = tempfile::tempdir().unwrap();
    let name = if cfg!(windows) { "piper.exe" } else { "piper" };
    let env_bin = tmp.path().join("custom-piper-bin");
    std::fs::write(&env_bin, b"x").unwrap();
    let path_dir = tmp.path().join("on-path");
    std::fs::create_dir_all(&path_dir).unwrap();
    std::fs::write(path_dir.join(name), b"x").unwrap();
    let models = tmp.path().join("models");
    std::fs::create_dir_all(&models).unwrap();
    std::fs::write(models.join(name), b"x").unwrap();
    let path_var = std::env::join_paths([path_dir.clone()]).unwrap();
    let empty_path = std::env::join_paths([tmp.path().join("nothing-here")]).unwrap();

    assert_eq!(resolve_piper_binary(Some(env_bin.to_str().unwrap()), Some(&path_var), &models), Some(env_bin.clone()));
    assert_eq!(resolve_piper_binary(None, Some(&path_var), &models), Some(path_dir.join(name)));
    assert_eq!(resolve_piper_binary(Some("  "), Some(&empty_path), &models), Some(models.join(name)));
    let missing_env = tmp.path().join("missing").to_string_lossy().to_string();
    assert_eq!(resolve_piper_binary(Some(&missing_env), Some(&empty_path), &models), Some(models.join(name)));
    assert_eq!(resolve_piper_binary(None, Some(&empty_path), &tmp.path().join("none")), None);
}

#[tokio::test]
async fn piper_voice_download_with_status() {
    let onnx = vec![9u8; 4096];
    let onnx2 = onnx.clone();
    let router = Router::new()
        .route(
            "/piper-voices/en/en_US/amy/medium/en_US-amy-medium.onnx.json",
            get(|| async { Json(json!({"audio": {"sample_rate": 22050}})) }),
        )
        .route("/piper-voices/en/en_US/amy/medium/en_US-amy-medium.onnx", get(move || {
            let b = onnx2.clone();
            async move { b }
        }));
    let base = spawn(router).await;
    let t = manager_at(Some(&base));
    let p = &t.manager.piper;
    assert_eq!(
        p.get_download_status("en_US-amy-medium"),
        json!({"status": "not_downloaded", "progress": 0, "downloaded": false})
    );
    assert!(p.download_voice("en_US-amy-medium").await.unwrap());
    assert!(p.is_voice_downloaded("en_US-amy-medium"));
    assert_eq!(p.get_download_status("en_US-amy-medium"), json!({"status": "ready", "progress": 100, "downloaded": true}));
    assert_eq!(std::fs::read(p.models_dir.join("en_US-amy-medium.onnx")).unwrap(), onnx);
    assert!(!p.models_dir.join("en_US-amy-medium.tmp").exists());
    let v = p.get_available_voices().into_iter().find(|v| v["id"] == "en_US-amy-medium").unwrap();
    assert_eq!(v["downloaded"], true);
    assert_eq!(v["download_status"], "ready");
    assert_eq!(v["progress_percent"], 100);

    // Not in the mock: HTTP 404 -> status error, no partial model left behind.
    assert!(!p.download_voice("en_US-ryan-medium").await.unwrap());
    let st = p.get_download_status("en_US-ryan-medium");
    assert_eq!(st["status"], "error");
    assert_eq!(st["progress"], 0);
    assert!(st["error"].as_str().unwrap().contains("HTTP 404"));
    assert!(!p.models_dir.join("en_US-ryan-medium.onnx").exists());

    let unknown = p.download_voice("xx_XX-nobody-low").await.unwrap_err();
    assert!(matches!(unknown, TtsError::Invalid(_)));
    assert!(unknown.to_string().contains("Unknown Piper voice ID"));
}

#[test]
fn voices_listing_shape() {
    let t = manager_at(None);
    let v = t.manager.voices_json();
    assert_eq!(v["preferred_engine"], "piper");
    assert_eq!(v["piper"]["voices"].as_array().unwrap().len(), 4);
    assert_eq!(v["deepgram"]["voices"].as_array().unwrap().len(), 12);
    assert_eq!(v["sarvam"]["voices"].as_array().unwrap().len(), 40);
    assert_eq!(v["sarvam"]["languages"].as_array().unwrap().len(), 11);
    assert_eq!(v["sarvam"]["active_voice"], "meera");
    assert_eq!(v["sarvam"]["active_language"], "hi-IN");
}
