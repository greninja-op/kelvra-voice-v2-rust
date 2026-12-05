//! Per-session streaming: windows_local growing-buffer re-decode, Groq
//! incremental re-decode (WAV upload, one request in flight, rate limit,
//! full-audio final), the local-only gate and shared-engine leases.
//! Every network hop goes to a local mock server; keys are obvious fakes.
mod common;

use axum::extract::Multipart;
use axum::routing::post;
use axum::{Json, Router};
use common::*;
use parking_lot::Mutex;
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use voice_engines::streaming::PCM_BYTES_PER_SEC;
use voice_engines::transcription::local_backends::LocalBackendKind;
use voice_engines::transcription::{EngineRegistry, LocalAsrBackend, SarvamEngine, TranscriptionEngine, WindowsLocalEngine};
use voice_engines::{StreamOpenError, TranscriberEngine};

const WORDS: [&str; 8] = ["the", "quick", "brown", "fox", "jumps", "over", "the", "dog"];

/// One word per second of audio: successive decodes of the same growing
/// utterance return growing prefixes of one sentence.
struct PrefixBackend {
    calls: Mutex<Vec<usize>>,
}

impl LocalAsrBackend for PrefixBackend {
    fn name(&self) -> String {
        "prefix".into()
    }
    fn kind(&self) -> LocalBackendKind {
        LocalBackendKind::Other
    }
    fn transcribe(&self, samples_16k: &[f32]) -> anyhow::Result<String> {
        self.calls.lock().push(samples_16k.len());
        let n = (samples_16k.len() / 16_000).min(WORDS.len());
        Ok(WORDS[..n].join(" "))
    }
}

fn words_for_bytes(pcm_bytes: usize) -> String {
    let n = (pcm_bytes / PCM_BYTES_PER_SEC).min(WORDS.len());
    WORDS[..n].join(" ")
}

/// 100 ms of a 440 Hz tone (voiced audio for the cloud energy gate).
fn tone_frame() -> Vec<u8> {
    (0..1600)
        .flat_map(|i| {
            let v = (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 16_000.0).sin() * 8000.0;
            (v as i16).to_le_bytes()
        })
        .collect()
}

#[tokio::test]
async fn windows_local_stream_confirmed_prefix_grows_over_same_utterance() {
    let backend = Arc::new(PrefixBackend { calls: Mutex::new(Vec::new()) });
    let engine = WindowsLocalEngine::with_backend(backend.clone());
    let mut s = engine.open_stream(None).expect("private stream").expect("backend present");
    assert_eq!(s.streaming_type(), "chunked");
    let mut confirmed = Vec::new();
    for _ in 0..5 {
        s.feed(&vec![0u8; PCM_BYTES_PER_SEC]).await.unwrap();
        for p in s.drain_partials() {
            confirmed.push(p.confirmed().unwrap().to_string());
        }
    }
    assert_eq!(confirmed, ["", "the", "the quick", "the quick brown", "the quick brown fox"]);
    // Each decode covered the whole utterance so far, not a separate window.
    let calls = backend.calls.lock().clone();
    assert_eq!(calls, [16_000, 32_000, 48_000, 64_000, 80_000]);
    let fin = s.finish(None).await.unwrap();
    assert_eq!(fin, "the quick brown fox jumps");
    assert_eq!(*backend.calls.lock().last().unwrap(), 80_000);
}

#[tokio::test]
async fn windows_local_streams_do_not_interleave() {
    let backend = Arc::new(PrefixBackend { calls: Mutex::new(Vec::new()) });
    let engine = WindowsLocalEngine::with_backend(backend);
    let mut a = engine.open_stream(None).unwrap().unwrap();
    let mut b = engine.open_stream(None).unwrap().unwrap();
    for _ in 0..3 {
        a.feed(&vec![0u8; PCM_BYTES_PER_SEC]).await.unwrap();
    }
    b.feed(&vec![0u8; PCM_BYTES_PER_SEC]).await.unwrap();
    assert_eq!(a.finish(None).await.unwrap(), "the quick brown");
    assert_eq!(b.finish(None).await.unwrap(), "the");
}

#[tokio::test]
async fn windows_local_without_model_cannot_open_stream() {
    let engine = WindowsLocalEngine::unavailable("No local speech model available: test");
    let err = engine.open_stream(None).unwrap().err().unwrap().to_string();
    assert!(err.contains("No local speech model"));
}

// ---------------------------------------------------------------- Groq re-decode

#[derive(Default)]
struct GroqMock {
    uploads: Mutex<Vec<(Option<String>, Vec<u8>)>>,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
}

async fn groq_mock(delay: Duration) -> (String, Arc<GroqMock>) {
    let mock = Arc::new(GroqMock::default());
    let m2 = mock.clone();
    let router = Router::new().route(
        "/groq/openai/v1/audio/transcriptions",
        post(move |mut mp: Multipart| {
            let m = m2.clone();
            async move {
                let now = m.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                m.max_in_flight.fetch_max(now, Ordering::SeqCst);
                let mut file = Vec::new();
                let mut mime = None;
                while let Ok(Some(field)) = mp.next_field().await {
                    if field.name() == Some("file") {
                        mime = field.content_type().map(str::to_string);
                        file = field.bytes().await.unwrap_or_default().to_vec();
                    }
                }
                tokio::time::sleep(delay).await;
                let pcm_len = file.len().saturating_sub(44);
                m.uploads.lock().push((mime, file));
                m.in_flight.fetch_sub(1, Ordering::SeqCst);
                Json(json!({"text": words_for_bytes(pcm_len), "duration": pcm_len as f64 / 32000.0}))
            }
        }),
    );
    (spawn(router).await, mock)
}

fn groq_facade(env: &TestEnv, base: &str, local_only: bool) -> TranscriberEngine {
    let parts = env.parts(&voice_engines::Endpoints::all_at(base));
    env.vault.set_key("groq", "gsk_mock_test_key_0000");
    parts.groq_whisper.set_redecode_interval(Duration::from_millis(300));
    TranscriberEngine::new(&env.cfg, Arc::new(EngineRegistry::from_parts(parts, "groq_whisper"))).with_local_only(local_only)
}

#[tokio::test]
async fn groq_redecode_uploads_wav_one_in_flight_rate_limited_and_final_is_full_audio() {
    let (base, mock) = groq_mock(Duration::from_millis(120)).await;
    let env = TestEnv::new();
    let f = groq_facade(&env, &base, false);
    let mut s = f.open_stream(None, None).await.expect("redecode stream");
    assert_eq!(s.engine_id(), "groq_whisper");
    assert_eq!(s.streaming_type(), "redecode");
    assert!(s.is_cloud());

    let started = Instant::now();
    let mut confirmed: Vec<String> = Vec::new();
    let mut fed = 0usize;
    for _ in 0..30 {
        let frame = tone_frame();
        fed += frame.len();
        s.feed(&frame).await.unwrap();
        for p in s.drain_partials() {
            confirmed.push(p.confirmed().unwrap().to_string());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    tokio::time::sleep(Duration::from_millis(250)).await;
    for p in s.drain_partials() {
        confirmed.push(p.confirmed().unwrap().to_string());
    }
    let elapsed = started.elapsed();
    let partial_uploads = mock.uploads.lock().len();
    assert!(partial_uploads >= 2, "expected re-decodes, got {partial_uploads}");
    let max_allowed = (elapsed.as_millis() / 300) as usize + 1;
    assert!(partial_uploads <= max_allowed, "{partial_uploads} requests in {elapsed:?} breaks the 300 ms rate limit");
    assert_eq!(mock.max_in_flight.load(Ordering::SeqCst), 1, "more than one request in flight");
    for (mime, file) in mock.uploads.lock().iter() {
        assert_eq!(mime.as_deref(), Some("audio/wav"));
        let (ch, rate, len) = wav_header(file);
        assert_eq!((ch, rate), (1, 16_000));
        assert_eq!(len as usize, file.len() - 44);
    }
    // The confirmed prefix grows across re-decodes of the same audio.
    for w in confirmed.windows(2) {
        assert!(w[1].starts_with(&w[0]), "{confirmed:?}");
    }
    assert!(confirmed.last().map(|c| !c.is_empty()).unwrap_or(false), "{confirmed:?}");

    let fin = s.finish(None).await.unwrap();
    assert_eq!(fin, words_for_bytes(fed));
    let uploads = mock.uploads.lock();
    let (_, last) = uploads.last().unwrap();
    assert_eq!(last.len(), 44 + fed, "final decode must cover the full utterance");
    assert!(last.starts_with(b"RIFF"));
    // Usage tracked for every request.
    let summary = f.registry.parts.groq_whisper.usage.get_summary(1);
    assert_eq!(summary["today"]["requests"].as_u64().unwrap() as usize, uploads.len());
}

#[tokio::test]
async fn groq_redecode_skips_silence_and_unchanged_audio() {
    let (base, mock) = groq_mock(Duration::from_millis(10)).await;
    let env = TestEnv::new();
    let f = groq_facade(&env, &base, false);
    let mut s = f.open_stream(None, None).await.unwrap();
    for _ in 0..10 {
        s.feed(&vec![0u8; 3200]).await.unwrap();
    }
    tokio::time::sleep(Duration::from_millis(400)).await;
    let _ = s.drain_partials();
    assert_eq!(mock.uploads.lock().len(), 0, "silence must not be uploaded for partials");
    s.cancel().await;
    assert_eq!(mock.uploads.lock().len(), 0, "cancel never uploads");
}

#[tokio::test]
async fn local_only_blocks_redecode_with_zero_egress() {
    let (base, mock) = groq_mock(Duration::from_millis(10)).await;
    let env = TestEnv::new();
    let f = groq_facade(&env, &base, true);
    f.registry.force_active_engine_id("groq_whisper");
    let err = f.open_stream(None, None).await.err().expect("blocked");
    assert!(matches!(err, StreamOpenError::LocalOnly(_)));
    assert_eq!(err.code(), "local_only");
    assert_eq!(mock.uploads.lock().len(), 0);
}

#[tokio::test]
async fn groq_end_session_wraps_raw_pcm_as_wav() {
    let (base, mock) = groq_mock(Duration::from_millis(1)).await;
    let env = TestEnv::new();
    let f = groq_facade(&env, &base, false);
    let engine = f.registry.parts.groq_whisper.clone();
    engine.start_session(None).await.unwrap();
    engine.feed_audio(&vec![0u8; 2 * PCM_BYTES_PER_SEC]).await.unwrap();
    assert_eq!(engine.end_session(None).await.unwrap(), "the quick");
    let uploads = mock.uploads.lock();
    assert_eq!(uploads[0].0.as_deref(), Some("audio/wav"));
    assert!(uploads[0].1.starts_with(b"RIFF"));
}

// ---------------------------------------------------------------- shared engines

#[tokio::test]
async fn shared_engine_second_stream_is_busy_and_cancel_never_uploads() {
    let calls = Arc::new(AtomicUsize::new(0));
    let c2 = calls.clone();
    let router = Router::new().route(
        "/stt",
        post(move || {
            let c = c2.clone();
            async move {
                c.fetch_add(1, Ordering::SeqCst);
                Json(json!({"transcript": "namaste", "language_code": "hi-IN"}))
            }
        }),
    );
    let base = spawn(router).await;
    let env = TestEnv::new();
    let mut parts = env.parts(&dead_endpoints());
    let sarvam = SarvamEngine::new(env.cfg.clone(), env.vault.clone(), &dead_endpoints())
        .without_env_keys()
        .with_api_key(MOCK_KEY)
        .with_stt_url(&format!("{base}/stt"));
    sarvam.set_realtime_enabled(Some(false));
    parts.sarvam = Arc::new(sarvam);
    let f = TranscriberEngine::new(&env.cfg, Arc::new(EngineRegistry::from_parts(parts, "sarvam"))).with_local_only(false);
    let mut a = f.open_stream(None, None).await.expect("first stream");
    let busy = f.open_stream(None, None).await.err().expect("second refused");
    assert_eq!(busy.code(), "engine_busy");
    // One-shot use of the same shared engine is refused too while it streams.
    let res = f.transcribe_audio_bytes(&dummy_wav(0.5, 16_000), "a.wav", None).await;
    assert_eq!(res["success"], false);
    a.feed(&vec![0u8; 3200]).await.unwrap();
    a.cancel().await;
    drop(a);
    assert_eq!(calls.load(Ordering::SeqCst), 0, "cancel must not upload");
    let mut b = f.open_stream(None, Some("hi-IN")).await.expect("lease released");
    b.feed(&vec![0u8; 3200]).await.unwrap();
    assert_eq!(b.finish(None).await.unwrap(), "namaste");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

// ---------------------------------------------------------------- vocabulary hint

/// Captures the `prompt` form field (the Whisper vocabulary bias) of each upload.
#[derive(Default)]
struct PromptMock {
    prompts: Mutex<Vec<Option<String>>>,
}

async fn prompt_mock() -> (String, Arc<PromptMock>) {
    let mock = Arc::new(PromptMock::default());
    let m2 = mock.clone();
    let router = Router::new().route(
        "/groq/openai/v1/audio/transcriptions",
        post(move |mut mp: Multipart| {
            let m = m2.clone();
            async move {
                let mut prompt = None;
                while let Ok(Some(field)) = mp.next_field().await {
                    if field.name() == Some("prompt") {
                        prompt = field.text().await.ok();
                    } else {
                        let _ = field.bytes().await;
                    }
                }
                m.prompts.lock().push(prompt);
                Json(json!({"text": "ok", "duration": 1.0}))
            }
        }),
    );
    (spawn(router).await, mock)
}

struct FixedHint(Option<String>);
impl voice_engines::VocabularyHint for FixedHint {
    fn hint(&self, _language: Option<&str>) -> Option<String> {
        self.0.clone()
    }
}

#[tokio::test]
async fn groq_sends_bounded_prompt_hint_and_omits_when_empty() {
    let (base, mock) = prompt_mock().await;
    let env = TestEnv::new();
    let endpoints = voice_engines::Endpoints::all_at(&base);
    let parts = env.parts(&endpoints);
    env.vault.set_key("groq", "gsk_mock_test_key_0000");
    let groq = parts.groq_whisper.clone();

    // A long hint is sent and clamped to the Whisper prompt cap.
    let long = vec!["Supabase"; 400].join(", ");
    groq.set_vocabulary_hint(Arc::new(FixedHint(Some(long))));
    groq.transcribe_with(&dummy_wav(0.3, 16_000), "a.wav", Some("en")).await.unwrap();
    {
        let p = mock.prompts.lock();
        assert_eq!(p.len(), 1);
        let sent = p[0].clone().expect("prompt field present");
        assert!(!sent.is_empty());
        assert!(sent.chars().count() <= voice_engines::MAX_HINT_CHARS, "hint not bounded: {} chars", sent.chars().count());
    }

    // An empty dictionary hint omits the field entirely.
    groq.set_vocabulary_hint(Arc::new(FixedHint(None)));
    groq.transcribe_with(&dummy_wav(0.3, 16_000), "b.wav", Some("en")).await.unwrap();
    {
        let p = mock.prompts.lock();
        assert_eq!(p.len(), 2);
        assert_eq!(p[1], None, "no prompt field when the hint is empty");
    }
}
