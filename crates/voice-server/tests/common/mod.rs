//! Shared harness for the HTTP-level suites ported from the Python tests.
//!
//! Every app gets its own temp data dir, the OS keyring is disabled, every
//! remote endpoint points at a dead local port, and the on-device ASR backend
//! is a scripted stand-in. No microphone, network or real key is touched.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{HeaderMap, Method, Request, StatusCode};
use axum::Router;
use serde_json::Value;
use tower::ServiceExt;
use voice_engines::transcription::local_backends::LocalBackendKind;
use voice_engines::transcription::LocalAsrBackend;
use voice_engines::Endpoints;
use voice_server::{build_state_with, router, AppState, StateOptions};

pub const DEAD_URL: &str = "http://127.0.0.1:9";

/// Deterministic local recogniser: always the same hypothesis.
pub struct ScriptedBackend(pub String);

impl LocalAsrBackend for ScriptedBackend {
    fn name(&self) -> String {
        "scripted-test-backend".into()
    }
    fn kind(&self) -> LocalBackendKind {
        LocalBackendKind::Other
    }
    fn transcribe(&self, _samples_16k: &[f32]) -> anyhow::Result<String> {
        Ok(self.0.clone())
    }
}

pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

pub struct TestApp {
    pub dir: tempfile::TempDir,
    pub state: Arc<AppState>,
    pub app: Router,
}

pub struct Resp {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Vec<u8>,
}

impl Resp {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| panic!("not JSON ({e}): {}", self.text()))
    }
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
    pub fn header(&self, name: &str) -> Option<String> {
        self.headers.get(name).and_then(|v| v.to_str().ok()).map(str::to_string)
    }
}

pub fn test_config(dir: &Path) -> voice_config::Config {
    std::env::set_var("KELVRA_VOICE_NO_KEYRING", "1");
    let mut cfg = voice_config::Config::for_dirs(dir, &dir.join("data"));
    cfg.local_only_mode = true;
    cfg.openai_api_key = String::new();
    cfg.sarvam_api_key = String::new();
    cfg.mobile_relay = false;
    cfg.cli_workflow_url = DEAD_URL.into();
    cfg.wake_word_enabled = false;
    cfg.vad_enabled = true;
    cfg.local_piper_dir = dir.join("piper");
    cfg.local_parakeet_dir = dir.join("parakeet");
    cfg.paths.packs_dir = workspace_root().join("packs");
    cfg.paths.static_dir = workspace_root().join("ui");
    cfg
}

/// Copy the shipped `data/*.json` (real dictionary, snippets, ...) into `data_dir`.
pub fn seed_real_data(data_dir: &Path) {
    std::fs::create_dir_all(data_dir).unwrap();
    let src = workspace_root().join("data");
    for name in ["dictionary.json", "snippets.json", "suggestions.json", "style_profiles.json", "tts_config.json"] {
        let p = src.join(name);
        if p.is_file() {
            std::fs::copy(&p, data_dir.join(name)).unwrap();
        }
    }
}

impl TestApp {
    /// Scripted local backend answering `"hello world"`, empty data dir.
    pub fn new() -> Self {
        Self::build(Some("hello world"), false)
    }

    /// Same, seeded with the shipped dictionary/snippets.
    pub fn with_real_data() -> Self {
        Self::build(Some("hello world"), true)
    }

    pub fn build(backend_text: Option<&str>, seed: bool) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let cfg = test_config(dir.path());
        if seed {
            seed_real_data(&cfg.paths.data_dir);
        }
        let opts = StateOptions {
            endpoints: Endpoints::all_at(DEAD_URL),
            local_backend: backend_text
                .map(|t| Arc::new(ScriptedBackend(t.to_string())) as Arc<dyn LocalAsrBackend>),
            native_microphone: false,
            groq_chat_url: Some(format!("{DEAD_URL}/groq/chat")),
        };
        let state = build_state_with(cfg, opts).unwrap();
        state.transcriber.select_engine("windows_local");
        let app = router(state.clone());
        Self { dir, state, app }
    }

    pub async fn send(&self, req: Request<Body>) -> Resp {
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let headers = resp.headers().clone();
        let body = to_bytes(resp.into_body(), usize::MAX).await.unwrap().to_vec();
        Resp { status, headers, body }
    }

    pub async fn get(&self, uri: &str) -> Resp {
        self.send(Request::builder().uri(uri).body(Body::empty()).unwrap()).await
    }

    pub async fn get_with(&self, uri: &str, headers: &[(&str, &str)]) -> Resp {
        let mut b = Request::builder().uri(uri);
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        self.send(b.body(Body::empty()).unwrap()).await
    }

    pub async fn post(&self, uri: &str) -> Resp {
        self.send(Request::builder().method(Method::POST).uri(uri).body(Body::empty()).unwrap()).await
    }

    pub async fn post_json(&self, uri: &str, body: Value) -> Resp {
        self.send(
            Request::builder()
                .method(Method::POST)
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
    }

    pub async fn post_bytes(&self, uri: &str, body: Vec<u8>) -> Resp {
        self.send(
            Request::builder()
                .method(Method::POST)
                .uri(uri)
                .header("content-type", "application/octet-stream")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
    }

    pub async fn delete(&self, uri: &str) -> Resp {
        self.send(Request::builder().method(Method::DELETE).uri(uri).body(Body::empty()).unwrap()).await
    }

    /// Multipart POST: `files` = (field, filename, content type, bytes).
    pub async fn post_multipart(
        &self,
        uri: &str,
        files: &[(&str, &str, &str, &[u8])],
        fields: &[(&str, &str)],
        headers: &[(&str, &str)],
    ) -> Resp {
        let boundary = "kelvraTestBoundary7MA4YWxkTrZu0gW";
        let mut body: Vec<u8> = Vec::new();
        for (name, value) in fields {
            body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes());
        }
        for (name, filename, ctype, data) in files {
            body.extend_from_slice(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\nContent-Type: {ctype}\r\n\r\n"
                )
                .as_bytes(),
            );
            body.extend_from_slice(data);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        let mut b = Request::builder()
            .method(Method::POST)
            .uri(uri)
            .header("content-type", format!("multipart/form-data; boundary={boundary}"));
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        self.send(b.body(Body::from(body)).unwrap()).await
    }
}

// ---------------------------------------------------------------- synthetic audio

pub const SR: u32 = 16000;

pub fn sine(seconds: f64, freq: f64, amplitude: f64, phase: f64) -> Vec<f64> {
    let n = (SR as f64 * seconds) as usize;
    (0..n)
        .map(|i| amplitude * (2.0 * std::f64::consts::PI * freq * i as f64 / SR as f64 + phase).sin())
        .collect()
}

pub fn silence(seconds: f64) -> Vec<f64> {
    vec![0.0; (SR as f64 * seconds) as usize]
}

pub fn pcm(samples: &[f64]) -> Vec<u8> {
    voice_audio::pcm::floats_to_pcm_bytes(samples)
}

/// 16 kHz mono PCM16 WAV of `samples`.
pub fn wav(samples: &[f64]) -> Vec<u8> {
    voice_audio::wav::encode_pcm16(&pcm(samples), SR, 1)
}

/// ~1.5 s of silence: trips the windows_local 48 KB window once.
pub fn window_pcm() -> Vec<u8> {
    vec![0u8; 48000]
}

pub fn parse_sse(body: &str) -> Vec<Value> {
    body.split("\n\n")
        .flat_map(|b| b.lines())
        .filter_map(|l| l.strip_prefix("data:"))
        .map(|d| serde_json::from_str(d.trim()).unwrap())
        .collect()
}

pub fn sid(prefix: &str) -> String {
    format!("{prefix}-{}", &uuid::Uuid::new_v4().simple().to_string()[..8])
}
