//! Shared test helpers: isolated config/vault in a temp dir and local mock servers.
//! Every URL defaults to a dead local port, so nothing can reach a real API.
#![allow(dead_code)]
use std::path::PathBuf;
use std::sync::Arc;
use voice_config::{Config, CredentialVault};
use voice_engines::transcription::{
    GroqWhisperEngine, MacOSNativeEngine, ModelApiEngine, RegistryParts, SarvamEngine, WindowsLocalEngine,
};
use voice_engines::Endpoints;

/// Nothing listens here (TCP discard port); requests fail fast.
pub const DEAD: &str = "http://127.0.0.1:9";
pub const MOCK_KEY: &str = "mock-test-key-sarvam-p29";

pub struct TestEnv {
    pub tmp: tempfile::TempDir,
    pub cfg: Arc<Config>,
    pub vault: Arc<CredentialVault>,
}

impl TestEnv {
    pub fn new() -> Self {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().to_path_buf();
        let mut cfg = Config::for_dirs(&base, &base.join("data"));
        cfg.sarvam_api_key = String::new();
        cfg.openai_api_key = String::new();
        cfg.sarvam_stt_url = format!("{DEAD}/stt");
        cfg.sarvam_tts_url = format!("{DEAD}/tts");
        cfg.local_parakeet_dir = base.join("models").join("parakeet");
        cfg.local_piper_dir = base.join("models").join("piper");
        cfg.local_whisper_model = base.join("models").join("whisper.bin");
        cfg.local_only_mode = true;
        let service = format!("test-voice-engines-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        let vault = CredentialVault::with_service(&cfg.paths.data_dir, &service);
        vault.disable_keyring();
        Self { tmp, cfg: Arc::new(cfg), vault: Arc::new(vault) }
    }

    pub fn path(&self, rel: &str) -> PathBuf {
        self.tmp.path().join(rel)
    }

    /// Registry parts with every cloud engine pointed at `endpoints` and key
    /// env vars ignored (vault-only state).
    pub fn parts(&self, endpoints: &Endpoints) -> RegistryParts {
        RegistryParts {
            windows_local: Arc::new(WindowsLocalEngine::from_config(&self.cfg)),
            macos_native: Arc::new(MacOSNativeEngine::from_config(&self.cfg)),
            model_api: Arc::new(ModelApiEngine::from_config(&self.cfg, endpoints)),
            sarvam: Arc::new(SarvamEngine::new(self.cfg.clone(), self.vault.clone(), endpoints).without_env_keys()),
            groq_whisper: Arc::new(
                GroqWhisperEngine::new(self.cfg.clone(), self.vault.clone(), endpoints).without_env_key(),
            ),
        }
    }
}

pub fn dead_endpoints() -> Endpoints {
    let mut e = Endpoints::all_at(DEAD);
    e.sarvam_realtime_url = Some("ws://127.0.0.1:9/ws".into());
    e
}

/// Bind a local listener first (so its URL can be wired into engines), serve later.
pub async fn bind() -> (tokio::net::TcpListener, String) {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = l.local_addr().expect("addr");
    (l, format!("http://{addr}"))
}

pub fn serve(listener: tokio::net::TcpListener, router: axum::Router) {
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
}

pub async fn spawn(router: axum::Router) -> String {
    let (l, url) = bind().await;
    serve(l, router);
    url
}

/// Mono 16-bit silent WAV (Python `create_dummy_wav`).
pub fn dummy_wav(duration_s: f64, sample_rate: u32) -> Vec<u8> {
    let n = (duration_s * sample_rate as f64) as usize;
    voice_engines::wav_from_pcm16(&vec![0u8; n * 2], sample_rate, 1)
}

/// `(channels, sample_rate, data_len)` from a canonical 44-byte WAV header.
pub fn wav_header(wav: &[u8]) -> (u16, u32, u32) {
    assert!(wav.len() >= 44 && &wav[0..4] == b"RIFF" && &wav[8..12] == b"WAVE", "not a WAV");
    let ch = u16::from_le_bytes([wav[22], wav[23]]);
    let rate = u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]);
    let len = u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]);
    (ch, rate, len)
}
