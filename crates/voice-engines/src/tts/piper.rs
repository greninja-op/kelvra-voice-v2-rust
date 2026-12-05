//! Port of `src/tts/piper_engine.py`: Piper local on-device TTS.
//!
//! Python loaded the `piper` Python package in-process. The port runs the
//! `piper` executable as a subprocess instead (no C/C++ build needed here):
//!
//! `piper --model <voice>.onnx --config <voice>.onnx.json --output_raw`
//!
//! Text goes to stdin, raw 16-bit mono PCM comes back on stdout and is wrapped
//! in a WAV container at the voice's sample rate (`audio.sample_rate` in the
//! `.onnx.json`, default 22050). The executable is found via env
//! `KELVRA_PIPER_BIN`, then `PATH`, then `<local_piper_dir>/piper(.exe)`.
//! Voices live in `local_piper_dir` as `<id>.onnx` + `<id>.onnx.json`.
//!
//! Barge-in: the stdout read loop checks the manager's stop state between
//! chunks (Python checked between Piper render chunks), and the child process
//! is killed when the synthesis future is dropped (`kill_on_drop`).
use super::{TtsEngine, TtsError, TtsStopState};
use crate::audio::wav_from_pcm16;
use crate::util::http_client;
use crate::Endpoints;
use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use voice_config::Config;

/// One catalog entry. `path` is relative to the piper-voices repository root.
#[derive(Debug, Clone, Copy)]
pub struct PiperVoiceMeta {
    pub id: &'static str,
    pub name: &'static str,
    pub language: &'static str,
    pub gender: &'static str,
    pub quality: &'static str,
    pub size_mb: f64,
    pub path: &'static str,
}

/// Same four voices as the Python `PIPER_VOICE_CATALOG`.
pub const PIPER_VOICE_CATALOG: [PiperVoiceMeta; 4] = [
    PiperVoiceMeta {
        id: "en_US-lessac-medium",
        name: "Lessac (US English - Balanced)",
        language: "en-US",
        gender: "female",
        quality: "medium",
        size_mb: 63.2,
        path: "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
    },
    PiperVoiceMeta {
        id: "en_US-amy-medium",
        name: "Amy (US English - Expressive)",
        language: "en-US",
        gender: "female",
        quality: "medium",
        size_mb: 63.2,
        path: "en/en_US/amy/medium/en_US-amy-medium.onnx",
    },
    PiperVoiceMeta {
        id: "en_US-ryan-medium",
        name: "Ryan (US English - Clear Male)",
        language: "en-US",
        gender: "male",
        quality: "medium",
        size_mb: 63.2,
        path: "en/en_US/ryan/medium/en_US-ryan-medium.onnx",
    },
    PiperVoiceMeta {
        id: "en_GB-alan-medium",
        name: "Alan (British English)",
        language: "en-GB",
        gender: "male",
        quality: "medium",
        size_mb: 63.2,
        path: "en/en_GB/alan/medium/en_GB-alan-medium.onnx",
    },
];

pub const DEFAULT_PIPER_VOICE_ID: &str = "en_US-lessac-medium";
pub const PIPER_DEFAULT_SAMPLE_RATE: u32 = 22050;
const READ_CHUNK: usize = 8192;
const RENDER_CANCEL_MESSAGE: &str = "TTS stop requested (barge-in) during Piper render.";

pub fn catalog_entry(voice_id: &str) -> Option<&'static PiperVoiceMeta> {
    PIPER_VOICE_CATALOG.iter().find(|v| v.id == voice_id)
}

fn exe_names() -> &'static [&'static str] {
    if cfg!(windows) {
        &["piper.exe", "piper"]
    } else {
        &["piper"]
    }
}

/// Executable lookup order: `KELVRA_PIPER_BIN` value, each `PATH` entry, then
/// `models_dir`. Pure so it can be tested without touching the process env.
pub fn resolve_piper_binary(env_bin: Option<&str>, path_var: Option<&OsString>, models_dir: &Path) -> Option<PathBuf> {
    if let Some(b) = env_bin.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(b);
        if p.is_file() {
            return Some(p);
        }
        tracing::warn!("KELVRA_PIPER_BIN points to a missing file: {}", p.display());
    }
    if let Some(pv) = path_var {
        for dir in std::env::split_paths(pv) {
            for name in exe_names() {
                let cand = dir.join(name);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    for name in exe_names() {
        let cand = models_dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

#[derive(Debug, Clone)]
struct DownloadTask {
    status: &'static str,
    progress: i64,
    error: Option<String>,
}

impl DownloadTask {
    fn to_json(&self) -> Value {
        json!({"status": self.status, "progress": self.progress, "error": self.error})
    }
}

/// Collect raw PCM chunks into a WAV, aborting between chunks on a pending stop
/// (Python `_sync_synthesize` chunk loop). Consumes the stop flag on abort.
pub fn pcm_chunks_to_wav<I>(chunks: I, sample_rate: u32, stop: Option<&TtsStopState>) -> Result<Vec<u8>, TtsError>
where
    I: IntoIterator<Item = Vec<u8>>,
{
    let mut pcm = Vec::new();
    for chunk in chunks {
        if let Some(s) = stop {
            if s.stop_pending() {
                s.clear();
                return Err(TtsError::Cancelled(RENDER_CANCEL_MESSAGE.into()));
            }
        }
        pcm.extend_from_slice(&chunk);
    }
    Ok(wav_from_pcm16(&pcm, sample_rate, 1))
}

pub struct PiperEngine {
    pub models_dir: PathBuf,
    pub default_voice_id: String,
    binary_override: Mutex<Option<Option<PathBuf>>>,
    voices_base: String,
    client: reqwest::Client,
    download_tasks: Mutex<HashMap<String, DownloadTask>>,
}

impl PiperEngine {
    pub fn new(cfg: &Config, endpoints: &Endpoints) -> Self {
        Self::with_models_dir(&cfg.local_piper_dir, endpoints)
            .with_default_voice(&cfg.default_piper_voice)
    }

    pub fn with_models_dir(models_dir: &Path, endpoints: &Endpoints) -> Self {
        let _ = std::fs::create_dir_all(models_dir);
        Self {
            models_dir: models_dir.to_path_buf(),
            default_voice_id: DEFAULT_PIPER_VOICE_ID.to_string(),
            binary_override: Mutex::new(None),
            voices_base: endpoints.piper_voices_base.trim_end_matches('/').to_string(),
            client: http_client(),
            download_tasks: Mutex::new(HashMap::new()),
        }
    }

    fn with_default_voice(mut self, voice: &str) -> Self {
        if !voice.trim().is_empty() {
            self.default_voice_id = voice.trim().to_string();
        }
        self
    }

    /// Fix the executable (`Some(path)`), force "not installed" (`Some(None)`),
    /// or go back to normal lookup (`None`). Tests use this instead of env vars.
    pub fn set_binary_override(&self, binary: Option<Option<PathBuf>>) {
        *self.binary_override.lock() = binary;
    }

    /// The `piper` executable that would be run, if any.
    pub fn binary_path(&self) -> Option<PathBuf> {
        if let Some(o) = self.binary_override.lock().clone() {
            return o.filter(|p| p.is_file());
        }
        let env_bin = std::env::var("KELVRA_PIPER_BIN").ok();
        let path_var = std::env::var_os("PATH");
        resolve_piper_binary(env_bin.as_deref(), path_var.as_ref(), &self.models_dir)
    }

    /// `(onnx_path, json_path)` for a voice id.
    pub fn get_voice_paths(&self, voice_id: &str) -> (PathBuf, PathBuf) {
        (
            self.models_dir.join(format!("{voice_id}.onnx")),
            self.models_dir.join(format!("{voice_id}.onnx.json")),
        )
    }

    pub fn is_voice_downloaded(&self, voice_id: &str) -> bool {
        let (onnx, json_file) = self.get_voice_paths(voice_id);
        json_file.is_file() && std::fs::metadata(&onnx).map(|m| m.is_file() && m.len() > 1000).unwrap_or(false)
    }

    fn any_voice_downloaded(&self) -> bool {
        PIPER_VOICE_CATALOG.iter().any(|v| self.is_voice_downloaded(v.id))
    }

    /// Why Piper cannot synthesize right now, or `None` when it can.
    pub fn unavailable_reason(&self) -> Option<String> {
        if self.binary_path().is_none() {
            return Some(format!(
                "Piper executable not found (set KELVRA_PIPER_BIN, add piper to PATH, or place piper{} in {}).",
                if cfg!(windows) { ".exe" } else { "" },
                self.models_dir.display()
            ));
        }
        if !self.any_voice_downloaded() {
            return Some(format!("No Piper voice downloaded in {}.", self.models_dir.display()));
        }
        None
    }

    /// Body of `GET /api/tts/piper/download/status?voice_id=`.
    pub fn get_download_status(&self, voice_id: &str) -> Value {
        if self.is_voice_downloaded(voice_id) {
            return json!({"status": "ready", "progress": 100, "downloaded": true});
        }
        match self.download_tasks.lock().get(voice_id) {
            Some(t) => t.to_json(),
            None => json!({"status": "not_downloaded", "progress": 0, "downloaded": false}),
        }
    }

    fn set_task(&self, voice_id: &str, status: &'static str, progress: i64, error: Option<String>) {
        self.download_tasks
            .lock()
            .insert(voice_id.to_string(), DownloadTask { status, progress, error });
    }

    fn set_progress(&self, voice_id: &str, progress: i64) {
        if let Some(t) = self.download_tasks.lock().get_mut(voice_id) {
            t.progress = progress;
        }
    }

    /// Download `<id>.onnx.json` then stream `<id>.onnx` (progress 5..99, then 100).
    /// `Err(Invalid)` for an unknown id; `Ok(false)` when the download failed
    /// (status becomes `error`). Server route: `POST /api/tts/piper/download`.
    pub async fn download_voice(&self, voice_id: &str) -> Result<bool, TtsError> {
        let Some(meta) = catalog_entry(voice_id) else {
            return Err(TtsError::Invalid(format!("Unknown Piper voice ID: {voice_id}")));
        };
        if self.is_voice_downloaded(voice_id) {
            return Ok(true);
        }
        {
            let mut tasks = self.download_tasks.lock();
            if tasks.get(voice_id).map(|t| t.status == "downloading").unwrap_or(false) {
                tracing::info!("Voice {voice_id} already downloading.");
                return Ok(true);
            }
            tasks.insert(voice_id.to_string(), DownloadTask { status: "downloading", progress: 0, error: None });
        }
        let (onnx_file, json_file) = self.get_voice_paths(voice_id);
        let temp_onnx = onnx_file.with_extension("tmp");
        tracing::info!("Starting download for Piper voice {voice_id}...");
        match self.download_inner(voice_id, meta, &onnx_file, &json_file, &temp_onnx).await {
            Ok(()) => {
                self.set_task(voice_id, "ready", 100, None);
                tracing::info!("Successfully downloaded Piper voice {voice_id} to {}", onnx_file.display());
                Ok(true)
            }
            Err(e) => {
                tracing::error!("Failed to download voice {voice_id}: {e}");
                self.set_task(voice_id, "error", 0, Some(e.clone()));
                let _ = std::fs::remove_file(&onnx_file);
                let _ = std::fs::remove_file(&temp_onnx);
                Ok(false)
            }
        }
    }

    async fn download_inner(
        &self,
        voice_id: &str,
        meta: &PiperVoiceMeta,
        onnx_file: &Path,
        json_file: &Path,
        temp_onnx: &Path,
    ) -> Result<(), String> {
        let onnx_url = format!("{}/{}", self.voices_base, meta.path);
        let json_url = format!("{onnx_url}.json");
        let timeout = Duration::from_secs(120);

        let resp = self.client.get(&json_url).timeout(timeout).send().await.map_err(|e| e.without_url().to_string())?;
        let status = resp.status().as_u16();
        if status != 200 {
            return Err(format!("Failed to fetch {json_url} (HTTP {status})"));
        }
        let body = resp.bytes().await.map_err(|e| e.without_url().to_string())?;
        tokio::fs::write(json_file, &body).await.map_err(|e| e.to_string())?;
        self.set_progress(voice_id, 5);

        let mut resp = self.client.get(&onnx_url).timeout(timeout).send().await.map_err(|e| e.without_url().to_string())?;
        let status = resp.status().as_u16();
        if status != 200 {
            return Err(format!("Failed to fetch {onnx_url} (HTTP {status})"));
        }
        let total = resp.content_length().unwrap_or(0);
        let mut downloaded: u64 = 0;
        let mut f = tokio::fs::File::create(temp_onnx).await.map_err(|e| e.to_string())?;
        while let Some(chunk) = resp.chunk().await.map_err(|e| e.without_url().to_string())? {
            if chunk.is_empty() {
                continue;
            }
            f.write_all(&chunk).await.map_err(|e| e.to_string())?;
            downloaded += chunk.len() as u64;
            if total > 0 {
                let pct = (5.0 + (downloaded as f64 / total as f64) * 95.0) as i64;
                self.set_progress(voice_id, pct.min(99));
            }
        }
        f.flush().await.map_err(|e| e.to_string())?;
        drop(f);
        tokio::fs::rename(temp_onnx, onnx_file).await.map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Sample rate from `<id>.onnx.json` (`audio.sample_rate`), default 22050.
    pub fn voice_sample_rate(&self, voice_id: &str) -> u32 {
        let (_, json_file) = self.get_voice_paths(voice_id);
        std::fs::read(&json_file)
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .and_then(|v| v.get("audio").and_then(|a| a.get("sample_rate")).and_then(Value::as_u64))
            .map(|r| r as u32)
            .filter(|r| *r > 0)
            .unwrap_or(PIPER_DEFAULT_SAMPLE_RATE)
    }

    /// Python voice selection: missing voice -> default voice if downloaded,
    /// else download the requested voice.
    async fn resolve_voice(&self, voice_id: Option<&str>) -> Result<String, TtsError> {
        let mut v_id = voice_id.filter(|v| !v.is_empty()).unwrap_or(&self.default_voice_id).to_string();
        if !self.is_voice_downloaded(&v_id) {
            if v_id != self.default_voice_id && self.is_voice_downloaded(&self.default_voice_id) {
                v_id = self.default_voice_id.clone();
            } else if !self.download_voice(&v_id).await? {
                return Err(TtsError::Failed(format!(
                    "Piper voice model {v_id} is not available and download failed."
                )));
            }
        }
        Ok(v_id)
    }

    /// Run the piper executable and return WAV bytes.
    pub async fn synthesize_with_stop(
        &self,
        text: &str,
        voice_id: Option<&str>,
        stop: Option<&TtsStopState>,
    ) -> Result<Vec<u8>, TtsError> {
        // Checked before any download: without the executable a voice download
        // could never produce audio.
        let Some(bin) = self.binary_path() else {
            return Err(TtsError::Failed(self.unavailable_reason().unwrap_or_else(|| "Piper unavailable.".into())));
        };
        let v_id = self.resolve_voice(voice_id).await?;
        let (onnx, json_file) = self.get_voice_paths(&v_id);
        let sample_rate = self.voice_sample_rate(&v_id);

        let mut child = tokio::process::Command::new(&bin)
            .arg("--model")
            .arg(&onnx)
            .arg("--config")
            .arg(&json_file)
            .arg("--output_raw")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| TtsError::Failed(format!("Could not start Piper executable {}: {e}", bin.display())))?;

        let mut stdin = child.stdin.take().ok_or_else(|| TtsError::Failed("Piper stdin unavailable.".into()))?;
        let mut stdout = child.stdout.take().ok_or_else(|| TtsError::Failed("Piper stdout unavailable.".into()))?;
        let stderr = child.stderr.take();
        let input = format!("{}\n", text.replace(['\r', '\n'], " "));
        let writer = tokio::spawn(async move {
            let _ = stdin.write_all(input.as_bytes()).await;
            let _ = stdin.shutdown().await;
        });
        let err_reader = tokio::spawn(async move {
            let mut s = String::new();
            if let Some(mut e) = stderr {
                let _ = e.read_to_string(&mut s).await;
            }
            s
        });

        let mut chunks: Vec<Vec<u8>> = Vec::new();
        let mut buf = vec![0u8; READ_CHUNK];
        loop {
            if let Some(s) = stop {
                if s.stop_pending() {
                    s.clear();
                    let _ = child.start_kill();
                    writer.abort();
                    err_reader.abort();
                    tracing::info!("[TTS] Piper render aborted between chunks (barge-in stop).");
                    return Err(TtsError::Cancelled(RENDER_CANCEL_MESSAGE.into()));
                }
            }
            let n = stdout
                .read(&mut buf)
                .await
                .map_err(|e| TtsError::Failed(format!("Piper output read failed: {e}")))?;
            if n == 0 {
                break;
            }
            chunks.push(buf[..n].to_vec());
        }
        let _ = writer.await;
        let status = child
            .wait()
            .await
            .map_err(|e| TtsError::Failed(format!("Piper process wait failed: {e}")))?;
        let err_text = err_reader.await.unwrap_or_default();
        if !status.success() {
            let tail: String = err_text.trim().chars().rev().take(300).collect::<Vec<_>>().into_iter().rev().collect();
            return Err(TtsError::Failed(format!("Piper exited with {status}: {tail}")));
        }
        if chunks.iter().all(|c| c.is_empty()) {
            return Err(TtsError::Failed("Piper produced no audio.".into()));
        }
        pcm_chunks_to_wav(chunks, sample_rate, stop)
    }
}

#[async_trait]
impl TtsEngine for PiperEngine {
    fn engine_id(&self) -> &'static str {
        "piper"
    }
    fn display_name(&self) -> &'static str {
        "Piper (Local On-Device)"
    }
    fn is_local(&self) -> bool {
        true
    }
    /// Executable found and at least one catalog voice downloaded.
    fn is_available(&self) -> bool {
        self.binary_path().is_some() && self.any_voice_downloaded()
    }
    fn get_available_voices(&self) -> Vec<Value> {
        let tasks = self.download_tasks.lock().clone();
        PIPER_VOICE_CATALOG
            .iter()
            .map(|m| {
                let is_dl = self.is_voice_downloaded(m.id);
                let task = tasks.get(m.id);
                json!({
                    "id": m.id,
                    "name": m.name,
                    "language": m.language,
                    "gender": m.gender,
                    "quality": m.quality,
                    "size_mb": m.size_mb,
                    "downloaded": is_dl,
                    "is_default": m.id == self.default_voice_id,
                    "download_status": task.map(|t| t.status).unwrap_or(if is_dl { "ready" } else { "not_downloaded" }),
                    "progress_percent": task.map(|t| t.progress).unwrap_or(if is_dl { 100 } else { 0 }),
                })
            })
            .collect()
    }

    async fn synthesize(&self, text: &str, voice_id: Option<&str>, _language: Option<&str>) -> Result<Vec<u8>, TtsError> {
        self.synthesize_with_stop(text, voice_id, None).await
    }

    async fn synthesize_cancellable(
        &self,
        text: &str,
        voice_id: Option<&str>,
        _language: Option<&str>,
        stop: &TtsStopState,
    ) -> Result<Vec<u8>, TtsError> {
        self.synthesize_with_stop(text, voice_id, Some(stop)).await
    }
}
