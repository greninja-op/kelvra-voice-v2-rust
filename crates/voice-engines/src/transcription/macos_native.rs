//! Port of `src/transcription/macos_native.py` (Mode A, Apple Speech).
//!
//! Spawns the Swift bridge (`native/macos-speech-bridge/.build/release/macos-speech-bridge`),
//! writes PCM to its stdin and reads JSON lines `{"type": "partial"|"final", "text": ...}`.
//!
//! Difference from Python (deliberate): without macOS or the bridge binary,
//! Python faked a streaming partial and returned "macOS Native transcription
//! completed.". Here no partials are produced and `end_session` returns an error.
use super::{PartialItem, PartialQueue, TranscriptionEngine};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin};
use tokio::sync::Mutex as AsyncMutex;
use voice_config::Config;

#[derive(Default)]
struct MacState {
    active: bool,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    reader: Option<tokio::task::JoinHandle<()>>,
}

pub struct MacOSNativeEngine {
    pub bridge_path: PathBuf,
    is_darwin: bool,
    state: AsyncMutex<MacState>,
    final_transcript: Arc<parking_lot::Mutex<String>>,
    partials: Arc<PartialQueue>,
}

impl MacOSNativeEngine {
    pub fn from_config(cfg: &Config) -> Self {
        Self::new(
            &cfg.paths
                .base_dir
                .join("native")
                .join("macos-speech-bridge")
                .join(".build")
                .join("release")
                .join("macos-speech-bridge"),
        )
    }

    pub fn new(bridge_path: &Path) -> Self {
        Self {
            bridge_path: bridge_path.to_path_buf(),
            is_darwin: cfg!(target_os = "macos"),
            state: AsyncMutex::new(MacState::default()),
            final_transcript: Arc::new(parking_lot::Mutex::new(String::new())),
            partials: Arc::new(PartialQueue::default()),
        }
    }

    fn bridge_exists(&self) -> bool {
        self.bridge_path.is_file()
    }

    fn unavailable_reason(&self) -> Option<String> {
        if !self.is_darwin {
            Some("macOS Native requires macOS (Apple Speech framework).".into())
        } else if !self.bridge_exists() {
            Some(format!("macOS speech bridge not built at {}", self.bridge_path.display()))
        } else {
            None
        }
    }
}

#[async_trait]
impl TranscriptionEngine for MacOSNativeEngine {
    fn engine_id(&self) -> &'static str {
        "macos_native"
    }
    fn display_name(&self) -> String {
        "macOS Native (Apple Speech)".into()
    }
    fn is_ready(&self) -> bool {
        self.is_darwin && self.bridge_exists()
    }
    fn streaming_type(&self) -> &'static str {
        "smooth"
    }
    fn is_cloud(&self) -> bool {
        false
    }
    fn status_info(&self) -> Value {
        json!({
            "engine_id": self.engine_id(),
            "display_name": self.display_name(),
            "is_ready": self.is_ready(),
            "streaming_type": self.streaming_type(),
            "is_darwin": self.is_darwin,
            "bridge_binary_exists": self.bridge_exists(),
            "available": self.is_ready(),
            "is_local": true,
            "unavailable_reason": self.unavailable_reason(),
        })
    }

    async fn start_session(&self, _language: Option<&str>) -> anyhow::Result<()> {
        let mut st = self.state.lock().await;
        self.partials.clear();
        self.final_transcript.lock().clear();
        st.active = true;
        if !self.is_ready() {
            tracing::info!("macOS bridge unavailable on this machine; macos_native cannot transcribe.");
            return Ok(());
        }
        let spawned = tokio::process::Command::new(&self.bridge_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn();
        match spawned {
            Ok(mut child) => {
                st.stdin = child.stdin.take();
                if let Some(out) = child.stdout.take() {
                    let partials = self.partials.clone();
                    let final_t = self.final_transcript.clone();
                    st.reader = Some(tokio::spawn(async move {
                        let mut lines = BufReader::new(out).lines();
                        while let Ok(Some(line)) = lines.next_line().await {
                            let Ok(v) = serde_json::from_str::<Value>(line.trim()) else { continue };
                            let text = v.get("text").and_then(Value::as_str).unwrap_or("").to_string();
                            if v.get("type").and_then(Value::as_str) == Some("final") {
                                *final_t.lock() = text.clone();
                            }
                            if !text.is_empty() {
                                partials.push(PartialItem::Text(text));
                            }
                        }
                    }));
                }
                st.child = Some(child);
            }
            Err(e) => tracing::warn!("Could not spawn macOS speech bridge: {e}"),
        }
        Ok(())
    }

    async fn feed_audio(&self, chunk: &[u8]) -> anyhow::Result<()> {
        let mut st = self.state.lock().await;
        if !st.active {
            return Ok(());
        }
        if let Some(stdin) = st.stdin.as_mut() {
            if let Err(e) = stdin.write_all(chunk).await {
                tracing::warn!("Error writing to bridge stdin: {e}");
            }
        }
        Ok(())
    }

    async fn end_session(&self, _language: Option<&str>) -> anyhow::Result<String> {
        let mut st = self.state.lock().await;
        st.active = false;
        let had_process = st.child.is_some();
        drop(st.stdin.take());
        if let Some(mut child) = st.child.take() {
            if let Err(e) = child.wait().await {
                tracing::warn!("Error finalizing bridge process: {e}");
            }
        }
        if let Some(reader) = st.reader.take() {
            let _ = reader.await;
        }
        if !had_process {
            anyhow::bail!(
                "{}",
                self.unavailable_reason().unwrap_or_else(|| "macOS speech bridge failed to start.".into())
            );
        }
        Ok(self.final_transcript.lock().clone())
    }

    async fn cancel_session(&self) {
        let mut st = self.state.lock().await;
        st.active = false;
        drop(st.stdin.take());
        if let Some(mut child) = st.child.take() {
            let _ = child.kill().await;
        }
        if let Some(reader) = st.reader.take() {
            reader.abort();
        }
        self.partials.clear();
        self.final_transcript.lock().clear();
    }

    fn pop_partial(&self) -> Option<PartialItem> {
        self.partials.pop()
    }
    fn drain_partials(&self) -> Vec<PartialItem> {
        self.partials.drain()
    }
}
