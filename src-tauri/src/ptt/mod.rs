//! Desktop push-to-talk: a global shortcut starts native dictation on the voice server and
//! the final text goes into the app that had focus.
//!
//! Layout:
//! - `keys`, `config`, `machine`, `insert`: pure logic, unit-tested.
//! - `win` (Windows only): keyboard hook thread, Win32 `Desktop`, overlay window styles.
//! - `session` (Windows only): worker thread, HTTP calls to the server, overlay updates.
//!
//! The server is reached over loopback HTTP (`/api/dictate/start|stop`), never through its
//! internals. Windows is the only supported platform; elsewhere the status says so.

pub mod config;
pub mod insert;
pub mod keys;
pub mod machine;
#[cfg(windows)]
mod session;
#[cfg(windows)]
mod win;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use serde::Serialize;
use tauri::AppHandle;

use config::PttConfig;
use keys::KeyEdge;

pub const OVERLAY_LABEL: &str = "ptt_overlay";
/// While the settings card captures a new shortcut the hook lets every key through; this
/// is how long the pause lasts if the page never ends it.
const CAPTURE_PAUSE_SECS: u64 = 20;

/// Messages for the session worker thread.
#[cfg_attr(not(windows), allow(dead_code))]
pub enum WorkerMsg {
    Key(KeyEdge),
    /// Session `gen` finished (transcript handled or failed after stop).
    Done(u64),
    /// Session `gen` could not start.
    Aborted(u64),
    Shutdown,
}

#[derive(Serialize, Clone, Debug, Default)]
pub struct PttStatus {
    /// Push to talk works on this platform.
    pub supported: bool,
    /// The keyboard hook is installed and listening.
    pub hook_active: bool,
    /// Hook install failure or unsupported platform.
    pub error: Option<String>,
    /// Config file problems (defaults in use).
    pub warning: Option<String>,
    pub key_label: String,
    /// Shortcut capture in progress; the hook passes every key through.
    pub paused: bool,
}

#[derive(Serialize, Clone, Debug)]
pub struct PttView {
    pub config: PttConfig,
    pub status: PttStatus,
    pub allowed_keys: Vec<String>,
}

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct Inner {
    path: PathBuf,
    config: Mutex<PttConfig>,
    status: Mutex<PttStatus>,
    paused: AtomicBool,
    pause_gen: AtomicU64,
    app: OnceLock<AppHandle>,
    rt: tokio::runtime::Handle,
    base: String,
    http: reqwest::Client,
    worker_tx: std::sync::mpsc::Sender<WorkerMsg>,
    worker_rx: Mutex<Option<std::sync::mpsc::Receiver<WorkerMsg>>>,
    overlay_gen: AtomicU64,
    overlay_hwnd: Mutex<Option<isize>>,
    #[cfg(windows)]
    hook: Mutex<Option<win::HookThread>>,
}

/// Managed Tauri state.
#[derive(Clone)]
pub struct Ptt {
    inner: Arc<Inner>,
}

impl Ptt {
    pub fn new(data_dir: PathBuf, rt: tokio::runtime::Handle, base: String) -> Self {
        let path = data_dir.join(config::FILE_NAME);
        let (cfg, warning) = config::load(&path);
        if let Some(w) = &warning {
            tracing::warn!("push-to-talk: {w}");
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let status = PttStatus { warning, key_label: keys::display_label(&cfg.key), ..Default::default() };
        Ptt {
            inner: Arc::new(Inner {
                path,
                config: Mutex::new(cfg),
                status: Mutex::new(status),
                paused: AtomicBool::new(false),
                pause_gen: AtomicU64::new(0),
                app: OnceLock::new(),
                rt,
                base,
                http: reqwest::Client::new(),
                worker_tx: tx,
                worker_rx: Mutex::new(Some(rx)),
                overlay_gen: AtomicU64::new(0),
                overlay_hwnd: Mutex::new(None),
                #[cfg(windows)]
                hook: Mutex::new(None),
            }),
        }
    }

    /// Called from `setup`: create the overlay, start the worker, install the hook if enabled.
    pub fn attach(&self, app: &AppHandle) {
        let _ = self.inner.app.set(app.clone());
        #[cfg(windows)]
        session::start(self.inner.clone());
        self.inner.apply();
    }

    pub fn enabled(&self) -> bool {
        lock(&self.inner.config).enabled
    }

    pub fn view(&self) -> PttView {
        self.inner.view()
    }

    pub fn set_config(&self, cfg: PttConfig) -> Result<PttView, String> {
        let cfg = cfg.validated()?;
        config::save(&self.inner.path, &cfg)?;
        {
            let mut status = lock(&self.inner.status);
            status.warning = None;
            status.key_label = keys::display_label(&cfg.key);
        }
        *lock(&self.inner.config) = cfg;
        self.inner.apply();
        Ok(self.inner.view())
    }

    pub fn capture_pause(&self, paused: bool) -> PttView {
        let inner = &self.inner;
        inner.paused.store(paused, Ordering::SeqCst);
        let gen = inner.pause_gen.fetch_add(1, Ordering::SeqCst) + 1;
        inner.apply_binding();
        if paused {
            let weak = Arc::downgrade(inner);
            inner.rt.spawn(async move {
                tokio::time::sleep(std::time::Duration::from_secs(CAPTURE_PAUSE_SECS)).await;
                if let Some(inner) = weak.upgrade() {
                    if inner.pause_gen.load(Ordering::SeqCst) == gen {
                        inner.paused.store(false, Ordering::SeqCst);
                        inner.apply_binding();
                    }
                }
            });
        }
        inner.view()
    }

    pub fn shutdown(&self) {
        #[cfg(windows)]
        if let Some(h) = lock(&self.inner.hook).take() {
            h.stop();
        }
        let _ = self.inner.worker_tx.send(WorkerMsg::Shutdown);
    }
}

impl Inner {
    fn view(&self) -> PttView {
        let mut status = lock(&self.status).clone();
        status.paused = self.paused.load(Ordering::SeqCst);
        PttView { config: lock(&self.config).clone(), status, allowed_keys: keys::allowed_key_names() }
    }

    /// Publish the binding the hook should act on (none while disabled or paused).
    fn apply_binding(&self) {
        #[cfg(windows)]
        {
            let cfg = lock(&self.config);
            let packed = match keys::parse_binding(&cfg.key) {
                Ok(b) if cfg.enabled && !self.paused.load(Ordering::SeqCst) => b.pack(),
                _ => 0,
            };
            win::BINDING.store(packed, Ordering::SeqCst);
        }
    }

    /// Bring hook and binding in line with the config.
    fn apply(&self) {
        self.apply_binding();
        #[cfg(windows)]
        {
            let (enabled, key) = {
                let c = lock(&self.config);
                (c.enabled, c.key.clone())
            };
            let mut hook = lock(&self.hook);
            let mut status = lock(&self.status);
            status.supported = true;
            if enabled {
                if hook.is_none() {
                    match win::start_hook(self.worker_tx.clone()) {
                        Ok(h) => {
                            *hook = Some(h);
                            status.hook_active = true;
                            status.error = None;
                            tracing::info!("push-to-talk: keyboard hook installed (shortcut {key})");
                        }
                        Err(e) => {
                            status.hook_active = false;
                            tracing::warn!("push-to-talk: {e}");
                            status.error = Some(e);
                        }
                    }
                } else {
                    tracing::info!("push-to-talk: shortcut set to {key}");
                }
            } else {
                if let Some(h) = hook.take() {
                    h.stop();
                    tracing::info!("push-to-talk: keyboard hook removed (disabled)");
                }
                status.hook_active = false;
                status.error = None;
            }
        }
        #[cfg(not(windows))]
        {
            let mut status = lock(&self.status);
            status.supported = false;
            status.hook_active = false;
            status.error = Some("Push to talk is not supported on this platform yet (Windows only).".into());
        }
    }
}

#[tauri::command]
pub fn ptt_get_config(ptt: tauri::State<'_, Ptt>) -> PttView {
    ptt.view()
}

#[tauri::command]
pub fn ptt_set_config(ptt: tauri::State<'_, Ptt>, config: PttConfig) -> Result<PttView, String> {
    ptt.set_config(config)
}

#[tauri::command]
pub fn ptt_capture_pause(ptt: tauri::State<'_, Ptt>, paused: bool) -> PttView {
    ptt.capture_pause(paused)
}

/// Text from one SSE `data:` payload of `/api/transcribe/stream`, trimmed to its tail so the
/// overlay shows the newest words. The event shape is not fixed yet, so several field names
/// are accepted.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn partial_text(data: &str, max_chars: usize) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(data).ok()?;
    let pick = |v: &serde_json::Value| -> Option<String> {
        ["text", "partial", "transcript"]
            .iter()
            .find_map(|k| v.get(*k).and_then(|t| t.as_str()).map(str::to_string))
    };
    let text = pick(&v).or_else(|| v.get("data").and_then(pick))?;
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let n = text.chars().count();
    Some(if n > max_chars {
        let tail: String = text.chars().skip(n - max_chars).collect();
        format!("...{}", tail.trim_start())
    } else {
        text.to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_text_reads_known_shapes() {
        assert_eq!(partial_text(r#"{"text":"hello"}"#, 80).as_deref(), Some("hello"));
        assert_eq!(partial_text(r#"{"type":"partial","partial":"a b"}"#, 80).as_deref(), Some("a b"));
        assert_eq!(partial_text(r#"{"data":{"transcript":"x"}}"#, 80).as_deref(), Some("x"));
        assert_eq!(partial_text(r#"{"text":"  "}"#, 80), None);
        assert_eq!(partial_text("not json", 80), None);
        assert_eq!(partial_text(r#"{"other":1}"#, 80), None);
    }

    #[test]
    fn partial_text_keeps_the_tail() {
        let long = "word ".repeat(40);
        let out = partial_text(&format!(r#"{{"text":"{long}"}}"#), 20).unwrap();
        assert!(out.starts_with("..."));
        assert!(out.chars().count() <= 23);
    }
}
