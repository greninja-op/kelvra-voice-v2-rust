//! Windows session runtime: the worker thread that owns the state machine, the per-session
//! task (server calls, partials, insertion), and the overlay window.

use std::sync::atomic::Ordering;
use std::sync::mpsc::RecvTimeoutError;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};
use tokio::sync::oneshot;

use super::config::TalkMode;
use super::insert::{self, InsertPrefs, Outcome, Target};
use super::machine::{Action, Machine, StopReason};
use super::{lock, partial_text, win, Inner, WorkerMsg, OVERLAY_LABEL};

const TICK: Duration = Duration::from_millis(250);
const START_TIMEOUT: Duration = Duration::from_secs(10);
const STOP_TIMEOUT: Duration = Duration::from_secs(90);
const SHOW_DONE: Duration = Duration::from_millis(1500);
const SHOW_NOTICE: Duration = Duration::from_millis(3500);
const FADE: Duration = Duration::from_millis(280);
const OVERLAY_W: f64 = 440.0;
const OVERLAY_H: f64 = 76.0;

pub(super) fn start(inner: Arc<Inner>) {
    if let Some(app) = inner.app.get() {
        match create_overlay(app) {
            Ok(hwnd) => *lock(&inner.overlay_hwnd) = Some(hwnd),
            Err(e) => tracing::warn!("push-to-talk: overlay unavailable: {e}"),
        }
    }
    let Some(rx) = lock(&inner.worker_rx).take() else { return };
    let worker_inner = inner.clone();
    if let Err(e) = std::thread::Builder::new()
        .name("kelvra-ptt-worker".into())
        .spawn(move || worker(worker_inner, rx))
    {
        tracing::warn!("push-to-talk: worker thread failed to start: {e}");
        lock(&inner.status).error = Some(format!("Push-to-talk worker failed to start: {e}"));
    }
    if std::env::var("KELVRA_PTT_SELFTEST").ok().as_deref() == Some("overlay") {
        let t = inner.clone();
        std::thread::spawn(move || overlay_focus_selftest(t));
    }
}

fn worker(inner: Arc<Inner>, rx: std::sync::mpsc::Receiver<WorkerMsg>) {
    let mut m = Machine::default();
    let mut stop_tx: Option<oneshot::Sender<StopReason>> = None;
    let mut gen: u64 = 0;
    loop {
        let msg = rx.recv_timeout(TICK);
        let (mode, max) = {
            let c = lock(&inner.config);
            (c.mode, Duration::from_secs(c.max_session_secs as u64))
        };
        let now = Instant::now();
        let action = match msg {
            Ok(WorkerMsg::Key(edge)) => m.key(edge, mode, now),
            Ok(WorkerMsg::Done(g)) => {
                if g == gen {
                    m.finished();
                }
                Action::None
            }
            Ok(WorkerMsg::Aborted(g)) => {
                if g == gen {
                    m.aborted();
                    stop_tx = None;
                }
                Action::None
            }
            Ok(WorkerMsg::Shutdown) | Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => m.tick(now, max),
        };
        match action {
            Action::Start => {
                gen += 1;
                let (tx, rx_stop) = oneshot::channel();
                stop_tx = Some(tx);
                let target = capture_target();
                tracing::info!(
                    "push-to-talk: session {gen} started ({} mode, target {})",
                    if mode == TalkMode::Hold { "hold" } else { "toggle" },
                    if target.is_self { "Kelvra Voice" } else if target.hwnd.is_some() { "focused app" } else { "none" }
                );
                inner.rt.spawn(run_session(inner.clone(), gen, target, rx_stop));
            }
            Action::Stop(reason) => {
                tracing::info!("push-to-talk: session {gen} stopping ({reason:?})");
                if let Some(tx) = stop_tx.take() {
                    let _ = tx.send(reason);
                }
            }
            Action::None => {}
        }
    }
}

fn capture_target() -> Target {
    match win::foreground_window() {
        Some(h) => Target { hwnd: Some(h), is_self: win::is_own_window(h) },
        None => Target { hwnd: None, is_self: false },
    }
}

async fn run_session(inner: Arc<Inner>, gen: u64, target: Target, stop_rx: oneshot::Receiver<StopReason>) {
    let sid = format!("ptt-{}", uuid::Uuid::new_v4().simple());
    inner.overlay("listening", "Listening", "");

    let session_ok = match start_dictation(&inner, &sid).await {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!("push-to-talk: start failed: {e}");
            inner.overlay_final("error", "Could not start dictation", &e, SHOW_NOTICE);
            let _ = inner.worker_tx.send(WorkerMsg::Aborted(gen));
            return;
        }
    };
    let partials = session_ok.then(|| inner.rt.spawn(watch_partials(inner.clone(), sid.clone())));

    let reason = stop_rx.await.unwrap_or(StopReason::Released);
    if let Some(p) = partials {
        p.abort();
    }
    inner.overlay("transcribing", "Transcribing", "");

    match stop_dictation(&inner, session_ok.then_some(sid.as_str())).await {
        Err(e) => {
            tracing::warn!("push-to-talk: stop failed: {e}");
            inner.overlay_final("error", "Transcription failed", &e, SHOW_NOTICE);
        }
        Ok(text) if text.trim().is_empty() => inner.overlay_final("info", "Nothing heard", "", SHOW_DONE),
        Ok(text) => deliver_text(&inner, target, reason, text).await,
    }
    let _ = inner.worker_tx.send(WorkerMsg::Done(gen));
}

async fn deliver_text(inner: &Arc<Inner>, target: Target, reason: StopReason, text: String) {
    let prefs = {
        let c = lock(&inner.config);
        InsertPrefs { mode: c.insert_mode, paste_long_text: c.paste_long_text, long_text_chars: c.long_text_chars as usize }
    };
    let owner = *lock(&inner.overlay_hwnd);
    let chars = text.chars().count();
    let t = text.clone();
    let outcome = tokio::task::spawn_blocking(move || {
        let d = win::WinDesktop { clip_owner: owner };
        let fg = win::foreground_window();
        let plan = insert::plan(target, fg, reason, t.chars().count(), prefs);
        tracing::info!("push-to-talk: {chars} chars, plan {plan:?}");
        insert::deliver(&d, &t, plan, target.hwnd)
    })
    .await
    .unwrap_or_else(|e| Outcome::Failed(e.to_string()));
    tracing::info!("push-to-talk: outcome {outcome:?}");
    let preview = preview(&text);
    match outcome {
        Outcome::Typed => inner.overlay_final("done", "Inserted", &preview, SHOW_DONE),
        Outcome::Pasted => inner.overlay_final("done", "Pasted", &preview, SHOW_DONE),
        Outcome::ShownInApp => {
            inner.show_in_app(&text);
            inner.overlay_final("done", "Added to Kelvra Voice", &preview, SHOW_DONE);
        }
        Outcome::Copied(why) => inner.overlay_final("copied", "Copied. Paste it manually", why.message(), SHOW_NOTICE),
        Outcome::Failed(e) => inner.overlay_final("error", "Could not insert", &e, SHOW_NOTICE),
    }
}

fn preview(text: &str) -> String {
    let t = text.trim();
    let n = t.chars().count();
    if n > 70 {
        format!("{}...", t.chars().take(70).collect::<String>().trim_end())
    } else {
        t.to_string()
    }
}

fn error_text(v: &Value, status: u16) -> String {
    for k in ["error", "detail", "message"] {
        if let Some(s) = v.get(k).and_then(Value::as_str) {
            return s.to_string();
        }
    }
    format!("Voice server answered HTTP {status}")
}

impl Inner {
    async fn post(&self, path: &str, timeout: Duration) -> Result<(u16, Value), String> {
        let url = format!("{}{}", self.base, path);
        let resp = self
            .http
            .post(&url)
            .timeout(timeout)
            .send()
            .await
            .map_err(|e| format!("Voice server unreachable at {}: {e}", self.base))?;
        let status = resp.status().as_u16();
        let v = resp.json::<Value>().await.unwrap_or(Value::Null);
        Ok((status, v))
    }

    fn show_in_app(&self, text: &str) {
        let Some(app) = self.app.get() else { return };
        let Some(main) = app.get_webview_window("main") else { return };
        let payload = json!({ "text": text }).to_string();
        let _ = main.eval(format!("window.KelvraPTT && window.KelvraPTT.onTranscript({payload});"));
    }

    fn overlay_eval(&self, payload: Value) {
        let Some(app) = self.app.get() else { return };
        let Some(w) = app.get_webview_window(OVERLAY_LABEL) else { return };
        let _ = w.eval(format!("window.pttOverlay && window.pttOverlay.set({payload});"));
    }

    fn overlay_show(&self) {
        if let Some(h) = *lock(&self.overlay_hwnd) {
            win::show_noactivate(h);
        }
    }

    /// A state that stays until the next one (listening, transcribing).
    fn overlay(&self, state: &str, title: &str, detail: &str) {
        self.overlay_gen.fetch_add(1, Ordering::SeqCst);
        self.overlay_eval(json!({ "state": state, "title": title, "detail": detail }));
        self.overlay_show();
    }

    fn overlay_partial(&self, text: &str) {
        self.overlay_eval(json!({ "state": "listening", "title": "Listening", "detail": text, "partial": true }));
    }

    /// A final state that hides itself after `hold`.
    fn overlay_final(self: &Arc<Self>, state: &str, title: &str, detail: &str, hold: Duration) {
        let gen = self.overlay_gen.fetch_add(1, Ordering::SeqCst) + 1;
        self.overlay_eval(json!({ "state": state, "title": title, "detail": detail }));
        self.overlay_show();
        let weak = Arc::downgrade(self);
        self.rt.spawn(async move {
            tokio::time::sleep(hold).await;
            let Some(inner) = weak.upgrade() else { return };
            if inner.overlay_gen.load(Ordering::SeqCst) != gen {
                return;
            }
            inner.overlay_eval(json!({ "state": "hidden" }));
            tokio::time::sleep(FADE).await;
            if inner.overlay_gen.load(Ordering::SeqCst) == gen {
                if let Some(h) = *lock(&inner.overlay_hwnd) {
                    win::hide(h);
                }
            }
        });
    }
}

/// Start native capture. Returns whether the server accepted our `session` id (then partials
/// can be watched). A 422 means the parameter is rejected; retry without it.
async fn start_dictation(inner: &Inner, sid: &str) -> Result<bool, String> {
    let (mut status, mut v) = inner.post(&format!("/api/dictate/start?session={sid}"), START_TIMEOUT).await?;
    let mut with_session = true;
    if status == 422 {
        with_session = false;
        (status, v) = inner.post("/api/dictate/start", START_TIMEOUT).await?;
    }
    if !(200..300).contains(&status) {
        return Err(error_text(&v, status));
    }
    if v.get("success").and_then(Value::as_bool) != Some(true) {
        return Err(match v.get("error").and_then(Value::as_str) {
            Some(e) => e.to_string(),
            None => "Dictation is already running or the microphone did not start.".to_string(),
        });
    }
    // The server echoes the session only once it supports per-session partials.
    Ok(with_session && v.get("session").is_some())
}

async fn stop_dictation(inner: &Inner, sid: Option<&str>) -> Result<String, String> {
    let base = "/api/dictate/stop?tone=clean&apply_dictionary=true";
    let (mut status, mut v) = match sid {
        Some(s) => inner.post(&format!("{base}&session={s}"), STOP_TIMEOUT).await?,
        None => inner.post(base, STOP_TIMEOUT).await?,
    };
    if status == 422 && sid.is_some() {
        (status, v) = inner.post(base, STOP_TIMEOUT).await?;
    }
    if !(200..300).contains(&status) {
        return Err(error_text(&v, status));
    }
    if v.get("success").and_then(Value::as_bool) == Some(true) {
        return Ok(v.get("transcript").and_then(Value::as_str).unwrap_or_default().to_string());
    }
    match v.get("error").and_then(Value::as_str) {
        Some(e) if e.contains("No audio") => Ok(String::new()),
        Some(e) => Err(e.to_string()),
        None => Err("Transcription failed".to_string()),
    }
}

async fn watch_partials(inner: Arc<Inner>, sid: String) {
    let url = format!("{}/api/transcribe/stream?session={sid}", inner.base);
    let Ok(mut resp) = inner.http.get(&url).timeout(Duration::from_secs(900)).send().await else { return };
    if !resp.status().is_success() {
        return;
    }
    let mut buf: Vec<u8> = Vec::new();
    while let Ok(Some(chunk)) = resp.chunk().await {
        buf.extend_from_slice(&chunk);
        while let Some(i) = buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buf.drain(..=i).collect();
            let line = String::from_utf8_lossy(&line);
            if let Some(data) = line.trim_end().strip_prefix("data:") {
                if let Some(t) = partial_text(data.trim(), 90) {
                    inner.overlay_partial(&t);
                }
            }
        }
    }
}

fn create_overlay(app: &tauri::AppHandle) -> Result<isize, String> {
    let (x, y) = match app.primary_monitor() {
        Ok(Some(m)) => {
            let scale = m.scale_factor();
            let area = m.work_area();
            let left = area.position.x as f64 / scale;
            let top = area.position.y as f64 / scale;
            let w = area.size.width as f64 / scale;
            let h = area.size.height as f64 / scale;
            (left + (w - OVERLAY_W) / 2.0, top + h - OVERLAY_H - 24.0)
        }
        _ => (400.0, 700.0),
    };
    let w = WebviewWindowBuilder::new(app, OVERLAY_LABEL, WebviewUrl::App("ptt_overlay.html".into()))
        .title("Kelvra Voice push to talk")
        .inner_size(OVERLAY_W, OVERLAY_H)
        .position(x, y)
        .resizable(false)
        .decorations(false)
        .transparent(true)
        .shadow(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .focused(false)
        .focusable(false)
        .visible(false)
        .build()
        .map_err(|e| e.to_string())?;
    let _ = w.set_ignore_cursor_events(true);
    let raw = w.hwnd().map_err(|e| e.to_string())?;
    let id = raw.0 as isize;
    win::make_overlay_noactivate(id)?;
    tracing::info!("push-to-talk: overlay window ready (non-activating)");
    Ok(id)
}

/// `KELVRA_PTT_SELFTEST=overlay`: show the overlay once and log whether the foreground window
/// changed. Types nothing and touches no other app.
fn overlay_focus_selftest(inner: Arc<Inner>) {
    std::thread::sleep(Duration::from_secs(3));
    let before = win::foreground_window();
    inner.overlay("listening", "Listening", "Overlay self-test");
    std::thread::sleep(Duration::from_millis(800));
    let mid = win::foreground_window();
    inner.overlay_final("done", "Inserted", "Overlay self-test", Duration::from_millis(600));
    std::thread::sleep(Duration::from_millis(1500));
    let after = win::foreground_window();
    tracing::info!(
        "push-to-talk overlay self-test: foreground before={:?} while-shown={:?} after={:?} unchanged={}",
        before.map(|h| format!("{h:#x}")),
        mid.map(|h| format!("{h:#x}")),
        after.map(|h| format!("{h:#x}")),
        before == mid && mid == after
    );
}
