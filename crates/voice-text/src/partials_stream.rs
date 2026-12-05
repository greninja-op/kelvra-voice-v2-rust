//! Port of `src/partials_stream.py` (P1-7 / ST-1 partials hub).
//!
//! Text-only, per-session sequenced transcript events. The hub owns the `seq`
//! counter, so an engine switch mid-stream cannot reset it. A `final` event
//! closes the session and replaces every earlier partial on reconcile.
//!
//! Subscribers: [`PartialsHub::subscribe`] gives a tokio broadcast receiver of
//! every published event (for WebSocket fan-out), and
//! [`PartialsHub::sse_stream`] yields the exact SSE frames of
//! `GET /api/transcribe/stream`.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{broadcast, mpsc, Notify};

use crate::pytext::{now_secs, py_round};

pub const MAX_BUFFERED_EVENTS: usize = 200;

// ST-1 capture-format contract: 16 kHz mono 16-bit PCM.
pub const PCM_SAMPLE_RATE: u32 = 16000;
pub const PCM_CHANNELS: u16 = 1;
pub const PCM_SAMPLE_WIDTH_BYTES: u16 = 2;

/// HTTP 409 detail of `POST /api/transcribe/submit` before finalize.
pub const NOT_FINALIZED_DETAIL: &str = "Transcript not finalized: a live tentative partial is not submittable.";

/// One stream event. Serializes to the Python dict keys exactly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamEvent {
    /// `"partial"` or `"final"`.
    #[serde(rename = "type")]
    pub kind: String,
    pub text: String,
    pub confirmed: String,
    pub tentative: String,
    pub is_final: bool,
    pub seq: i64,
    pub session: String,
    pub engine: String,
    pub timestamp: f64,
}

impl StreamEvent {
    pub fn is_final_event(&self) -> bool {
        self.kind == "final"
    }

    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }

    /// One SSE frame: `data: {json}\n\n`.
    pub fn sse_frame(&self) -> String {
        format!("data: {}\n\n", serde_json::to_string(self).unwrap_or_default())
    }
}

/// Python `make_event`. With no split supplied, a partial is fully tentative
/// and a final fully confirmed.
pub fn make_event(
    session_id: &str,
    seq: i64,
    kind: &str,
    text: &str,
    engine: &str,
    confirmed: Option<&str>,
    tentative: Option<&str>,
) -> StreamEvent {
    let (c, t) = if confirmed.is_none() && tentative.is_none() {
        if kind == "final" {
            (text.to_string(), String::new())
        } else {
            (String::new(), text.to_string())
        }
    } else {
        (confirmed.unwrap_or("").to_string(), tentative.unwrap_or("").to_string())
    };
    StreamEvent {
        kind: kind.to_string(),
        text: text.to_string(),
        confirmed: c,
        tentative: t,
        is_final: kind == "final",
        seq,
        session: session_id.to_string(),
        engine: engine.to_string(),
        timestamp: now_secs(),
    }
}

/// Display state. `confirmed`/`tentative` are present only when the last
/// applied event carried either key, so legacy states keep the 3-key shape.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ReconcileState {
    pub text: String,
    pub seq: i64,
    pub is_final: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirmed: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tentative: Option<String>,
}

pub fn empty_state() -> ReconcileState {
    ReconcileState::default()
}

/// Python `int(x)` for JSON values; `None` where Python raises.
fn py_int(v: &Value) -> Option<i64> {
    match v {
        Value::Bool(b) => Some(*b as i64),
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().filter(|f| f.is_finite()).map(|f| f.trunc() as i64)),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

/// Python `apply_stream_event`: stale (seq <= state seq) or malformed events
/// return the state unchanged.
pub fn apply_stream_event(state: &ReconcileState, event: &Value) -> ReconcileState {
    let Some(obj) = event.as_object() else { return state.clone() };
    let seq = match obj.get("seq") {
        None => -1,
        Some(v) => match py_int(v) {
            Some(s) => s,
            None => return state.clone(),
        },
    };
    if seq <= state.seq {
        return state.clone();
    }
    let kind = obj.get("type").and_then(Value::as_str);
    let is_final = match kind {
        Some("final") => true,
        Some("partial") => false,
        _ => return state.clone(),
    };
    let text = match obj.get("text") {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return state.clone(),
    };
    let mut new_state = ReconcileState { text: text.clone(), seq, is_final, confirmed: None, tentative: None };
    if obj.contains_key("confirmed") || obj.contains_key("tentative") {
        let confirmed = match obj.get("confirmed") {
            Some(Value::String(s)) => s.clone(),
            _ if is_final => text.clone(),
            _ => String::new(),
        };
        let tentative = match obj.get("tentative") {
            Some(Value::String(s)) => s.clone(),
            _ if is_final => String::new(),
            _ => text,
        };
        new_state.confirmed = Some(confirmed);
        new_state.tentative = Some(tentative);
    }
    new_state
}

fn sort_key(v: &Value) -> f64 {
    match v.get("seq") {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::Bool(b)) => *b as i64 as f64,
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(0.0),
        _ => 0.0,
    }
}

/// Python `reconcile_events` over raw JSON events (stable sort by seq).
pub fn reconcile_values(events: &[Value]) -> ReconcileState {
    let mut sorted: Vec<&Value> = events.iter().collect();
    sorted.sort_by(|a, b| sort_key(a).partial_cmp(&sort_key(b)).unwrap_or(std::cmp::Ordering::Equal));
    sorted.into_iter().fold(empty_state(), |st, ev| apply_stream_event(&st, ev))
}

/// Python `reconcile_events` over hub events.
pub fn reconcile_events(events: &[StreamEvent]) -> ReconcileState {
    let values: Vec<Value> = events.iter().map(StreamEvent::to_value).collect();
    reconcile_values(&values)
}

/// `hub.metrics(session)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionMetrics {
    pub session: String,
    pub partials: i64,
    pub revisions: i64,
    pub revision_rate: f64,
    pub latency_to_first_partial_ms: Option<f64>,
}

/// One row of `all_metrics()["sessions"]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricsRow {
    #[serde(flatten)]
    pub metrics: SessionMetrics,
    pub engine: String,
    pub closed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricsTotals {
    pub sessions: i64,
    pub partials: i64,
    pub revisions: i64,
    pub revision_rate: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineMetrics {
    pub partials: i64,
    pub revisions: i64,
    pub revision_rate: f64,
}

/// `hub.all_metrics()` (`GET /api/transcribe/metrics` without a session).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AllMetrics {
    pub sessions: Vec<MetricsRow>,
    pub totals: MetricsTotals,
    pub by_engine: BTreeMap<String, EngineMetrics>,
}

/// Timings for [`PartialsHub::sse_stream`]. Defaults match Python.
#[derive(Debug, Clone, Copy)]
pub struct SseOptions {
    /// `STREAM_TTL_SECONDS` (120 s).
    pub ttl: Duration,
    /// Idle wait before a `: ping` comment (15 s).
    pub ping_interval: Duration,
    /// `retry:` hint in ms (3000).
    pub retry_ms: u64,
}

impl Default for SseOptions {
    fn default() -> Self {
        Self { ttl: Duration::from_secs(120), ping_interval: Duration::from_secs(15), retry_ms: 3000 }
    }
}

#[derive(Default)]
struct Session {
    events: Vec<StreamEvent>,
    seq: i64,
    closed: bool,
    created_ts: Option<f64>,
    first_partial_ts: Option<f64>,
    partial_count: i64,
    revision_count: i64,
    prev_partial_text: Option<String>,
}

#[derive(Default)]
struct Inner {
    sessions: HashMap<String, Session>,
    /// Insertion order of sessions (Python dict order) for `all_metrics`.
    order: Vec<String>,
    engine_binding: HashMap<String, String>,
}

impl Inner {
    /// Python `self._events.setdefault(session_id, [])` and friends.
    fn session_mut(&mut self, sid: &str) -> &mut Session {
        if !self.sessions.contains_key(sid) {
            self.order.push(sid.to_string());
        }
        self.sessions.entry(sid.to_string()).or_default()
    }

    fn metrics(&self, sid: &str) -> SessionMetrics {
        let (partials, revisions, latency) = match self.sessions.get(sid) {
            Some(s) => {
                let latency = match (s.created_ts, s.first_partial_ts) {
                    (Some(c), Some(f)) => Some(py_round(((f - c) * 1000.0).max(0.0), 1)),
                    _ => None,
                };
                (s.partial_count, s.revision_count, latency)
            }
            None => (0, 0, None),
        };
        SessionMetrics {
            session: sid.to_string(),
            partials,
            revisions,
            revision_rate: if partials > 0 { py_round(revisions as f64 / partials as f64, 4) } else { 0.0 },
            latency_to_first_partial_ms: latency,
        }
    }
}

fn push_trimmed(buf: &mut Vec<StreamEvent>, ev: StreamEvent) {
    buf.push(ev);
    if buf.len() > MAX_BUFFERED_EVENTS {
        let extra = buf.len() - MAX_BUFFERED_EVENTS;
        buf.drain(..extra);
    }
}

/// Python `PartialsHub`. Share it as `Arc<PartialsHub>`.
pub struct PartialsHub {
    inner: Mutex<Inner>,
    wakers: Mutex<HashMap<String, Arc<Notify>>>,
    tx: broadcast::Sender<StreamEvent>,
}

impl Default for PartialsHub {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialsHub {
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(1024);
        Self { inner: Mutex::new(Inner::default()), wakers: Mutex::new(HashMap::new()), tx }
    }

    // ---- session lifecycle ----

    /// Blank id gets a fresh 12-hex-char id.
    pub fn get_or_create(&self, session_id: &str) -> String {
        let mut sid = session_id.trim().to_string();
        if sid.is_empty() {
            sid = uuid::Uuid::new_v4().simple().to_string()[..12].to_string();
        }
        let mut inner = self.inner.lock();
        if !inner.sessions.contains_key(&sid) {
            let s = inner.session_mut(&sid);
            s.created_ts = Some(now_secs());
        }
        sid
    }

    pub fn is_closed(&self, session_id: &str) -> bool {
        self.inner.lock().sessions.get(session_id).map(|s| s.closed).unwrap_or(false)
    }

    fn wake(&self, session_id: &str, ev: &StreamEvent) {
        if let Some(n) = self.wakers.lock().get(session_id) {
            n.notify_waiters();
        }
        let _ = self.tx.send(ev.clone());
    }

    // ---- publish ----

    /// Blank text gives `None` (no event, no seq used). Closed sessions also
    /// give `None`.
    pub fn publish_partial(
        &self,
        session_id: &str,
        text: &str,
        engine: &str,
        confirmed: Option<&str>,
        tentative: Option<&str>,
    ) -> Option<StreamEvent> {
        if text.trim().is_empty() {
            return None;
        }
        let event = {
            let mut inner = self.inner.lock();
            if inner.sessions.get(session_id).map(|s| s.closed).unwrap_or(false) {
                return None;
            }
            let s = inner.session_mut(session_id);
            s.seq += 1;
            let event = make_event(session_id, s.seq, "partial", text, engine, confirmed, tentative);
            push_trimmed(&mut s.events, event.clone());
            if s.first_partial_ts.is_none() {
                s.first_partial_ts = Some(event.timestamp);
            }
            s.partial_count += 1;
            if let Some(prev) = &s.prev_partial_text {
                if prev != text {
                    s.revision_count += 1;
                }
            }
            s.prev_partial_text = Some(text.to_string());
            event
        };
        self.wake(session_id, &event);
        Some(event)
    }

    /// Publishes the final event and closes the session. A second call
    /// returns the existing final (idempotent).
    pub fn publish_final(&self, session_id: &str, text: &str, engine: &str) -> StreamEvent {
        let event = {
            let mut inner = self.inner.lock();
            if let Some(s) = inner.sessions.get(session_id) {
                if s.closed {
                    if let Some(f) = s.events.iter().rev().find(|e| e.is_final_event()) {
                        return f.clone();
                    }
                }
            }
            let s = inner.session_mut(session_id);
            s.seq += 1;
            let event = make_event(session_id, s.seq, "final", text, engine, Some(text), Some(""));
            push_trimmed(&mut s.events, event.clone());
            s.closed = true;
            event
        };
        self.wake(session_id, &event);
        event
    }

    // ---- read and subscribe ----

    pub fn events_since(&self, session_id: &str, since_seq: i64) -> Vec<StreamEvent> {
        self.inner
            .lock()
            .sessions
            .get(session_id)
            .map(|s| s.events.iter().filter(|e| e.seq > since_seq).cloned().collect())
            .unwrap_or_default()
    }

    /// The newest final event of a session, if any.
    pub fn last_final(&self, session_id: &str) -> Option<StreamEvent> {
        self.inner
            .lock()
            .sessions
            .get(session_id)
            .and_then(|s| s.events.iter().rev().find(|e| e.is_final_event()).cloned())
    }

    /// Per-session wakeup (Python `register_waker`). Notified on every
    /// publish to that session.
    pub fn waker(&self, session_id: &str) -> Arc<Notify> {
        self.wakers.lock().entry(session_id.to_string()).or_insert_with(|| Arc::new(Notify::new())).clone()
    }

    /// Every event published to any session, live (no replay). Filter by
    /// `event.session`. Slow receivers may see `RecvError::Lagged`.
    pub fn subscribe(&self) -> broadcast::Receiver<StreamEvent> {
        self.tx.subscribe()
    }

    /// The `GET /api/transcribe/stream` body as SSE frames: `retry:`, the
    /// buffered events after `since`, then live events until the final event,
    /// with `: ping` comments while idle and a close after `ttl`. Must be
    /// called inside a tokio runtime. The receiver ends when the stream ends.
    pub fn sse_stream(self: &Arc<Self>, session_id: &str, since: i64, opts: SseOptions) -> mpsc::Receiver<String> {
        let (tx, rx) = mpsc::channel::<String>(64);
        let hub = Arc::clone(self);
        let sid = session_id.to_string();
        tokio::spawn(async move {
            if tx.send(format!("retry: {}\n\n", opts.retry_ms)).await.is_err() {
                return;
            }
            let mut cursor = since;
            for ev in hub.events_since(&sid, cursor) {
                cursor = cursor.max(ev.seq);
                if tx.send(ev.sse_frame()).await.is_err() || ev.is_final_event() {
                    return;
                }
            }
            let deadline = tokio::time::Instant::now() + opts.ttl;
            let notify = hub.waker(&sid);
            while tokio::time::Instant::now() < deadline {
                let notified = notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                let pending = hub.events_since(&sid, cursor);
                if !pending.is_empty() {
                    for ev in pending {
                        cursor = cursor.max(ev.seq);
                        if tx.send(ev.sse_frame()).await.is_err() || ev.is_final_event() {
                            return;
                        }
                    }
                    continue;
                }
                if hub.is_closed(&sid) {
                    return;
                }
                if tokio::time::timeout(opts.ping_interval, notified).await.is_err()
                    && tx.send(": ping\n\n".to_string()).await.is_err()
                {
                    return;
                }
            }
        });
        rx
    }

    /// Test helper and session cleanup: drops all state for a session.
    pub fn reset(&self, session_id: &str) {
        {
            let mut inner = self.inner.lock();
            inner.sessions.remove(session_id);
            inner.order.retain(|s| s != session_id);
            inner.engine_binding.remove(session_id);
        }
        self.wakers.lock().remove(session_id);
    }

    // ---- engine binding (server chunk feeder bookkeeping) ----

    pub fn engine_binding(&self, session_id: &str) -> Option<String> {
        self.inner.lock().engine_binding.get(session_id).cloned()
    }

    pub fn set_engine_binding(&self, session_id: &str, engine_id: &str) {
        self.inner.lock().engine_binding.insert(session_id.to_string(), engine_id.to_string());
    }

    pub fn clear_engine_binding(&self, session_id: &str) -> Option<String> {
        self.inner.lock().engine_binding.remove(session_id)
    }

    // ---- metrics and final-only accessors ----

    pub fn metrics(&self, session_id: &str) -> SessionMetrics {
        self.inner.lock().metrics(session_id)
    }

    pub fn all_metrics(&self) -> AllMetrics {
        let inner = self.inner.lock();
        let mut rows = Vec::new();
        let mut by_engine: BTreeMap<String, EngineMetrics> = BTreeMap::new();
        let (mut tp, mut tr) = (0i64, 0i64);
        for sid in &inner.order {
            let Some(s) = inner.sessions.get(sid) else { continue };
            let m = inner.metrics(sid);
            let engine = s.events.last().map(|e| e.engine.clone()).unwrap_or_default();
            tp += m.partials;
            tr += m.revisions;
            let key = if engine.is_empty() { "unknown".to_string() } else { engine.clone() };
            let agg = by_engine.entry(key).or_insert(EngineMetrics { partials: 0, revisions: 0, revision_rate: 0.0 });
            agg.partials += m.partials;
            agg.revisions += m.revisions;
            rows.push(MetricsRow { metrics: m, engine, closed: s.closed });
        }
        for agg in by_engine.values_mut() {
            agg.revision_rate =
                if agg.partials > 0 { py_round(agg.revisions as f64 / agg.partials as f64, 4) } else { 0.0 };
        }
        AllMetrics {
            totals: MetricsTotals {
                sessions: rows.len() as i64,
                partials: tp,
                revisions: tr,
                revision_rate: if tp > 0 { py_round(tr as f64 / tp as f64, 4) } else { 0.0 },
            },
            sessions: rows,
            by_engine,
        }
    }

    /// ST-4: the final text, or `None` until finalized. Never a tentative partial.
    pub fn final_text(&self, session_id: &str) -> Option<String> {
        let inner = self.inner.lock();
        let s = inner.sessions.get(session_id)?;
        if !s.closed {
            return None;
        }
        s.events.iter().rev().find(|e| e.is_final_event()).map(|e| {
            if !e.confirmed.is_empty() {
                e.confirmed.clone()
            } else {
                e.text.clone()
            }
        })
    }

    /// ST-4: only the confirmed part of the latest event.
    pub fn confirmed_text(&self, session_id: &str) -> String {
        let inner = self.inner.lock();
        let Some(latest) = inner.sessions.get(session_id).and_then(|s| s.events.last()) else {
            return String::new();
        };
        if latest.is_final_event() && latest.confirmed.is_empty() {
            return latest.text.clone();
        }
        latest.confirmed.clone()
    }

    // ---- route bodies that need only the hub ----

    /// `GET /api/transcribe/partials?session=&since=` body (after the caller
    /// ran `get_or_create`).
    pub fn partials_response(&self, sid: &str, since: i64) -> Value {
        let all = self.events_since(sid, 0);
        let events: Vec<&StreamEvent> = all.iter().filter(|e| e.seq > since).collect();
        json!({
            "session": sid,
            "events": events,
            "reconciled": reconcile_events(&all),
            "closed": self.is_closed(sid),
            "metrics": self.metrics(sid),
        })
    }

    /// `GET /api/transcribe/final?session=` body.
    pub fn final_response(&self, sid: &str) -> Value {
        let text = self.final_text(sid);
        json!({"session": sid, "ready": text.is_some(), "final_text": text})
    }

    /// `POST /api/transcribe/submit?session=`: `Err(detail)` maps to HTTP 409.
    pub fn submit_response(&self, sid: &str) -> Result<Value, &'static str> {
        match self.final_text(sid) {
            Some(text) => Ok(json!({"success": true, "session": sid, "submitted": text})),
            None => Err(NOT_FINALIZED_DETAIL),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_sse(body: &str) -> Vec<Value> {
        body.split("\n\n")
            .flat_map(|b| b.lines())
            .filter_map(|l| l.strip_prefix("data:"))
            .map(|d| serde_json::from_str(d.trim()).unwrap())
            .collect()
    }

    fn st(text: &str, seq: i64, is_final: bool) -> ReconcileState {
        ReconcileState { text: text.into(), seq, is_final, confirmed: None, tentative: None }
    }

    async fn collect(mut rx: mpsc::Receiver<String>) -> String {
        let mut out = String::new();
        while let Some(f) = rx.recv().await {
            out.push_str(&f);
        }
        out
    }

    // ---- tests/test_partials_stream.py :: TestPartialsReconcile ----

    #[test]
    fn test_apply_orders_and_drops_stale() {
        let state = apply_stream_event(&empty_state(), &json!({"type": "partial", "text": "hello", "seq": 1}));
        assert_eq!(state, st("hello", 1, false));
        assert_eq!(serde_json::to_value(&state).unwrap(), json!({"text": "hello", "seq": 1, "is_final": false}));
        assert_eq!(apply_stream_event(&state, &json!({"type": "partial", "text": "old", "seq": 1})), state);
        assert_eq!(apply_stream_event(&state, &json!({"type": "partial", "text": "older", "seq": 0})), state);
        let state = apply_stream_event(&state, &json!({"type": "final", "text": "hello world", "seq": 2}));
        assert_eq!(state, st("hello world", 2, true));
    }

    #[test]
    fn test_reconcile_batch_out_of_order() {
        let res = reconcile_values(&[
            json!({"type": "final", "text": "full sentence here", "seq": 3}),
            json!({"type": "partial", "text": "full", "seq": 1}),
            json!({"type": "partial", "text": "full sentence", "seq": 2}),
            json!({"type": "partial", "text": "stale ghost", "seq": 2}),
        ]);
        assert_eq!(res.text, "full sentence here");
        assert_eq!(res.seq, 3);
        assert!(res.is_final);
    }

    #[test]
    fn test_malformed_events_dropped() {
        let state = apply_stream_event(&empty_state(), &json!({"type": "partial", "text": "x", "seq": 1}));
        assert_eq!(state.text, "x");
        assert_eq!(apply_stream_event(&state, &json!({"type": "bogus", "text": "y", "seq": 2})), state);
        assert_eq!(apply_stream_event(&state, &json!({"type": "partial", "text": 123, "seq": 3})), state);
        assert_eq!(apply_stream_event(&state, &json!({"nope": true})), state);
        assert_eq!(apply_stream_event(&state, &json!({"type": "partial", "text": "z", "seq": null})), state);
        assert_eq!(apply_stream_event(&state, &json!("not an object")), state);
        // Python int("5") works.
        assert_eq!(apply_stream_event(&state, &json!({"type": "partial", "text": "s", "seq": "5"})).seq, 5);
    }

    #[test]
    fn test_hub_empty_partial_ignored() {
        let hub = PartialsHub::new();
        let sid = hub.get_or_create("s1");
        assert!(hub.publish_partial(&sid, "   ", "e", None, None).is_none());
        assert!(hub.events_since(&sid, 0).is_empty());
    }

    // ---- hub-level equivalents of the TestPartialsStreamAPI flow ----

    #[test]
    fn hub_partials_then_final_in_order_and_idempotent() {
        let hub = PartialsHub::new();
        let sid = hub.get_or_create("p17-x");
        assert_eq!(hub.publish_partial(&sid, "hello", "Windows Local", None, None).unwrap().seq, 1);
        assert_eq!(hub.publish_partial(&sid, "hello world", "Windows Local", None, None).unwrap().seq, 2);
        let f1 = hub.publish_final(&sid, "hello world", "Windows Local");
        assert_eq!(f1.kind, "final");
        assert_eq!(f1.seq, 3);
        let f2 = hub.publish_final(&sid, "different", "Windows Local");
        assert_eq!(f1, f2);
        assert!(hub.publish_partial(&sid, "late", "e", None, None).is_none());

        let poll = hub.partials_response(&sid, 0);
        let kinds: Vec<&str> = poll["events"].as_array().unwrap().iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["partial", "partial", "final"]);
        let seqs: Vec<i64> = poll["events"].as_array().unwrap().iter().map(|e| e["seq"].as_i64().unwrap()).collect();
        assert_eq!(seqs, [1, 2, 3]);
        assert_eq!(poll["reconciled"]["is_final"], true);
        assert_eq!(poll["reconciled"]["text"], f1.text.as_str());
        assert_eq!(poll["closed"], true);
        assert_eq!(hub.partials_response(&sid, 2)["events"].as_array().unwrap().len(), 1);
        assert_eq!(hub.last_final(&sid).unwrap(), f1);
    }

    #[test]
    fn hub_engine_switch_keeps_seq_monotonic() {
        let hub = PartialsHub::new();
        let sid = hub.get_or_create("fallback");
        hub.set_engine_binding(&sid, "windows_local");
        hub.publish_partial(&sid, "a", "Windows Local", None, None);
        hub.set_engine_binding(&sid, "model_api");
        hub.set_engine_binding(&sid, "windows_local");
        assert_eq!(hub.publish_partial(&sid, "a b", "Windows Local", None, None).unwrap().seq, 2);
        assert_eq!(hub.clear_engine_binding(&sid).as_deref(), Some("windows_local"));
        assert_eq!(hub.publish_final(&sid, "a b", "Windows Local").seq, 3);
        hub.set_engine_binding(&sid, "x");
        hub.reset(&sid);
        assert!(hub.engine_binding(&sid).is_none());
        assert!(hub.events_since(&sid, 0).is_empty());
        assert!(!hub.is_closed(&sid));
    }

    #[test]
    fn get_or_create_blank_makes_id() {
        let hub = PartialsHub::new();
        let sid = hub.get_or_create("  ");
        assert_eq!(sid.len(), 12);
        assert_eq!(hub.get_or_create(" keep "), "keep");
    }

    #[test]
    fn buffer_is_capped() {
        let hub = PartialsHub::new();
        let sid = hub.get_or_create("cap");
        for i in 0..250 {
            hub.publish_partial(&sid, &format!("t{i}"), "", None, None);
        }
        let evs = hub.events_since(&sid, 0);
        assert_eq!(evs.len(), MAX_BUFFERED_EVENTS);
        assert_eq!(evs[0].seq, 51);
        assert_eq!(evs.last().unwrap().seq, 250);
    }

    #[tokio::test]
    async fn sse_replay_emits_partials_then_final() {
        let hub = Arc::new(PartialsHub::new());
        let sid = hub.get_or_create("sse1");
        hub.publish_partial(&sid, "hello wor", "e", Some("hello"), Some("wor"));
        hub.publish_partial(&sid, "hello world", "e", None, None);
        hub.publish_final(&sid, "hello world", "e");
        let body = collect(hub.sse_stream(&sid, 0, SseOptions::default())).await;
        assert!(body.starts_with("retry: 3000\n\n"));
        let events = parse_sse(&body);
        let pairs: Vec<(String, i64)> =
            events.iter().map(|e| (e["type"].as_str().unwrap().to_string(), e["seq"].as_i64().unwrap())).collect();
        let expected: Vec<(String, i64)> = vec![("partial".to_string(), 1), ("partial".to_string(), 2), ("final".to_string(), 3)];
        assert_eq!(pairs, expected);
        for e in &events {
            assert!(e.get("text").is_some());
            assert_eq!(e["session"], sid.as_str());
        }
        assert!(body.contains("confirmed"));
        assert!(body.contains("tentative"));
        // since= skips already-seen events.
        let body2 = collect(hub.sse_stream(&sid, 2, SseOptions::default())).await;
        assert_eq!(parse_sse(&body2).len(), 1);
    }

    #[tokio::test]
    async fn sse_live_events_and_ping() {
        let hub = Arc::new(PartialsHub::new());
        let sid = hub.get_or_create("sse2");
        let opts = SseOptions { ttl: Duration::from_secs(10), ping_interval: Duration::from_millis(50), retry_ms: 3000 };
        let rx = hub.sse_stream(&sid, 0, opts);
        let h2 = hub.clone();
        let s2 = sid.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            h2.publish_partial(&s2, "live", "e", None, None);
            tokio::time::sleep(Duration::from_millis(20)).await;
            h2.publish_final(&s2, "live done", "e");
        });
        let body = tokio::time::timeout(Duration::from_secs(5), collect(rx)).await.unwrap();
        assert!(body.contains(": ping\n\n"));
        let events = parse_sse(&body);
        assert_eq!(events.len(), 2);
        assert_eq!(events[1]["type"], "final");
        assert_eq!(events[1]["text"], "live done");
    }

    #[tokio::test]
    async fn sse_closes_after_ttl() {
        let hub = Arc::new(PartialsHub::new());
        let sid = hub.get_or_create("sse3");
        let opts = SseOptions { ttl: Duration::from_millis(100), ping_interval: Duration::from_millis(30), retry_ms: 1 };
        let body = tokio::time::timeout(Duration::from_secs(5), collect(hub.sse_stream(&sid, 0, opts))).await.unwrap();
        assert!(body.starts_with("retry: 1\n\n"));
        assert!(parse_sse(&body).is_empty());
    }

    #[tokio::test]
    async fn broadcast_subscribers_get_events() {
        let hub = PartialsHub::new();
        let mut rx = hub.subscribe();
        let sid = hub.get_or_create("bc");
        hub.publish_partial(&sid, "x", "e", None, None);
        hub.publish_final(&sid, "x", "e");
        assert_eq!(rx.recv().await.unwrap().kind, "partial");
        let f = rx.recv().await.unwrap();
        assert!(f.is_final);
        assert_eq!(f.session, sid);
    }

    // ---- tests/test_streaming_st_part1_transport.py ----

    #[test]
    fn test_make_event_split_defaults() {
        let p = make_event("s", 1, "partial", "hello world", "", None, None);
        assert_eq!(p.confirmed, "");
        assert_eq!(p.tentative, "hello world");
        assert_eq!(p.text, "hello world");
        assert!(!p.is_final);
        let f = make_event("s", 2, "final", "hello world", "", None, None);
        assert_eq!(f.confirmed, "hello world");
        assert_eq!(f.tentative, "");
        assert!(f.is_final);
        let keys: Vec<String> = f.to_value().as_object().unwrap().keys().cloned().collect();
        for k in ["type", "text", "confirmed", "tentative", "is_final", "seq", "session", "engine", "timestamp"] {
            assert!(keys.iter().any(|x| x == k), "missing {k}");
        }
        assert_eq!(keys.len(), 9);
    }

    #[test]
    fn test_make_event_explicit_split() {
        let ev = make_event("s", 1, "partial", "hello wor", "", Some("hello"), Some("wor"));
        assert_eq!(ev.confirmed, "hello");
        assert_eq!(ev.tentative, "wor");
        assert_eq!(ev.text, "hello wor");
    }

    #[test]
    fn test_apply_legacy_shape_unchanged() {
        let state = apply_stream_event(&empty_state(), &json!({"type": "partial", "text": "hi", "seq": 1}));
        assert_eq!(serde_json::to_value(&state).unwrap(), json!({"text": "hi", "seq": 1, "is_final": false}));
    }

    #[test]
    fn test_apply_split_flows_through() {
        let state = apply_stream_event(
            &empty_state(),
            &json!({"type": "partial", "text": "hello wor", "seq": 1, "confirmed": "hello", "tentative": "wor"}),
        );
        assert_eq!(state.confirmed.as_deref(), Some("hello"));
        assert_eq!(state.tentative.as_deref(), Some("wor"));
        let state = apply_stream_event(
            &state,
            &json!({"type": "final", "text": "hello world", "seq": 2, "confirmed": "hello world", "tentative": ""}),
        );
        assert_eq!(state.confirmed.as_deref(), Some("hello world"));
        assert_eq!(state.tentative.as_deref(), Some(""));
        assert!(state.is_final);
        // Non-string split values fall back like Python.
        let s = apply_stream_event(&empty_state(), &json!({"type": "final", "text": "t", "seq": 1, "confirmed": null}));
        assert_eq!(s.confirmed.as_deref(), Some("t"));
        assert_eq!(s.tentative.as_deref(), Some(""));
    }

    #[test]
    fn test_pcm_contract_locked() {
        assert_eq!(PCM_SAMPLE_RATE, 16000);
        assert_eq!(PCM_CHANNELS, 1);
        assert_eq!(PCM_SAMPLE_WIDTH_BYTES, 2);
    }

    #[test]
    fn test_metrics_counts_revisions() {
        let hub = PartialsHub::new();
        let sid = hub.get_or_create("m1");
        hub.publish_partial(&sid, "hello", "", None, None);
        hub.publish_partial(&sid, "hello world", "", None, None);
        hub.publish_partial(&sid, "hello world", "", None, None);
        hub.publish_partial(&sid, "hello there", "", None, None);
        let m = hub.metrics(&sid);
        assert_eq!(m.partials, 4);
        assert_eq!(m.revisions, 2);
        assert_eq!(m.revision_rate, 0.5);
        let lat = m.latency_to_first_partial_ms.unwrap();
        assert!(lat >= 0.0);
        let v = serde_json::to_value(&m).unwrap();
        assert_eq!(v["session"], "m1");
        assert_eq!(v.as_object().unwrap().len(), 5);
    }

    #[test]
    fn test_metrics_empty_session() {
        let hub = PartialsHub::new();
        let sid = hub.get_or_create("m2");
        let m = hub.metrics(&sid);
        assert_eq!(m.partials, 0);
        assert_eq!(m.revision_rate, 0.0);
        assert!(m.latency_to_first_partial_ms.is_none());
        assert!(serde_json::to_value(&m).unwrap()["latency_to_first_partial_ms"].is_null());
    }

    #[test]
    fn test_first_partial_latch_does_not_move() {
        let hub = PartialsHub::new();
        let sid = hub.get_or_create("m3");
        hub.publish_partial(&sid, "a", "", None, None);
        let first = hub.metrics(&sid).latency_to_first_partial_ms;
        std::thread::sleep(Duration::from_millis(5));
        hub.publish_partial(&sid, "ab", "", None, None);
        assert_eq!(hub.metrics(&sid).latency_to_first_partial_ms, first);
    }

    #[test]
    fn final_event_carries_confirmed_split() {
        let hub = PartialsHub::new();
        let sid = hub.get_or_create("split");
        hub.publish_partial(&sid, "x", "", None, None);
        let f = hub.publish_final(&sid, "x y", "");
        assert_eq!(f.confirmed, f.text);
        assert_eq!(f.tentative, "");
        assert!(hub.metrics(&sid).latency_to_first_partial_ms.is_some());
    }

    // ---- tests/test_streaming_st_part4_gating.py ----

    #[test]
    fn test_final_text_none_until_finalized() {
        let hub = PartialsHub::new();
        let sid = hub.get_or_create("g1");
        hub.publish_partial(&sid, "hello wor", "", Some(""), Some("hello wor"));
        assert!(hub.final_text(&sid).is_none());
        hub.publish_final(&sid, "hello world", "");
        assert_eq!(hub.final_text(&sid).as_deref(), Some("hello world"));
    }

    #[test]
    fn test_confirmed_text_excludes_tentative() {
        let hub = PartialsHub::new();
        let sid = hub.get_or_create("g2");
        hub.publish_partial(&sid, "hello wor", "", Some("hello"), Some("wor"));
        assert_eq!(hub.confirmed_text(&sid), "hello");
        assert!(!hub.confirmed_text(&sid).contains("wor"));
    }

    #[test]
    fn test_confirmed_text_empty_before_any_event() {
        let hub = PartialsHub::new();
        let sid = hub.get_or_create("g3");
        assert_eq!(hub.confirmed_text(&sid), "");
    }

    #[test]
    fn submit_refused_until_finalized() {
        let hub = PartialsHub::new();
        // Python test publishes without get_or_create first.
        hub.publish_partial("st4-a", "hello wor", "", Some(""), Some("hello wor"));
        let sid = hub.get_or_create("st4-a");
        let err = hub.submit_response(&sid).unwrap_err();
        assert!(err.to_lowercase().contains("tentative"));
        let got = hub.final_response(&sid);
        assert_eq!(got["ready"], false);
        assert!(got["final_text"].is_null());
        // Session created by publish has no creation timestamp, like Python.
        assert!(hub.metrics(&sid).latency_to_first_partial_ms.is_none());
    }

    #[test]
    fn submit_after_finalize_returns_confirmed_final() {
        let hub = PartialsHub::new();
        let sid = hub.get_or_create("st4-b");
        hub.publish_partial(&sid, "hello wor", "", Some("hello"), Some("wor"));
        let fin = hub.publish_final(&sid, "hello world", "");
        let got = hub.final_response(&sid);
        assert_eq!(got["ready"], true);
        assert_eq!(got["final_text"], fin.text.as_str());
        let sub = hub.submit_response(&sid).unwrap();
        assert_eq!(sub["success"], true);
        assert_eq!(sub["submitted"], "hello world");
        assert!(!sub["submitted"].as_str().unwrap().contains("wor\n"));
    }

    // ---- tests/test_streaming_st_part5_metrics.py ----

    #[test]
    fn test_all_metrics_totals_and_by_engine() {
        let hub = PartialsHub::new();
        let a = hub.get_or_create("a");
        let b = hub.get_or_create("b");
        hub.publish_partial(&a, "one", "Windows Local", None, None);
        hub.publish_partial(&a, "one two", "Windows Local", None, None);
        hub.publish_partial(&b, "hi", "Sarvam", None, None);
        let m = hub.all_metrics();
        assert_eq!(m.totals.sessions, 2);
        assert_eq!(m.totals.partials, 3);
        assert_eq!(m.totals.revisions, 1);
        assert_eq!(m.by_engine["Windows Local"].partials, 2);
        assert_eq!(m.by_engine["Windows Local"].revision_rate, 0.5);
        assert_eq!(m.by_engine["Sarvam"].partials, 1);
        let v = serde_json::to_value(&m).unwrap();
        let row = &v["sessions"][0];
        assert_eq!(row["session"], "a");
        assert_eq!(row["engine"], "Windows Local");
        assert_eq!(row["closed"], false);
        assert!(row.get("latency_to_first_partial_ms").is_some());
        assert_eq!(v["totals"]["revision_rate"], 0.3333);
    }

    #[test]
    fn test_all_metrics_empty() {
        let hub = PartialsHub::new();
        let m = hub.all_metrics();
        assert_eq!(m.totals.sessions, 0);
        assert_eq!(m.totals.revision_rate, 0.0);
        assert!(m.by_engine.is_empty());
        assert_eq!(serde_json::to_value(&m).unwrap()["by_engine"], json!({}));
    }

    #[test]
    fn all_metrics_unknown_engine_bucket() {
        let hub = PartialsHub::new();
        hub.get_or_create("quiet");
        let m = hub.all_metrics();
        assert_eq!(m.by_engine["unknown"].partials, 0);
        assert_eq!(m.sessions[0].engine, "");
    }
}
