//! P1-7 / ST-1..5 transcript partials stream (`/api/transcribe/chunk|finalize|
//! partials|metrics|final|submit|stream`) and the `/ws/transcribe` WebSocket.
//!
//! Every stream (one hub session on the chunk route, one utterance on a
//! socket, one native capture) owns a private engine [`StreamSession`], so
//! concurrent streams never share engine state. Engines without a private
//! session type are leased: a second concurrent stream on them is refused
//! with `engine_busy`.
//!
//! `/ws/transcribe[?session=]` contract (fields are additive to the original):
//! - on connect: `STREAM_READY {active_engine, local_only, session, engine_id,
//!   streaming_type, streaming}`, then `ERROR` if the engine cannot stream
//!   (`local_only` is reported once per socket).
//! - binary frame = raw 16 kHz mono PCM16 LE. Every new partial is sent as
//!   `PARTIAL_TRANSCRIPT {text, confirmed, tentative, seq, session,
//!   chunk_index, is_final: false, engine}`; `seq` is the hub event seq of
//!   that session. With no new text, an ack frame (`text: ""`, `ack: true`)
//!   goes out at most every [`WS_ACK_EVERY`] chunks so senders can track
//!   `chunk_index`.
//! - `{"action":"FINISH", tone, apply_dictionary, apply_snippets, language,
//!   speaker_id, identify_speaker}`: final raw text from the session, the
//!   correction stage, history, hub final, then `FINAL_TRANSCRIPT {payload,
//!   session, seq}` with `payload.session` and `payload.next_session`; the
//!   socket continues on `next_session`.
//! - `{"action":"CANCEL"}`: discards the utterance (no history), replies
//!   `CANCELLED {session, next_session}`.
//! - `ERROR {error, detail}` for engine/decode problems and malformed JSON;
//!   the socket stays open.
//! - Not implemented: `RESUME`/replay after reconnect. A reconnecting client
//!   starts a new utterance; already-sent audio of an unfinished utterance
//!   is lost.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use tokio::sync::Mutex as AsyncMutex;
use voice_audio::{resolve_speaker, UNIDENTIFIED};
use voice_config::latency::ms_since;
use voice_engines::transcriber::LOCAL_ONLY_BLOCK_MESSAGE;
use voice_engines::{wav_from_pcm16, PartialItem, StreamOpenError, StreamSession};
use voice_store::now_epoch;
use voice_text::{reconcile_events, SseOptions, StreamEvent};

use crate::http::{http_error, ok, Params, QueryMap};
use crate::routes_transcribe::correct_stage;
use crate::state::AppState;

pub const MAX_CHUNK_BYTES: usize = 5 * 1024 * 1024;
/// Ack cadence when a binary frame produced no new text.
pub const WS_ACK_EVERY: u64 = 10;
/// How often a socket checks for background (cloud re-decode) partials.
const WS_TICK: Duration = Duration::from_millis(200);
/// Chunk-route streams that never finalize are dropped after this.
const CHUNK_STREAM_TTL: Duration = Duration::from_secs(15 * 60);

/// A stream shared between requests of one hub session.
pub type SharedStream = Arc<AsyncMutex<Box<dyn StreamSession>>>;

struct ChunkEntry {
    stream: SharedStream,
    touched: Instant,
}

/// The native capture stream: a task that owns the session while frames
/// arrive, and hands it back when the frame channel closes.
pub struct NativeStream {
    pub sid: String,
    pub engine: String,
    pub task: tokio::task::JoinHandle<Box<dyn StreamSession>>,
}

/// Live engine streams owned by the server (one field on `AppState`).
#[derive(Default)]
pub struct StreamSessions {
    chunk: Mutex<HashMap<String, ChunkEntry>>,
    native: Mutex<Option<NativeStream>>,
}

impl StreamSessions {
    fn chunk_get(&self, sid: &str) -> Option<SharedStream> {
        let mut m = self.chunk.lock();
        let e = m.get_mut(sid)?;
        e.touched = Instant::now();
        Some(e.stream.clone())
    }

    fn chunk_insert(&self, sid: &str, s: Box<dyn StreamSession>) -> SharedStream {
        let stream: SharedStream = Arc::new(AsyncMutex::new(s));
        let mut m = self.chunk.lock();
        m.retain(|_, e| e.touched.elapsed() < CHUNK_STREAM_TTL);
        m.insert(sid.to_string(), ChunkEntry { stream: stream.clone(), touched: Instant::now() });
        stream
    }

    fn chunk_remove(&self, sid: &str) -> Option<SharedStream> {
        self.chunk.lock().remove(sid).map(|e| e.stream)
    }

    /// Number of open chunk-route streams.
    pub fn chunk_count(&self) -> usize {
        self.chunk.lock().len()
    }

    /// Install the native stream, returning the one it replaces.
    pub fn set_native(&self, ns: NativeStream) -> Option<NativeStream> {
        self.native.lock().replace(ns)
    }

    pub fn take_native(&self) -> Option<NativeStream> {
        self.native.lock().take()
    }

    pub fn native_session_id(&self) -> Option<String> {
        self.native.lock().as_ref().map(|n| n.sid.clone())
    }
}

/// `(confirmed, tentative)` of a partial; plain text is fully tentative.
pub(crate) fn split_of(item: &PartialItem) -> (String, String) {
    match item.confirmed() {
        Some(c) => (c.to_string(), item.tentative().unwrap_or("").to_string()),
        None => (String::new(), item.text().to_string()),
    }
}

/// Publish partials to the hub (and the mobile relay when `relay`).
pub(crate) fn publish_items(st: &AppState, sid: &str, display: &str, items: Vec<PartialItem>, relay: bool) -> Vec<StreamEvent> {
    let mut published = Vec::new();
    for item in items {
        if item.text().trim().is_empty() {
            continue;
        }
        let (c, t) = split_of(&item);
        if let Some(ev) = st.hub.publish_partial(sid, item.text(), display, Some(&c), Some(&t)) {
            if relay {
                st.relay.spawn_relay(&ev);
            }
            published.push(ev);
        }
    }
    published
}

/// The chunk-route stream of `sid`, opened on the active engine. Switching
/// engines mid-session discards the previous stream (no upload).
async fn chunk_stream(st: &AppState, sid: &str) -> Option<SharedStream> {
    let engine = st.transcriber.active_engine();
    if st.hub.engine_binding(sid).as_deref() != Some(engine.engine_id()) {
        if let Some(old) = st.streams.chunk_remove(sid) {
            old.lock().await.cancel().await;
        }
        st.hub.set_engine_binding(sid, engine.engine_id());
        if !st.cloud_blocked(engine.as_ref()) {
            match st.transcriber.open_stream(Some(engine.clone()), None).await {
                Ok(s) => {
                    st.streams.chunk_insert(sid, s);
                }
                Err(e) => tracing::warn!("partials stream: could not start {}: {e}", engine.engine_id()),
            }
        }
    }
    let stream = st.streams.chunk_get(sid)?;
    let blocked = st.transcriber.local_only() && stream.lock().await.is_cloud();
    if blocked {
        // Local-only switched on mid-session: cloud engines get nothing more.
        if let Some(s) = st.streams.chunk_remove(sid) {
            s.lock().await.cancel().await;
        }
        return None;
    }
    Some(stream)
}

/// `_feed_session_engine`: feed PCM to the session's stream and publish its partials.
async fn feed_session_engine(st: &AppState, sid: &str, pcm: &[u8]) -> Vec<StreamEvent> {
    let Some(stream) = chunk_stream(st, sid).await else {
        return Vec::new();
    };
    let mut s = stream.lock().await;
    if let Err(e) = s.feed(pcm).await {
        tracing::warn!("partials stream: feed failed on {}: {e}", s.engine_id());
        return Vec::new();
    }
    if let Some(e) = s.take_error() {
        tracing::warn!("partials stream: decode failed on {}: {e}", s.engine_id());
    }
    let display = s.display_name();
    let items = s.drain_partials();
    publish_items(st, sid, &display, items, true)
}

/// `POST /api/transcribe/chunk?session=` (raw 16-bit mono PCM body).
pub async fn chunk(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>, body: Bytes) -> Response {
    let mut p = Params::query(&q);
    let session = p.opt_str("session").unwrap_or_default();
    if let Err(r) = p.finish() {
        return r;
    }
    let sid = st.hub.get_or_create(&session);
    if st.hub.is_closed(&sid) {
        return http_error(410, "Session already finalized; start a new session for the next utterance.");
    }
    if body.is_empty() {
        return http_error(400, "Empty audio chunk.");
    }
    if body.len() > MAX_CHUNK_BYTES {
        return http_error(413, "Audio chunk too large.");
    }
    let t_total = Instant::now();
    st.latency.session_chunk(&sid);
    let t0 = Instant::now();
    let events = feed_session_engine(&st, &sid, &body).await;
    let transcribe_ms = ms_since(t0);
    let mut timings = Map::new();
    timings.insert("transcribe_ms".into(), json!(transcribe_ms));
    timings.insert("total_ms".into(), json!(ms_since(t_total)));
    if !events.is_empty() {
        if let Some(fp) = st.latency.note_partial(&sid) {
            timings.insert("first_partial_ms".into(), json!(fp));
        }
    }
    st.latency.record(&timings);
    ok(json!({"success": true, "session": sid, "events": events, "timings": timings}))
}

/// `POST /api/transcribe/finalize?session=`.
pub async fn finalize(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let session = p.opt_str("session").unwrap_or_default();
    if let Err(r) = p.finish() {
        return r;
    }
    if session.trim().is_empty() {
        return http_error(400, "Query param 'session' is required.");
    }
    let sid = st.hub.get_or_create(&session);
    if st.hub.is_closed(&sid) {
        let all = st.hub.events_since(&sid, 0);
        let final_ev = all.iter().rev().find(|e| e.is_final_event()).cloned();
        let mut replay = Map::new();
        replay.insert("transcribe_ms".into(), json!(0.0));
        replay.insert("total_ms".into(), json!(0.0));
        if let Some(fp) = st.latency.get_first_partial(&sid) {
            replay.insert("first_partial_ms".into(), json!(fp));
        }
        return ok(json!({
            "success": true,
            "session": sid,
            "final": final_ev,
            "reconciled": reconcile_events(&all),
            "timings": replay,
        }));
    }
    let t_total = Instant::now();
    let t0 = Instant::now();
    let (raw_final, display) = match st.streams.chunk_remove(&sid) {
        Some(stream) => {
            let mut s = stream.lock().await;
            let display = s.display_name();
            if st.transcriber.local_only() && s.is_cloud() {
                s.cancel().await;
                (String::new(), display)
            } else {
                match s.finish(None).await {
                    Ok(t) => (t, display),
                    Err(e) => {
                        tracing::warn!("partials stream: finish failed on {}: {e}", s.engine_id());
                        (String::new(), display)
                    }
                }
            }
        }
        None => (String::new(), st.transcriber.active_engine().display_name()),
    };
    st.hub.clear_engine_binding(&sid);
    let transcribe_ms = ms_since(t0);
    let final_event = st.hub.publish_final(&sid, &raw_final, &display);
    st.relay.spawn_relay(&final_event);
    let mut timings = Map::new();
    timings.insert("transcribe_ms".into(), json!(transcribe_ms));
    timings.insert("total_ms".into(), json!(ms_since(t_total)));
    if let Some(fp) = st.latency.get_first_partial(&sid) {
        timings.insert("first_partial_ms".into(), json!(fp));
    }
    st.latency.record(&timings);
    ok(json!({
        "success": true,
        "session": sid,
        "final": final_event,
        "reconciled": reconcile_events(&st.hub.events_since(&sid, 0)),
        "timings": timings,
        "metrics": st.hub.metrics(&sid),
    }))
}

/// `GET /api/transcribe/partials?session=&since=0` (session required).
pub async fn partials(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let session = p.required_str("session");
    let since = p.int_or("since", 0);
    if let Err(r) = p.finish() {
        return r;
    }
    let sid = st.hub.get_or_create(&session);
    ok(st.hub.partials_response(&sid, since))
}

/// `GET /api/transcribe/metrics[?session=]`.
pub async fn metrics(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let session = p.opt_str("session");
    if let Err(r) = p.finish() {
        return r;
    }
    match session.filter(|s| !s.is_empty()) {
        Some(s) => {
            let sid = st.hub.get_or_create(&s);
            ok(json!(st.hub.metrics(&sid)))
        }
        None => ok(json!(st.hub.all_metrics())),
    }
}

/// `GET /api/transcribe/final?session=`.
pub async fn final_text(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let session = p.required_str("session");
    if let Err(r) = p.finish() {
        return r;
    }
    let sid = st.hub.get_or_create(&session);
    ok(st.hub.final_response(&sid))
}

/// `POST /api/transcribe/submit?session=` (409 while still tentative).
pub async fn submit(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let session = p.required_str("session");
    if let Err(r) = p.finish() {
        return r;
    }
    let sid = st.hub.get_or_create(&session);
    match st.hub.submit_response(&sid) {
        Ok(v) => ok(v),
        Err(detail) => http_error(409, detail),
    }
}

/// `GET /api/transcribe/stream?session=&since=0` (SSE).
pub async fn stream(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let session = p.opt_str("session").unwrap_or_default();
    let since = p.int_or("since", 0);
    if let Err(r) = p.finish() {
        return r;
    }
    let sid = st.hub.get_or_create(&session);
    let rx = st.hub.sse_stream(&sid, since, SseOptions::default());
    let body_stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|frame| (Ok::<Bytes, std::io::Error>(Bytes::from(frame)), rx))
    });
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "text/event-stream; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
            (header::HeaderName::from_static("x-accel-buffering"), "no"),
            (header::ACCESS_CONTROL_ALLOW_ORIGIN, "*"),
        ],
        Body::from_stream(body_stream),
    )
        .into_response()
}

// ---------------------------------------------------------------- WebSocket

/// `WS /ws/transcribe[?session=]`.
pub async fn ws_transcribe(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>, ws: WebSocketUpgrade) -> Response {
    let session = q.get("session").cloned().filter(|s| !s.trim().is_empty());
    ws.on_upgrade(move |socket| ws_session(st, socket, session))
}

fn truthy(v: Option<&Value>, default: bool) -> bool {
    match v {
        None => default,
        Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

async fn send_json(socket: &mut WebSocket, v: Value) -> bool {
    socket.send(Message::Text(v.to_string())).await.is_ok()
}

async fn send_error(socket: &mut WebSocket, code: &str, detail: &str) -> bool {
    send_json(socket, json!({"type": "ERROR", "error": code, "detail": detail})).await
}

/// One utterance on a socket.
struct WsUtterance {
    sid: String,
    session: Option<Box<dyn StreamSession>>,
    open_error: Option<StreamOpenError>,
    display: String,
    engine_id: &'static str,
    streaming_type: &'static str,
    cumulative: Vec<u8>,
    chunk_index: u64,
    last_seq: i64,
    last_sent_chunk: u64,
    decode_error_sent: bool,
}

async fn open_utterance(st: &AppState, sid: String) -> WsUtterance {
    let active = st.transcriber.active_engine();
    let (session, open_error) = match st.transcriber.open_stream(Some(active.clone()), None).await {
        Ok(s) => (Some(s), None),
        Err(e) => (None, Some(e)),
    };
    let (display, engine_id, streaming_type) = match &session {
        Some(s) => (s.display_name(), s.engine_id(), s.streaming_type()),
        None => (active.display_name(), active.engine_id(), active.streaming_type()),
    };
    WsUtterance {
        sid,
        session,
        open_error,
        display,
        engine_id,
        streaming_type,
        cumulative: Vec::new(),
        chunk_index: 0,
        last_seq: 0,
        last_sent_chunk: 0,
        decode_error_sent: false,
    }
}

/// Send the open error of `utt`, each error code at most once per socket.
async fn report_open_error(
    socket: &mut WebSocket,
    err: Option<StreamOpenError>,
    reported: &mut HashSet<&'static str>,
) -> bool {
    match err {
        Some(e) if reported.insert(e.code()) => send_error(socket, e.code(), e.message()).await,
        _ => true,
    }
}

/// Send every new partial of the utterance. `None` when the socket is gone.
async fn ws_flush(st: &AppState, socket: &mut WebSocket, utt: &mut WsUtterance) -> Option<usize> {
    let Some(s) = utt.session.as_mut() else { return Some(0) };
    let items = s.drain_partials();
    let err = s.take_error();
    if let Some(e) = err {
        if !utt.decode_error_sent {
            utt.decode_error_sent = true;
            if !send_error(socket, "decode_failed", &e).await {
                return None;
            }
        }
    }
    let mut sent = 0;
    for item in items {
        if item.text().trim().is_empty() {
            continue;
        }
        let (confirmed, tentative) = split_of(&item);
        let Some(ev) = st.hub.publish_partial(&utt.sid, item.text(), &utt.display, Some(&confirmed), Some(&tentative))
        else {
            continue;
        };
        utt.last_seq = ev.seq;
        utt.last_sent_chunk = utt.chunk_index;
        let frame = json!({
            "type": "PARTIAL_TRANSCRIPT",
            "text": ev.text,
            "confirmed": ev.confirmed,
            "tentative": ev.tentative,
            "seq": ev.seq,
            "session": utt.sid,
            "chunk_index": utt.chunk_index,
            "is_final": false,
            "engine": utt.display,
        });
        if !send_json(socket, frame).await {
            return None;
        }
        sent += 1;
    }
    Some(sent)
}

enum WsEvent {
    Msg(Option<Result<Message, axum::Error>>),
    Tick,
}

async fn ws_session(st: Arc<AppState>, mut socket: WebSocket, session: Option<String>) {
    let mut sid = st.hub.get_or_create(session.as_deref().unwrap_or(""));
    if st.hub.is_closed(&sid) {
        // A finalized hub session cannot take new partials: start a fresh one.
        sid = st.hub.get_or_create("");
    }
    let mut reported: HashSet<&'static str> = HashSet::new();
    let mut utt = open_utterance(&st, sid).await;
    let ready = json!({
        "type": "STREAM_READY",
        "active_engine": st.transcriber.active_engine_name(),
        "local_only": st.transcriber.local_only(),
        "session": utt.sid,
        "engine_id": utt.engine_id,
        "streaming_type": utt.streaming_type,
        "streaming": utt.session.is_some(),
    });
    if !send_json(&mut socket, ready).await || !report_open_error(&mut socket, utt.open_error.clone(), &mut reported).await {
        return;
    }
    let mut tick = tokio::time::interval(WS_TICK);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        let ev = tokio::select! {
            m = socket.recv() => WsEvent::Msg(m),
            _ = tick.tick() => WsEvent::Tick,
        };
        let msg = match ev {
            WsEvent::Tick => {
                if ws_flush(&st, &mut socket, &mut utt).await.is_none() {
                    break;
                }
                continue;
            }
            WsEvent::Msg(None) => break,
            WsEvent::Msg(Some(Err(e))) => {
                tracing::info!("Streaming client disconnected from /ws/transcribe: {e}");
                break;
            }
            WsEvent::Msg(Some(Ok(m))) => m,
        };
        match msg {
            Message::Binary(bytes) if !bytes.is_empty() => {
                if bytes.len() > MAX_CHUNK_BYTES {
                    if !send_error(&mut socket, "chunk_too_large", "Audio frame larger than 5 MB was dropped.").await {
                        break;
                    }
                    continue;
                }
                utt.cumulative.extend_from_slice(&bytes);
                utt.chunk_index += 1;
                // Local-only switched on mid-utterance: a cloud stream gets nothing more.
                let blocked = utt.session.as_ref().map(|s| s.is_cloud()).unwrap_or(false) && st.transcriber.local_only();
                if blocked {
                    if let Some(mut s) = utt.session.take() {
                        s.cancel().await;
                    }
                    utt.open_error = Some(StreamOpenError::LocalOnly(LOCAL_ONLY_BLOCK_MESSAGE.to_string()));
                    if !report_open_error(&mut socket, utt.open_error.clone(), &mut reported).await {
                        break;
                    }
                }
                if let Some(s) = utt.session.as_mut() {
                    if let Err(e) = s.feed(&bytes).await {
                        tracing::warn!("ws stream: feed failed on {}: {e}", s.engine_id());
                        if !utt.decode_error_sent {
                            utt.decode_error_sent = true;
                            if !send_error(&mut socket, "decode_failed", &e.to_string()).await {
                                break;
                            }
                        }
                    }
                }
                let Some(sent) = ws_flush(&st, &mut socket, &mut utt).await else { break };
                if sent == 0 && utt.chunk_index - utt.last_sent_chunk >= WS_ACK_EVERY {
                    utt.last_sent_chunk = utt.chunk_index;
                    let ack = json!({
                        "type": "PARTIAL_TRANSCRIPT",
                        "text": "",
                        "confirmed": "",
                        "tentative": "",
                        "seq": utt.last_seq,
                        "session": utt.sid,
                        "chunk_index": utt.chunk_index,
                        "is_final": false,
                        "ack": true,
                    });
                    if !send_json(&mut socket, ack).await {
                        break;
                    }
                }
            }
            Message::Text(text) if !text.is_empty() => {
                let data: Value = match serde_json::from_str(&text) {
                    Ok(v) => v,
                    Err(e) => {
                        if !send_error(&mut socket, "bad_json", &format!("Malformed JSON text frame: {e}")).await {
                            break;
                        }
                        continue;
                    }
                };
                match data.get("action").and_then(Value::as_str) {
                    Some("FINISH") => {
                        let next_sid = st.hub.get_or_create("");
                        let (payload, err) = ws_finish(&st, &data, &mut utt, &next_sid).await;
                        if let Some((code, detail)) = err {
                            if !send_error(&mut socket, code, &detail).await {
                                break;
                            }
                        }
                        let final_text = payload["transcript"].as_str().unwrap_or("").to_string();
                        let engine = payload["engine"].as_str().unwrap_or("unknown").to_string();
                        st.hub.clear_engine_binding(&utt.sid);
                        let final_ev = st.hub.publish_final(&utt.sid, &final_text, &engine);
                        let frame = json!({
                            "type": "FINAL_TRANSCRIPT",
                            "payload": payload,
                            "session": utt.sid,
                            "seq": final_ev.seq,
                        });
                        if !send_json(&mut socket, frame).await {
                            break;
                        }
                        utt = open_utterance(&st, next_sid).await;
                        if !report_open_error(&mut socket, utt.open_error.clone(), &mut reported).await {
                            break;
                        }
                    }
                    Some("CANCEL") => {
                        if let Some(mut s) = utt.session.take() {
                            s.cancel().await;
                        }
                        // Close the hub session (SSE watchers) with an empty final; no history.
                        st.hub.clear_engine_binding(&utt.sid);
                        st.hub.publish_final(&utt.sid, "", &utt.display);
                        let next_sid = st.hub.get_or_create("");
                        let frame = json!({"type": "CANCELLED", "session": utt.sid, "next_session": next_sid});
                        if !send_json(&mut socket, frame).await {
                            break;
                        }
                        utt = open_utterance(&st, next_sid).await;
                        if !report_open_error(&mut socket, utt.open_error.clone(), &mut reported).await {
                            break;
                        }
                    }
                    // Unknown actions are ignored for forward compatibility.
                    _ => {}
                }
            }
            Message::Close(_) => {
                tracing::info!("Streaming client disconnected from /ws/transcribe");
                break;
            }
            _ => {}
        }
    }
    // Socket gone mid-utterance: discard, never upload.
    if let Some(mut s) = utt.session.take() {
        s.cancel().await;
    }
}

/// FINISH: final raw text, correction stage, history. Returns the payload and
/// an `(error, detail)` to report, if any.
async fn ws_finish(
    st: &AppState,
    data: &Value,
    utt: &mut WsUtterance,
    next_sid: &str,
) -> (Value, Option<(&'static str, String)>) {
    let tone = data.get("tone").and_then(Value::as_str).unwrap_or("clean").to_string();
    let apply_dict = truthy(data.get("apply_dictionary"), true);
    let apply_snips = truthy(data.get("apply_snippets"), true);
    let ws_language = data.get("language").and_then(Value::as_str).filter(|l| !l.is_empty()).map(str::to_string);
    let explicit = data.get("speaker_id").and_then(Value::as_str);
    let speaker = resolve_speaker(&st.speakers, &utt.cumulative, explicit, truthy(data.get("identify_speaker"), true));

    let t_total = Instant::now();
    let t0 = Instant::now();
    let mut err: Option<(&'static str, String)> = None;
    let mut detected: Option<String> = None;
    let mut engine_name = utt.display.clone();
    let raw = match utt.session.take() {
        Some(mut s) => match s.finish(ws_language.as_deref()).await {
            Ok(t) => {
                detected = s.last_detected_language();
                t
            }
            Err(e) => {
                tracing::warn!("ws stream: finish failed on {}: {e}", s.engine_id());
                err = Some(("decode_failed", e.to_string()));
                String::new()
            }
        },
        None => {
            // No session result (the stream could not open): one-shot decode of
            // the cumulative buffer, unless local-only blocks the engine.
            let active = st.transcriber.active_engine();
            if utt.cumulative.is_empty() || st.cloud_blocked(active.as_ref()) {
                String::new()
            } else {
                let wav = wav_from_pcm16(&utt.cumulative[..utt.cumulative.len() & !1], 16_000, 1);
                let stt = st.transcriber.transcribe_audio_bytes(&wav, "stream_finish.wav", ws_language.as_deref()).await;
                if let Some(e) = stt.get("engine").and_then(Value::as_str) {
                    engine_name = e.to_string();
                }
                if stt.get("success").and_then(Value::as_bool) == Some(true) {
                    detected = stt.get("language_code").and_then(Value::as_str).map(str::to_string);
                } else if utt.open_error.is_none() {
                    err = Some(("decode_failed", stt.get("error").and_then(Value::as_str).unwrap_or("Transcription failed").to_string()));
                }
                stt.get("transcript").and_then(Value::as_str).unwrap_or("").to_string()
            }
        }
    };
    let transcribe_ms = ms_since(t0);
    let lang_for_dict = detected.clone().filter(|l| !l.is_empty()).or_else(|| ws_language.clone());

    let t1 = Instant::now();
    let scope = speaker.get("scope_speaker").and_then(Value::as_str).map(str::to_string);
    let corrected =
        correct_stage(st, &raw, &tone, &tone, apply_dict, apply_snips, lang_for_dict.as_deref(), scope.as_deref());
    let correct_ms = ms_since(t1);
    st.flow.add_transcription(&corrected.final_text, transcribe_ms);
    let mut timings = Map::new();
    timings.insert("transcribe_ms".into(), json!(transcribe_ms));
    timings.insert("correct_ms".into(), json!(correct_ms));
    timings.insert("total_ms".into(), json!(ms_since(t_total)));
    st.latency.record(&timings);

    let mut payload = json!({
        "success": true,
        "transcript": corrected.final_text,
        "raw_transcript": raw,
        "replacements": corrected.replacements,
        "tone": corrected.tone,
        "engine": engine_name,
        "language_code": lang_for_dict,
        "speaker_id": speaker.get("speaker_id").cloned().unwrap_or(json!(UNIDENTIFIED)),
        "speaker_confidence": speaker.get("speaker_confidence").cloned().unwrap_or(json!(0.0)),
        "speaker_source": speaker.get("speaker_source").cloned().unwrap_or(json!("unidentified")),
        "timings": timings,
        "timestamp": now_epoch(),
        "session": utt.sid,
        "next_session": next_sid,
        "streaming_type": utt.streaming_type,
        "in_place_edit_applied": corrected.in_place,
    });
    if let Some((code, detail)) = &err {
        payload["error"] = json!(detail);
        payload["error_code"] = json!(code);
    }
    st.log_history(payload.clone());
    (payload, err)
}
