//! P1-7 / ST-1..5 transcript partials stream (`/api/transcribe/chunk|finalize|
//! partials|metrics|final|submit|stream`) and the `/ws/transcribe` WebSocket.

use std::sync::Arc;
use std::time::Instant;

use axum::body::{Body, Bytes};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};
use voice_audio::{resolve_speaker, UNIDENTIFIED};
use voice_config::latency::ms_since;
use voice_engines::TranscriptionEngine;
use voice_store::now_epoch;
use voice_text::{reconcile_events, SseOptions, StreamEvent};

use crate::http::{http_error, ok, Params, QueryMap};
use crate::state::AppState;

pub const MAX_CHUNK_BYTES: usize = 5 * 1024 * 1024;

/// Bind `sid` to `engine`, ending the previous engine's session on a switch.
async fn bind_engine(st: &AppState, sid: &str, engine: &Arc<dyn TranscriptionEngine>) {
    let bound = st.hub.engine_binding(sid);
    if bound.as_deref() == Some(engine.engine_id()) {
        return;
    }
    if let Some(prev_id) = bound {
        if let Some(prev) = st.registry.get(&prev_id) {
            if prev.engine_id() != engine.engine_id() && !st.cloud_blocked(prev.as_ref()) {
                let _ = prev.end_session(None).await;
            }
        }
    }
    if !st.cloud_blocked(engine.as_ref()) {
        if let Err(e) = engine.start_session(None).await {
            tracing::warn!("partials stream: could not start {}: {e}", engine.engine_id());
        }
    }
    st.hub.set_engine_binding(sid, engine.engine_id());
}

/// `_feed_session_engine`: feed PCM to the active engine and publish its partials.
async fn feed_session_engine(st: &AppState, sid: &str, pcm: &[u8]) -> Vec<StreamEvent> {
    let engine = st.transcriber.active_engine();
    bind_engine(st, sid, &engine).await;
    if st.cloud_blocked(engine.as_ref()) {
        // Local-only: cloud engines never receive audio.
        return Vec::new();
    }
    if let Err(e) = engine.feed_audio(pcm).await {
        tracing::warn!("partials stream: feed_audio failed on {}: {e}", engine.engine_id());
        return Vec::new();
    }
    let display = engine.display_name();
    let mut published = Vec::new();
    for item in engine.drain_partials() {
        let text = item.text().to_string();
        if text.trim().is_empty() {
            continue;
        }
        let (confirmed, tentative) = match item.confirmed() {
            Some(c) => (Some(c.to_string()), item.tentative().map(str::to_string)),
            None => engine.last_split(),
        };
        if let Some(ev) = st.hub.publish_partial(sid, &text, &display, confirmed.as_deref(), tentative.as_deref()) {
            st.relay.spawn_relay(&ev);
            published.push(ev);
        }
    }
    published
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
    let engine = st
        .hub
        .engine_binding(&sid)
        .and_then(|id| st.registry.get(&id))
        .unwrap_or_else(|| st.transcriber.active_engine());
    let t0 = Instant::now();
    let raw_final = if st.cloud_blocked(engine.as_ref()) {
        String::new()
    } else {
        match engine.end_session(None).await {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!("partials stream: end_session failed on {}: {e}", engine.engine_id());
                String::new()
            }
        }
    };
    st.hub.clear_engine_binding(&sid);
    let transcribe_ms = ms_since(t0);
    let display = engine.display_name();
    for item in engine.drain_partials() {
        if !item.text().trim().is_empty() {
            st.hub.publish_partial(&sid, item.text(), &display, None, None);
        }
    }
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
    let session = q.get("session").cloned().filter(|s| !s.is_empty());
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

async fn ws_session(st: Arc<AppState>, mut socket: WebSocket, session: Option<String>) {
    let mut cumulative: Vec<u8> = Vec::new();
    let mut chunk_index: u64 = 0;
    let stream_sid = session.map(|s| st.hub.get_or_create(&s));
    if let Some(sid) = &stream_sid {
        if st.hub.engine_binding(sid).is_none() {
            let active = st.transcriber.active_engine();
            if !st.cloud_blocked(active.as_ref()) {
                let _ = active.start_session(None).await;
            }
            st.hub.set_engine_binding(sid, active.engine_id());
        }
    }
    let ready = json!({
        "type": "STREAM_READY",
        "active_engine": st.transcriber.active_engine_name(),
        "local_only": st.transcriber.local_only(),
    });
    if !send_json(&mut socket, ready).await {
        return;
    }
    while let Some(msg) = socket.recv().await {
        let msg = match msg {
            Ok(m) => m,
            Err(e) => {
                tracing::info!("Streaming client disconnected from /ws/transcribe: {e}");
                break;
            }
        };
        match msg {
            Message::Binary(bytes) if !bytes.is_empty() => {
                cumulative.extend_from_slice(&bytes);
                chunk_index += 1;
                let active = st.transcriber.active_engine();
                let res = if st.cloud_blocked(active.as_ref()) {
                    json!({"is_final": false, "partial": "", "chunk_index": chunk_index})
                } else {
                    st.transcriber.transcribe_chunk_stream(&bytes, &cumulative, chunk_index).await
                };
                let partial = res.get("partial").and_then(Value::as_str).unwrap_or("").to_string();
                let out = json!({
                    "type": "PARTIAL_TRANSCRIPT",
                    "text": partial,
                    "chunk_index": chunk_index,
                    "is_final": res.get("is_final").and_then(Value::as_bool).unwrap_or(false),
                });
                if !send_json(&mut socket, out).await {
                    break;
                }
                if let Some(sid) = &stream_sid {
                    let active = st.transcriber.active_engine();
                    if st.hub.engine_binding(sid).as_deref() != Some(active.engine_id()) {
                        if !st.cloud_blocked(active.as_ref()) {
                            let _ = active.start_session(None).await;
                        }
                        st.hub.set_engine_binding(sid, active.engine_id());
                    }
                    if !partial.is_empty() {
                        st.hub.publish_partial(sid, &partial, &active.display_name(), None, None);
                    }
                }
            }
            Message::Text(text) if !text.is_empty() => {
                let data: Value = match serde_json::from_str(&text) {
                    Ok(v) => v,
                    Err(e) => {
                        tracing::error!("WebSocket transcription error: {e}");
                        break;
                    }
                };
                if data.get("action").and_then(Value::as_str) != Some("FINISH") {
                    continue;
                }
                let payload = ws_finish(&st, &data, &cumulative).await;
                let final_text = payload["transcript"].as_str().unwrap_or("").to_string();
                let engine = payload["engine"].as_str().unwrap_or("unknown").to_string();
                if !send_json(&mut socket, json!({"type": "FINAL_TRANSCRIPT", "payload": payload})).await {
                    break;
                }
                if let Some(sid) = &stream_sid {
                    st.hub.clear_engine_binding(sid);
                    st.hub.publish_final(sid, &final_text, &engine);
                }
                cumulative.clear();
                chunk_index = 0;
            }
            Message::Close(_) => {
                tracing::info!("Streaming client disconnected from /ws/transcribe");
                break;
            }
            _ => {}
        }
    }
}

async fn ws_finish(st: &AppState, data: &Value, cumulative: &[u8]) -> Value {
    let tone = data.get("tone").and_then(Value::as_str).unwrap_or("clean").to_string();
    let apply_dict = truthy(data.get("apply_dictionary"), true);
    let apply_snips = truthy(data.get("apply_snippets"), true);
    let ws_language = data.get("language").and_then(Value::as_str).map(str::to_string);
    let explicit = data.get("speaker_id").and_then(Value::as_str);
    let speaker = resolve_speaker(&st.speakers, cumulative, explicit, truthy(data.get("identify_speaker"), true));

    let t_total = Instant::now();
    let t0 = Instant::now();
    let audio: &[u8] = if cumulative.is_empty() { b"dummy" } else { cumulative };
    let stt = st.transcriber.transcribe_audio_bytes(audio, "stream_finish.wav", ws_language.as_deref()).await;
    let transcribe_ms = ms_since(t0);
    let raw = stt.get("transcript").and_then(Value::as_str).unwrap_or("").to_string();
    let lang_for_dict = match stt.get("language_code").and_then(Value::as_str) {
        Some(l) if !l.is_empty() => Some(l.to_string()),
        _ => ws_language.clone(),
    };

    let t1 = Instant::now();
    let (final_text, reps) = {
        let last = st.last_finalized();
        let mut dict = st.dictionary.lock();
        if let Some(edit) = dict.detect_and_apply_in_place_edit(&raw, &last) {
            (
                edit.get("corrected").and_then(Value::as_str).unwrap_or("").to_string(),
                edit.get("replacements").cloned().unwrap_or_else(|| json!([])),
            )
        } else if apply_dict {
            let scope = speaker.get("scope_speaker").and_then(Value::as_str);
            let res = dict.apply(&raw, &tone, apply_snips, lang_for_dict.as_deref(), scope);
            (
                res.get("corrected").and_then(Value::as_str).unwrap_or("").to_string(),
                res.get("replacements").cloned().unwrap_or_else(|| json!([])),
            )
        } else {
            (raw.clone(), json!([]))
        }
    };
    let correct_ms = ms_since(t1);
    let latency = stt.get("latency_ms").cloned().unwrap_or(json!(0));
    st.flow.add_transcription(&final_text, latency.as_f64().unwrap_or(0.0));
    let mut timings = Map::new();
    timings.insert("transcribe_ms".into(), json!(transcribe_ms));
    timings.insert("correct_ms".into(), json!(correct_ms));
    timings.insert("total_ms".into(), json!(ms_since(t_total)));
    st.latency.record(&timings);

    let language_code = match stt.get("language_code").and_then(Value::as_str) {
        Some(l) if !l.is_empty() => json!(l),
        _ => json!(ws_language),
    };
    let payload = json!({
        "success": true,
        "transcript": final_text,
        "raw_transcript": raw,
        "replacements": reps,
        "tone": tone,
        "engine": stt.get("engine").cloned().unwrap_or(json!("unknown")),
        "language_code": language_code,
        "speaker_id": speaker.get("speaker_id").cloned().unwrap_or(json!(UNIDENTIFIED)),
        "speaker_confidence": speaker.get("speaker_confidence").cloned().unwrap_or(json!(0.0)),
        "speaker_source": speaker.get("speaker_source").cloned().unwrap_or(json!("unidentified")),
        "timings": timings,
        "timestamp": now_epoch(),
    });
    st.log_history(payload.clone());
    payload
}
