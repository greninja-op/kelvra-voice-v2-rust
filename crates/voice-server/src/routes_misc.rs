//! Stats/milestones, history and transcript memory, bridge dispatch, flow
//! intelligence, and the Wispr suite (notetaker, transforms, style).

use std::sync::Arc;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::response::Response;
use serde_json::{json, Value};
use voice_store::normalize_conversation_id;

use crate::http::{http_error, ok, parse_model, Params, QueryMap};
use crate::models::*;
use crate::state::AppState;

fn with_latency(st: &AppState, mut v: Value) -> Value {
    if let Value::Object(m) = &mut v {
        m.insert("latency".into(), st.latency.snapshot());
        m.insert("latency_budgets".into(), voice_config::latency::budgets_json());
    }
    v
}

/// `GET /api/stats` and `GET /api/milestones` (the first `/api/stats`
/// registration, flow-intelligence summary, is the one FastAPI serves).
pub async fn stats(State(st): State<Arc<AppState>>) -> Response {
    ok(with_latency(&st, st.flow.get_summary()))
}

/// `POST /api/milestones/simulate-10k` (body optional).
pub async fn simulate_10k(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<SimulateWordsRequest>(&body, Some(SimulateWordsRequest::default())) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let summary = st.flow.set_words(req.total_words);
    ok(json!({
        "success": true,
        "message": format!("Total words updated to {}. 10K Auto-Intent reasoning active!", req.total_words),
        "stats": summary,
    }))
}

/// `GET /api/history` (the first registration: the in-memory buffer).
pub async fn history(State(st): State<Arc<AppState>>) -> Response {
    ok(Value::Array(st.history_snapshot()))
}

/// `GET /api/history/search?q=&limit=20`.
pub async fn history_search(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let query = p.str_or("q", "");
    let limit = p.int_or("limit", 20);
    if let Err(r) = p.finish() {
        return r;
    }
    ok(Value::Array(st.db.search_sessions(&query, limit)))
}

/// `POST /api/history/correct`.
pub async fn history_correct(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<TranscriptCorrectRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(replacement) = voice_store::parse_correction(&req.text) else {
        return ok(json!({"is_correction": false, "resolved": null}));
    };
    let conv = match normalize_conversation_id(Some(&req.conversation_id)) {
        Ok(c) => c,
        Err(e) => return http_error(400, e),
    };
    let res = st.db.apply_multiturn_correction(&replacement, req.prior_session_id.trim(), &conv, &req.text);
    if res.get("applied").and_then(Value::as_bool) != Some(true) {
        let reason = res.get("reason").and_then(Value::as_str).unwrap_or("no prior turn").to_string();
        return http_error(404, reason);
    }
    let mut out = serde_json::Map::new();
    out.insert("is_correction".into(), json!(true));
    if let Value::Object(m) = res {
        out.extend(m);
    }
    ok(Value::Object(out))
}

/// `GET /api/history/conversation?conversation_id=&limit=100`.
pub async fn history_conversation(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let conversation_id = p.str_or("conversation_id", "");
    let limit = p.int_or("limit", 100);
    if let Err(r) = p.finish() {
        return r;
    }
    let conv = match normalize_conversation_id(Some(&conversation_id)) {
        Ok(c) => c,
        Err(e) => return http_error(400, e),
    };
    if conv.is_empty() {
        return ok(json!([]));
    }
    ok(Value::Array(st.db.get_conversation_turns(&conv, limit)))
}

/// `POST /api/history/redact`.
pub async fn history_redact(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<TranscriptRedactRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let res = st.db.redact_session(&req.session_id);
    if res.get("applied").and_then(Value::as_bool) != Some(true) {
        let reason = res.get("reason").and_then(Value::as_str).unwrap_or("turn not found").to_string();
        return http_error(404, reason);
    }
    // Also redact the in-memory buffer and history.json copies.
    st.redact_history(&req.session_id);
    ok(res)
}

/// `DELETE /api/history/session/{session_id}`.
pub async fn history_delete(State(st): State<Arc<AppState>>, Path(session_id): Path<String>) -> Response {
    if !st.db.delete_session(&session_id) {
        return http_error(404, "turn not found");
    }
    ok(json!({"success": true, "id": session_id}))
}

/// `GET /api/history/retention`.
pub async fn history_retention(State(st): State<Arc<AppState>>) -> Response {
    ok(st.db.get_retention_info(None))
}

/// `POST /api/history/purge` (fail-closed without a scope).
pub async fn history_purge(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<TranscriptPurgeRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let no_conv = req.conversation_id.trim().is_empty();
    if req.retention_days.is_some() && no_conv && req.older_than.is_none() && !req.purge_all {
        return ok(st.db.purge_expired(req.retention_days));
    }
    if req.older_than.is_some() && no_conv && !req.purge_all {
        return ok(st.db.purge_transcripts("", req.older_than, false));
    }
    let res = st.db.purge_transcripts(&req.conversation_id, req.older_than, req.purge_all);
    if req.purge_all {
        // Correction events share the data lifecycle: a full purge clears them too.
        let corr = st.db.purge_all_corrections();
        let mut out = res;
        if let Value::Object(m) = &mut out {
            m.insert("correction_events_purged".into(), json!(corr));
        }
        return ok(out);
    }
    ok(res)
}

/// `POST /api/bridge/dispatch`: form POST to CLI-Workflow `/api/workflow/dispatch`.
pub async fn bridge_dispatch(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<BridgeDispatchRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let base = st.config.cli_workflow_url.clone();
    let provenance = format!("EchoScribe Voice Direct ({})", chrono::Local::now().format("%H:%M:%S"));
    let form = [
        ("prompt", req.transcript.as_str()),
        ("cli_preference", req.cli_preference.as_str()),
        ("difficulty", req.difficulty.as_str()),
        ("provenance", provenance.as_str()),
    ];
    let result = st
        .http
        .post(format!("{base}/api/workflow/dispatch"))
        .form(&form)
        .timeout(Duration::from_secs(10))
        .send()
        .await;
    let failure = |e: String| {
        tracing::warn!("Bridge dispatch connection failure: {e}");
        ok(json!({
            "success": false,
            "dispatched": false,
            "error": format!("Could not reach CLI-Workflow at {base}: {e}"),
        }))
    };
    match result {
        Ok(resp) => {
            let status = resp.status().as_u16();
            let text = match resp.text().await {
                Ok(t) => t,
                Err(e) => return failure(e.without_url().to_string()),
            };
            if status == 200 {
                match serde_json::from_str::<Value>(&text) {
                    Ok(v) => ok(json!({"success": true, "dispatched": true, "swarm_response": v})),
                    Err(e) => failure(e.to_string()),
                }
            } else {
                ok(json!({
                    "success": false,
                    "dispatched": false,
                    "error": format!("CLI-Workflow returned {status}: {text}"),
                }))
            }
        }
        Err(e) => failure(e.without_url().to_string()),
    }
}

/// `POST /api/flow/correct`.
pub async fn flow_correct(body: Bytes) -> Response {
    match parse_model::<voice_text::FlowCorrectRequest>(&body, None) {
        Ok((req, _)) => ok(voice_text::FlowIntelligence::flow_correct(&req)),
        Err(r) => r,
    }
}

/// `POST /api/command/apply`.
pub async fn command_apply(body: Bytes) -> Response {
    match parse_model::<voice_text::CommandApplyRequest>(&body, None) {
        Ok((req, _)) => ok(voice_text::FlowIntelligence::command_apply(&req)),
        Err(r) => r,
    }
}

/// `GET /api/app-profiles`.
pub async fn app_profiles() -> Response {
    ok(voice_text::app_profiles_response())
}

// ---------------------------------------------------------------- Wispr suite

/// `POST /api/notetaker/summarize`. Offline heuristics while local-only is on.
pub async fn notetaker_summarize(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<voice_text::NoteSummarizeRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    ok(st.notetaker.summarize_transcript(&req.transcript, req.title.as_deref()).await)
}

/// `GET /api/notetaker/notes`.
pub async fn notes_list(State(st): State<Arc<AppState>>) -> Response {
    ok(json!({"notes": st.notetaker.list_notes()}))
}

/// `POST /api/notetaker/notes`.
pub async fn notes_save(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<voice_text::NoteSaveRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let saved = st.notetaker.save_note_entry(req.to_map());
    ok(json!({"success": true, "note": saved}))
}

/// `DELETE /api/notetaker/notes/{note_id}`.
pub async fn notes_delete(State(st): State<Arc<AppState>>, Path(note_id): Path<String>) -> Response {
    if !st.notetaker.delete_note_entry(&note_id) {
        return http_error(404, "Note not found");
    }
    ok(json!({"success": true, "id": note_id}))
}

/// `POST /api/transforms/apply`. Offline heuristics while local-only is on.
pub async fn transforms_apply(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<TransformApplyRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    ok(st.transforms.transform(&req.text, &req.transform).await)
}

/// `GET /api/style/settings`.
pub async fn style_get(State(st): State<Arc<AppState>>) -> Response {
    ok(st.style.get_settings())
}

/// `POST /api/style/settings` (`exclude_unset` semantics).
pub async fn style_update(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (_req, raw) = match parse_model::<StyleSettingsRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    ok(st.style.update_settings(&style_updates(&raw)))
}
