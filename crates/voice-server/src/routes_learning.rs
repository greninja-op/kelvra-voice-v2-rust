//! Phase B review and removal endpoints plus the learning-metrics endpoint.
//!
//! All local-only: nothing here reaches the network. Shapes follow the existing
//! http.rs conventions (Params for query/body validation, ok/http_error).

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::response::Response;
use serde_json::{json, Value};

use crate::http::{http_error, ok, parse_model, Params, QueryMap};
use crate::models::{LearningCandidateRequest, LearningResetRequest};
use crate::state::AppState;

/// `GET /api/learning/rules`: active learned/auto rules with evidence counts.
pub async fn rules(State(st): State<Arc<AppState>>) -> Response {
    let rules = st.dictionary.lock().learned_rules();
    ok(json!({"rules": rules, "count": rules.len()}))
}

/// `GET /api/learning/candidates`: pending candidates with observations/conflicts.
pub async fn candidates(State(st): State<Arc<AppState>>) -> Response {
    let cands = st.dictionary.lock().learning_candidates();
    let min_obs = voice_store::min_observations_from_env();
    ok(json!({"candidates": cands, "count": cands.len(), "min_observations": min_obs}))
}

/// `POST /api/learning/candidates/accept` (body `{wrong, right?}`).
pub async fn accept(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<LearningCandidateRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match st.dictionary.lock().accept_candidate(&req.wrong, req.right.as_deref()) {
        Some(v) => ok(json!({"success": true, "accepted": v})),
        None => http_error(404, "No matching pending candidate."),
    }
}

/// `POST /api/learning/candidates/dismiss` (body `{wrong, right?}`).
pub async fn dismiss(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<LearningCandidateRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match st.dictionary.lock().dismiss_candidate(&req.wrong, req.right.as_deref()) {
        Some(v) => ok(json!({"success": true, "dismissed": v})),
        None => http_error(404, "No matching pending candidate."),
    }
}

/// `DELETE /api/learning/rules/{phrase}?language=&speaker_id=`.
///
/// Removes a learned rule, records a `rule_removed` event, and suppresses
/// re-learning that exact pair for 30 days.
pub async fn remove_rule(State(st): State<Arc<AppState>>, Path(phrase): Path<String>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let language = p.opt_str("language");
    let speaker_id = p.opt_str("speaker_id");
    if let Err(r) = p.finish() {
        return r;
    }
    match st.dictionary.lock().remove_learned_rule(&phrase, language.as_deref(), speaker_id.as_deref()) {
        Some(removed) => ok(json!({"success": true, "removed": phrase, "was": removed, "suppressed_days": 30})),
        None => http_error(404, format!("Learned rule '{phrase}' not found.")),
    }
}

/// `POST /api/learning/reset` (fail-closed: requires `{"confirm": true}`).
pub async fn reset(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<LearningResetRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if !req.confirm {
        return http_error(400, "Refusing to reset learning without {\"confirm\": true}.");
    }
    let res = st.dictionary.lock().reset_learning();
    let mut out = serde_json::Map::new();
    out.insert("success".into(), json!(true));
    if let Value::Object(m) = res {
        out.extend(m);
    }
    ok(Value::Object(out))
}

/// `GET /api/learning/metrics?days=30`: per-day + totals, local only.
pub async fn metrics(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let days = p.int_or("days", 30);
    if let Err(r) = p.finish() {
        return r;
    }
    let mut m = st.db.correction_metrics(days);
    // Fold in latency medians/p95 from the existing tracker.
    if let Value::Object(obj) = &mut m {
        let lat = st.latency.snapshot();
        let p50 = lat.get("p50").cloned().unwrap_or(json!({}));
        obj.insert(
            "latency".into(),
            json!({
                "transcribe_ms_p50": p50.get("transcribe_ms").cloned().unwrap_or(Value::Null),
                "first_partial_ms_p50": p50.get("first_partial_ms").cloned().unwrap_or(Value::Null),
                "transcribe_ms_p95": pct(&lat, "transcribe_ms", 95.0),
                "first_partial_ms_p95": pct(&lat, "first_partial_ms", 95.0),
            }),
        );
        obj.insert("learned_rule_hits".into(), json!(st.db.learned_rule_hits()));
    }
    ok(m)
}

/// Percentile over the tracker's `last_n` tail for a stage (approximate p95).
fn pct(snapshot: &Value, stage: &str, p: f64) -> Value {
    let arr = snapshot.get("last_n").and_then(|v| v.get(stage)).and_then(Value::as_array);
    let Some(arr) = arr else { return Value::Null };
    let mut v: Vec<f64> = arr.iter().filter_map(Value::as_f64).collect();
    if v.is_empty() {
        return Value::Null;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = (((p / 100.0) * (v.len() as f64 - 1.0)).round() as usize).min(v.len() - 1);
    json!(v[idx])
}
