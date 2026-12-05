//! Dictionary, suggestions, dictation packs, snippets and auto-add routes.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};
use voice_store::PackError;

use crate::http::{http_error, internal_error, ok, parse_model, set_header, Params, QueryMap};
use crate::models::*;
use crate::state::AppState;

/// `POST /api/dictionary/apply`.
pub async fn apply(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<TextProcessRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let mut res = st.dictionary.lock().apply(
        &req.text,
        &req.tone,
        req.apply_snippets,
        req.language.as_deref(),
        req.speaker_id.as_deref(),
    );
    let corrected = res.get("corrected").and_then(Value::as_str).unwrap_or("").to_string();
    let intent = st.flow.predict_and_adapt_intent(&corrected);
    if let Value::Object(m) = &mut res {
        m.insert("intent_prediction".into(), intent);
    }
    ok(res)
}

/// `GET /api/dictionary` and `/api/dictionary/entries` (ETag + 304).
pub async fn get_all(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let data = st.dictionary.lock().get_all();
    let rev = data.get("revision").and_then(Value::as_str).unwrap_or("").to_string();
    let inm = headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .trim_matches('"')
        .to_string();
    let mut resp = if !inm.is_empty() && !rev.is_empty() && inm == rev {
        let mut r = (StatusCode::NOT_MODIFIED, "").into_response();
        r.headers_mut().remove(header::CONTENT_TYPE);
        r
    } else {
        ok(data)
    };
    if !rev.is_empty() {
        set_header(&mut resp, "etag", &format!("\"{rev}\""));
    }
    resp
}

/// `POST /api/dictionary`.
pub async fn add_word(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<WordRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let success =
        st.dictionary.lock().add_word(&req.phrase, &req.replacement, &req.category, "manual", &req.language, &req.speaker_id);
    if !success {
        return http_error(400, "Invalid phrase or replacement.");
    }
    ok(json!({
        "success": true,
        "phrase": req.phrase,
        "replacement": req.replacement,
        "category": req.category,
        "language": req.language,
        "speaker_id": req.speaker_id,
    }))
}

/// `DELETE /api/dictionary/{phrase}?language=&speaker_id=`.
pub async fn delete_word(State(st): State<Arc<AppState>>, Path(phrase): Path<String>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let language = p.opt_str("language");
    let speaker_id = p.opt_str("speaker_id");
    if let Err(r) = p.finish() {
        return r;
    }
    let success = st.dictionary.lock().remove_word(&phrase, language.as_deref(), speaker_id.as_deref());
    if !success {
        return http_error(404, format!("Phrase '{phrase}' not found in dictionary."));
    }
    ok(json!({"success": true, "removed": phrase}))
}

/// `GET /api/dictionary/suggestions`.
pub async fn suggestions(State(st): State<Arc<AppState>>) -> Response {
    ok(Value::Array(st.dictionary.lock().get_suggestions()))
}

/// `POST /api/dictionary/suggestions/accept`.
pub async fn accept_suggestion(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<SuggestionActionRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if !st.dictionary.lock().accept_suggestion(&req.phrase, req.replacement.as_deref()) {
        return http_error(404, "Suggestion not found.");
    }
    ok(json!({"success": true, "phrase": req.phrase, "action": "accepted"}))
}

/// `POST /api/dictionary/suggestions/dismiss`.
pub async fn dismiss_suggestion(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<SuggestionActionRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if !st.dictionary.lock().dismiss_suggestion(&req.phrase) {
        return http_error(404, "Suggestion not found.");
    }
    ok(json!({"success": true, "phrase": req.phrase, "action": "dismissed"}))
}

/// `POST /api/dictionary/auto-add`.
///
/// Phase B: a detected correction becomes a pending candidate (evidence-gated),
/// promoted to an active learned rule only after enough independent
/// observations. The legacy response keys (`success`, `detected_correction`)
/// are preserved; `status` and `observations` are added.
pub async fn auto_add(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<voice_text::AutoAddWatcherRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    // Reuse the existing diff detector to find the single changed span.
    let Some(cand) = voice_text::detect_post_paste_diff(&req.original_inserted, &req.current_field_text) else {
        // No single-token/merge candidate (identical or a multi-word rewrite).
        return ok(json!({
            "success": false,
            "detected_correction": Value::Null,
            "status": "ignored_rewrite",
            "observations": 0,
        }));
    };
    let min_obs = voice_store::min_observations_from_env();
    let res = st.dictionary.lock().observe_correction(
        &cand.spoken,
        &cand.replacement,
        "paste",
        &req.current_field_text,
        req.language.as_deref(),
        req.speaker_id.as_deref(),
        req.session_id.as_deref(),
        min_obs,
    );
    let status = res.get("status").and_then(Value::as_str).unwrap_or("observed").to_string();
    let promoted = status == "promoted";
    let detected = if status == "ignored_rewrite" || status == "ignored_formatting" {
        Value::Null
    } else {
        json!({"spoken": cand.spoken, "replacement": cand.replacement, "added_via": if promoted { "learned" } else { "pending" }})
    };
    let mut out = serde_json::Map::new();
    out.insert("success".into(), json!(promoted));
    out.insert("detected_correction".into(), detected);
    if let Value::Object(m) = res {
        for (k, v) in m {
            if k != "detected_correction" {
                out.insert(k, v);
            }
        }
    }
    ok(Value::Object(out))
}

// ---------------------------------------------------------------- packs

fn pack_error(name: &str, e: PackError) -> Response {
    match e {
        PackError::NotFound(_) => http_error(404, format!("Pack '{name}' not found.")),
        PackError::Invalid(m) | PackError::Runtime(m) => http_error(400, m),
    }
}

/// `GET /api/dictionary/packs`.
pub async fn list_packs(State(st): State<Arc<AppState>>) -> Response {
    let dict = st.dictionary.lock();
    ok(json!({"packs": st.packs.list_packs(&dict)}))
}

/// `GET /api/dictionary/packs/{pack_name}`.
pub async fn get_pack(State(st): State<Arc<AppState>>, Path(name): Path<String>) -> Response {
    let dict = st.dictionary.lock();
    match st.packs.get_pack(&dict, &name) {
        Ok(v) => ok(v),
        Err(e) => pack_error(&name, e),
    }
}

/// `POST /api/dictionary/packs/{pack_name}/install` (body optional).
pub async fn install_pack(State(st): State<Arc<AppState>>, Path(name): Path<String>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<PackInstallRequest>(&body, Some(PackInstallRequest::default())) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let mut dict = st.dictionary.lock();
    match st.packs.install_pack(&mut dict, &name, req.review) {
        Ok(v) => ok(v),
        Err(e) => pack_error(&name, e),
    }
}

/// `POST /api/dictionary/packs/{pack_name}/enable`.
pub async fn enable_pack(State(st): State<Arc<AppState>>, Path(name): Path<String>) -> Response {
    let mut dict = st.dictionary.lock();
    match st.packs.enable_pack(&mut dict, &name) {
        Ok(v) => ok(v),
        Err(e) => pack_error(&name, e),
    }
}

/// `POST /api/dictionary/packs/{pack_name}/disable`.
pub async fn disable_pack(State(st): State<Arc<AppState>>, Path(name): Path<String>) -> Response {
    let mut dict = st.dictionary.lock();
    match st.packs.disable_pack(&mut dict, &name) {
        Ok(v) => ok(v),
        Err(e) => pack_error(&name, e),
    }
}

/// `POST /api/dictionary/packs/{pack_name}/uninstall`.
pub async fn uninstall_pack(State(st): State<Arc<AppState>>, Path(name): Path<String>) -> Response {
    let mut dict = st.dictionary.lock();
    match st.packs.uninstall_pack(&mut dict, &name) {
        Ok(v) => ok(v),
        // Python only maps ValueError/RuntimeError here; anything else is a 500.
        Err(PackError::NotFound(_)) => internal_error(),
        Err(e) => pack_error(&name, e),
    }
}

// ---------------------------------------------------------------- snippets

fn snippets_json(st: &AppState) -> Value {
    let dict = st.dictionary.lock();
    let m: Map<String, Value> = dict.snippets.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
    Value::Object(m)
}

/// `GET /api/snippets` (the first registration: the bare map).
pub async fn get_snippets(State(st): State<Arc<AppState>>) -> Response {
    ok(snippets_json(&st))
}

/// `POST /api/snippets` (the first registration: `{trigger, expansion}`).
pub async fn add_snippet(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<SnippetRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if !st.dictionary.lock().add_snippet(&req.trigger, &req.expansion) {
        return http_error(400, "Failed to add snippet.");
    }
    ok(json!({"success": true, "trigger": req.trigger, "expansion": req.expansion}))
}

/// `DELETE /api/snippets/{trigger}` and, for values containing `/`, the
/// shadowed `DELETE /api/snippets/{cue:path}` registration.
pub async fn delete_snippet(State(st): State<Arc<AppState>>, Path(value): Path<String>) -> Response {
    if !value.contains('/') {
        if !st.dictionary.lock().remove_snippet(&value) {
            return http_error(404, format!("Snippet '{value}' not found."));
        }
        return ok(json!({"success": true, "removed": value}));
    }
    let cue = value.trim().to_string();
    let mut dict = st.dictionary.lock();
    if dict.snippets.remove(&cue).is_none() {
        return http_error(404, "Snippet cue not found");
    }
    let m: Map<String, Value> = dict.snippets.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
    let path = dict.snippets_path.clone();
    drop(dict);
    match serde_json::to_string_pretty(&Value::Object(m)).map_err(|e| e.to_string()).and_then(|t| std::fs::write(&path, t).map_err(|e| e.to_string())) {
        Ok(()) => ok(json!({"success": true, "cue": cue})),
        Err(e) => {
            tracing::error!("Delete snippet error: {e}");
            http_error(500, e)
        }
    }
}
