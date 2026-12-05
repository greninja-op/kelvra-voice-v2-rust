//! `/api/transcribe` (with the Phase 11 idempotency protocol) and
//! `/api/dictate/start|stop`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::{Query, Request, State};
use axum::http::HeaderMap;
use axum::response::Response;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use tokio::sync::watch;
use voice_audio::{resolve_speaker, UNIDENTIFIED};
use voice_config::latency::ms_since;
use voice_store::now_epoch;

use crate::http::{header_str, http_error, json_status, ok, read_form, set_header, validation_error, missing, Params, QueryMap};
use crate::state::AppState;

static IDEM_KEY_RX: Lazy<Regex> = Lazy::new(|| Regex::new(r"^[a-zA-Z0-9_\-\.:]+$").unwrap());

/// Python `str(bool)`.
fn py_bool(b: bool) -> &'static str {
    if b {
        "True"
    } else {
        "False"
    }
}

/// Python `str(Optional[str])`.
fn py_opt(s: &Option<String>) -> String {
    s.clone().unwrap_or_else(|| "None".to_string())
}

/// Python `x or y` for an optional JSON string.
fn str_or(v: Option<&Value>, fallback: &Option<String>) -> Value {
    match v.and_then(Value::as_str) {
        Some(s) if !s.is_empty() => json!(s),
        _ => match fallback {
            Some(f) if !f.is_empty() => json!(f),
            Some(f) => json!(f),
            None => Value::Null,
        },
    }
}

/// `_normalize_transcription_audio`: WAV passes through; FLAC/Ogg/other
/// containers are decoded to 16 kHz mono PCM16 WAV. Undecodable input passes
/// through unchanged (Python logs a note and keeps the bytes).
pub fn normalize_transcription_audio(content: &[u8], filename: &str) -> (Vec<u8>, String) {
    let name = if filename.is_empty() { "audio.wav".to_string() } else { filename.to_string() };
    if content.starts_with(b"RIFF") {
        return (content.to_vec(), name);
    }
    match voice_engines::decode_to_pcm16k_mono(content, None) {
        Ok(samples) => {
            let mut pcm = Vec::with_capacity(samples.len() * 2);
            for s in samples {
                let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                pcm.extend_from_slice(&v.to_le_bytes());
            }
            (voice_engines::wav_from_pcm16(&pcm, 16000, 1), "audio.wav".to_string())
        }
        Err(e) => {
            tracing::warn!("Audio format conversion note: {e}");
            (content.to_vec(), name)
        }
    }
}

/// Result of the correction stage shared by the transcribe and dictate paths.
pub struct Corrected {
    pub final_text: String,
    pub replacements: Value,
    pub tone: String,
    pub in_place: bool,
}

/// In-place edit check, else flow intelligence + dictionary.
pub fn correct_stage(
    st: &AppState,
    raw: &str,
    tone: &str,
    structure_tone: &str,
    apply_dictionary: bool,
    apply_snippets: bool,
    language: Option<&str>,
    scope_speaker: Option<&str>,
) -> Corrected {
    let last = st.last_finalized();
    let mut dict = st.dictionary.lock();
    if let Some(edit) = dict.detect_and_apply_in_place_edit(raw, &last) {
        return Corrected {
            final_text: edit.get("corrected").and_then(Value::as_str).unwrap_or("").to_string(),
            replacements: edit.get("replacements").cloned().unwrap_or_else(|| json!([])),
            tone: edit.get("tone").and_then(Value::as_str).unwrap_or(tone).to_string(),
            in_place: true,
        };
    }
    let cleaned = voice_text::FlowIntelligence::correct_transcript(raw, "", None, "full");
    let cleaned = voice_text::FlowIntelligence::detect_structure(&cleaned, structure_tone);
    if apply_dictionary {
        let res = dict.apply(&cleaned, tone, apply_snippets, language, scope_speaker);
        Corrected {
            final_text: res.get("corrected").and_then(Value::as_str).unwrap_or("").to_string(),
            replacements: res.get("replacements").cloned().unwrap_or_else(|| json!([])),
            tone: tone.to_string(),
            in_place: false,
        }
    } else {
        Corrected { final_text: cleaned, replacements: json!([]), tone: tone.to_string(), in_place: false }
    }
}

fn timings(transcribe_ms: f64, correct_ms: f64, t_total: Instant) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("transcribe_ms".into(), json!(transcribe_ms));
    m.insert("correct_ms".into(), json!(correct_ms));
    m.insert("total_ms".into(), json!(ms_since(t_total)));
    m
}

fn latency_of(stt: &Value) -> Value {
    stt.get("latency_ms").cloned().unwrap_or(json!(0))
}

/// Drops the in-flight marker and wakes waiters even on early return.
struct IdemGuard {
    st: Arc<AppState>,
    key: String,
    tx: watch::Sender<bool>,
}

impl Drop for IdemGuard {
    fn drop(&mut self) {
        self.st.idem_locks.lock().remove(&self.key);
        let _ = self.tx.send(true);
    }
}

fn cache_hit(response_json: &str) -> Response {
    let data: Value = serde_json::from_str(response_json).unwrap_or(Value::Null);
    let mut resp = ok(data);
    set_header(&mut resp, "X-Cache-Lookup", "HIT");
    set_header(&mut resp, "X-Idempotency-Status", "COMPLETED");
    resp
}

fn completed_json(rec: &Value) -> Option<String> {
    if rec.get("status").and_then(Value::as_str) == Some("COMPLETED") {
        rec.get("response_json").and_then(Value::as_str).map(str::to_string)
    } else {
        None
    }
}

const CONCURRENT: &str = "Concurrent request in progress for this idempotency key";

/// `POST /api/transcribe` (multipart).
pub async fn transcribe(State(st): State<Arc<AppState>>, headers: HeaderMap, req: Request) -> Response {
    let form = match read_form(req).await {
        Ok(f) => f,
        Err(r) => return r,
    };
    let mut p = Params::form(&form.fields);
    let apply_dictionary = p.bool_or("apply_dictionary", true);
    let mut tone = p.str_or("tone", "clean");
    let apply_snippets = p.bool_or("apply_snippets", true);
    let language = p.opt_str("language");
    let speaker_id = p.opt_str("speaker_id");
    let identify_speaker = p.bool_or("identify_speaker", true);
    if let Err(r) = p.finish() {
        return r;
    }
    let Some(file) = form.files.get("file") else {
        return http_error(400, "No audio file uploaded.");
    };
    let content = file.data.to_vec();
    if content.is_empty() {
        return http_error(400, "Uploaded file is empty.");
    }

    // Phase 11 idempotency.
    let idem_key = header_str(&headers, "x-idempotency-key").map(|k| k.trim().to_string()).filter(|k| !k.is_empty());
    let mut guard: Option<IdemGuard> = None;
    if let Some(key) = &idem_key {
        if !(key.chars().count() <= 128 && IDEM_KEY_RX.is_match(key)) {
            return http_error(400, "Invalid X-Idempotency-Key format");
        }
        let scope_key = speaker_id.clone().filter(|s| !s.is_empty()).unwrap_or_else(|| "default".to_string());
        let mut hasher = Sha256::new();
        hasher.update(&content);
        hasher.update(py_bool(apply_dictionary).as_bytes());
        hasher.update(tone.as_bytes());
        hasher.update(py_bool(apply_snippets).as_bytes());
        hasher.update(py_opt(&language).as_bytes());
        hasher.update(py_opt(&speaker_id).as_bytes());
        hasher.update(py_bool(identify_speaker).as_bytes());
        let payload_hash = hex::encode(hasher.finalize());

        let mut resumed = false;
        if let Some(existing) = st.db.get_idempotency_record(key) {
            if existing.get("scope").and_then(Value::as_str) != Some(scope_key.as_str()) {
                return http_error(403, "Idempotency key scope mismatch");
            }
            if existing.get("payload_hash").and_then(Value::as_str) != Some(payload_hash.as_str()) {
                return http_error(409, "Idempotency key reused with different request payload");
            }
            let status = existing.get("status").and_then(Value::as_str).unwrap_or("");
            if let Some(cached) = completed_json(&existing) {
                return cache_hit(&cached);
            } else if status == "IN_PROGRESS" {
                let now = now_epoch();
                let updated = existing.get("updated_at").and_then(Value::as_f64).unwrap_or(now);
                if now - updated > 60.0 {
                    tracing::warn!("Resuming abandoned/interrupted idempotency key: {key}");
                    st.db.touch_idempotency_record(key);
                    resumed = true;
                } else {
                    let waiter = st.idem_locks.lock().get(key).cloned();
                    match waiter {
                        Some(mut rx) => {
                            let waited = tokio::time::timeout(Duration::from_secs(15), rx.wait_for(|done| *done)).await;
                            if waited.is_err() {
                                return http_error(409, CONCURRENT);
                            }
                            if let Some(refreshed) = st.db.get_idempotency_record(key) {
                                if let Some(cached) = completed_json(&refreshed) {
                                    return cache_hit(&cached);
                                }
                            }
                        }
                        None => return http_error(409, CONCURRENT),
                    }
                }
            }
        }
        if !resumed && !st.db.create_idempotency_record(key, &scope_key, &payload_hash, 604800.0) {
            if let Some(existing) = st.db.get_idempotency_record(key) {
                if let Some(cached) = completed_json(&existing) {
                    return cache_hit(&cached);
                }
            }
            return http_error(409, CONCURRENT);
        }
        let (tx, rx) = watch::channel(false);
        st.idem_locks.lock().insert(key.clone(), rx);
        guard = Some(IdemGuard { st: st.clone(), key: key.clone(), tx });
    }

    let t_total = Instant::now();
    let (normalized, norm_name) = normalize_transcription_audio(&content, file.filename.as_deref().unwrap_or("audio.wav"));

    let t0 = Instant::now();
    let stt = st.transcriber.transcribe_audio_bytes(&normalized, &norm_name, language.as_deref()).await;
    let transcribe_ms = ms_since(t0);
    if stt.get("success").and_then(Value::as_bool) != Some(true) {
        if let Some(key) = &idem_key {
            let err = stt.get("error").and_then(Value::as_str).unwrap_or("Transcription failed");
            st.db.update_idempotency_failed(key, err);
        }
        drop(guard);
        return json_status(500, stt);
    }

    let raw = stt.get("transcript").and_then(Value::as_str).unwrap_or("").to_string();
    let lang_for_dict = match stt.get("language_code").and_then(Value::as_str) {
        Some(l) if !l.is_empty() => Some(l.to_string()),
        _ => language.clone(),
    };
    let speaker = resolve_speaker(&st.speakers, &normalized, speaker_id.as_deref(), identify_speaker);
    let scope_speaker = speaker.get("scope_speaker").and_then(Value::as_str).map(str::to_string);

    let t1 = Instant::now();
    let corrected = correct_stage(
        &st,
        &raw,
        &tone,
        &tone,
        apply_dictionary,
        apply_snippets,
        lang_for_dict.as_deref(),
        scope_speaker.as_deref(),
    );
    tone = corrected.tone.clone();
    let correct_ms = ms_since(t1);

    let intent = st.flow.predict_and_adapt_intent(&corrected.final_text);
    st.flow.add_transcription(&corrected.final_text, latency_of(&stt).as_f64().unwrap_or(0.0));
    let timings = timings(transcribe_ms, correct_ms, t_total);
    st.latency.record(&timings);

    let payload = json!({
        "success": true,
        "transcript": corrected.final_text,
        "raw_transcript": raw,
        "replacements": corrected.replacements,
        "tone": tone,
        "engine": stt.get("engine").cloned().unwrap_or(json!("unknown")),
        "language_code": str_or(stt.get("language_code"), &language),
        "speaker_id": speaker.get("speaker_id").cloned().unwrap_or(json!(UNIDENTIFIED)),
        "speaker_confidence": speaker.get("speaker_confidence").cloned().unwrap_or(json!(0.0)),
        "speaker_source": speaker.get("speaker_source").cloned().unwrap_or(json!("unidentified")),
        "latency_ms": latency_of(&stt),
        "timings": timings,
        "in_place_edit_applied": corrected.in_place,
        "intent_prediction": intent,
        "timestamp": now_epoch(),
    });
    st.log_history(payload.clone());
    if let Some(key) = &idem_key {
        st.db.update_idempotency_completed(key, &payload);
    }
    drop(guard);
    let mut resp = ok(payload);
    if idem_key.is_some() {
        set_header(&mut resp, "X-Idempotency-Status", "COMMITTED");
    }
    resp
}

/// `POST /api/dictate/start?mode=`.
pub async fn dictate_start(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let mode = p.opt_str("mode");
    if let Err(r) = p.finish() {
        return r;
    }
    let tts_stop = st.tts.request_stop();
    let started = match st.capture.start_recording(mode.as_deref()) {
        Ok(b) => b,
        Err(e) if e.is_invalid() => return http_error(400, e.to_string()),
        Err(e) => return http_error(503, e.to_string()),
    };
    if st.native_microphone {
        if let Err(e) = st.capture.start_microphone() {
            tracing::warn!("Native microphone unavailable, capture stays buffer-only: {e}");
        }
    }
    ok(json!({
        "success": started,
        "status": "recording",
        "capture_mode": st.capture.capture_mode(),
        "vad_state": st.capture.vad_state(),
        "tts_stop": tts_stop,
    }))
}

/// `POST /api/dictate/stop` (query params, like the Python signature).
pub async fn dictate_stop(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let apply_dictionary = p.bool_or("apply_dictionary", true);
    let tone = p.str_or("tone", "clean");
    let apply_snippets = p.bool_or("apply_snippets", true);
    let language = p.opt_str("language");
    let speaker_id = p.opt_str("speaker_id");
    let identify_speaker = p.bool_or("identify_speaker", true);
    if let Err(r) = p.finish() {
        return r;
    }
    let t_total = Instant::now();
    let audio = st.capture.stop_recording();
    if audio.is_empty() {
        return ok(json!({"success": false, "error": "No audio buffer captured", "transcript": ""}));
    }
    let speaker = resolve_speaker(&st.speakers, &audio, speaker_id.as_deref(), identify_speaker);
    let scope_speaker = speaker.get("scope_speaker").and_then(Value::as_str).map(str::to_string);

    let t0 = Instant::now();
    let stt = st.transcriber.transcribe_audio_bytes(&audio, "dictation.wav", language.as_deref()).await;
    let transcribe_ms = ms_since(t0);
    let raw = stt.get("transcript").and_then(Value::as_str).unwrap_or("").to_string();
    let lang_for_dict = match stt.get("language_code").and_then(Value::as_str) {
        Some(l) if !l.is_empty() => Some(l.to_string()),
        _ => language.clone(),
    };

    let t1 = Instant::now();
    let corrected = correct_stage(
        &st,
        &raw,
        &tone,
        "clean",
        apply_dictionary,
        apply_snippets,
        lang_for_dict.as_deref(),
        scope_speaker.as_deref(),
    );
    let correct_ms = ms_since(t1);
    let intent = st.flow.predict_and_adapt_intent(&corrected.final_text);
    st.flow.add_transcription(&corrected.final_text, latency_of(&stt).as_f64().unwrap_or(0.0));
    let timings = timings(transcribe_ms, correct_ms, t_total);
    st.latency.record(&timings);

    let payload = json!({
        "success": true,
        "transcript": corrected.final_text,
        "raw_transcript": raw,
        "replacements": corrected.replacements,
        "tone": corrected.tone,
        "engine": stt.get("engine").cloned().unwrap_or(json!("unknown")),
        "language_code": str_or(stt.get("language_code"), &language),
        "speaker_id": speaker.get("speaker_id").cloned().unwrap_or(json!(UNIDENTIFIED)),
        "speaker_confidence": speaker.get("speaker_confidence").cloned().unwrap_or(json!(0.0)),
        "speaker_source": speaker.get("speaker_source").cloned().unwrap_or(json!("unidentified")),
        "latency_ms": latency_of(&stt),
        "timings": timings,
        "in_place_edit_applied": corrected.in_place,
        "intent_prediction": intent,
        "timestamp": now_epoch(),
        "capture_mode": st.capture.capture_mode(),
        "vad_state": st.capture.vad_state(),
    });
    st.log_history(payload.clone());
    ok(payload)
}

/// Required multipart file, else the FastAPI 422.
pub fn require_file<'a>(form: &'a crate::http::FormData, name: &str) -> Result<&'a crate::http::UploadedFile, Response> {
    form.files.get(name).ok_or_else(|| validation_error(vec![missing("body", name, Value::Null)]))
}
