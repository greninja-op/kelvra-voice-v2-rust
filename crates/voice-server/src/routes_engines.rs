//! `/api/status`, local-only toggle, transcription engine routes (Groq,
//! Sarvam, Ollama) and the Talkback TTS routes.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use voice_engines::TtsError;

use crate::http::{http_error, ok, parse_model, set_header, Params, QueryMap};
use crate::models::*;
use crate::state::AppState;

/// `GET /api/health` and `GET /api/status`.
pub async fn status(State(st): State<Arc<AppState>>) -> Response {
    let info = st.transcriber.get_status();
    let (words, snippets, pending) = {
        let d = st.dictionary.lock();
        (d.words.len(), d.snippets.len(), d.get_suggestions().len())
    };
    let wake_cfg = st.wake.config();
    ok(json!({
        "status": "healthy",
        "service": "EchoScribe",
        "version": "2.1.0",
        "port": st.config.port,
        "active_engine": info["active_engine"],
        "local_only_mode": info["local_only_mode"],
        "network_egress_guarantee": info["network_egress_guarantee"],
        "dictionary_word_count": words,
        "snippets_count": snippets,
        "pending_suggestions_count": pending,
        "is_recording": st.capture.is_recording(),
        "capture_mode": st.capture.capture_mode(),
        "vad_enabled": st.capture.vad_enabled(),
        "vad_state": st.capture.vad_state(),
        "audio_input_device": st.capture.input_device_id(),
        "audio_output_device": st.capture.output_device_id(),
        "audio_input_gain": st.capture.input_gain(),
        "wake_word_enabled": st.wake.enabled(),
        "wake_word_state": st.wake.state(),
        "wake_word": wake_cfg.wake_word,
        "speaker_profiles_count": st.speakers.enrolled_count(),
        "speaker_embedder": st.speakers.embedder_name(),
        "parakeet_ready": info["parakeet_files_found"],
        "openai_configured": info["openai_api_configured"],
        "sarvam_api_configured": info.get("sarvam_api_configured").cloned().unwrap_or(json!(false)),
        "stats": st.flow.get_summary(),
        "bridge_target": st.config.cli_workflow_url,
    }))
}

/// `POST /api/config/local-only`.
pub async fn local_only(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<LocalOnlyRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    st.transcriber.set_local_only(req.enabled);
    let mut v = st.transcriber.local_only_json();
    if let Value::Object(m) = &mut v {
        m.insert("success".into(), json!(true));
    }
    ok(v)
}

/// `GET /api/transcription/engines`.
pub async fn engines(State(st): State<Arc<AppState>>) -> Response {
    ok(st.registry.engines_listing())
}

/// `POST /api/transcription/engine/select`.
pub async fn engine_select(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<EngineSelectRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    ok(st.transcriber.select_engine(&req.engine_id))
}

/// `POST /api/transcription/groq/key`.
pub async fn groq_key_save(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<KeyRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let groq = st.registry.parts.groq_whisper.clone();
    let key = req.api_key.trim().to_string();
    if key.is_empty() {
        groq.vault.delete_key("groq");
        if st.registry.active_engine_id() == "groq_whisper" {
            st.transcriber.select_engine("auto");
        }
        return ok(json!({"success": true, "masked_key": "", "message": "Groq API key removed."}));
    }
    if req.do_validate {
        let val = groq.validate_api_key(&key).await;
        if val.get("valid").and_then(Value::as_bool) != Some(true) {
            return ok(json!({
                "success": false,
                "message": val.get("message").cloned().unwrap_or(json!("Key validation failed")),
                "masked_key": groq.vault.get_masked_key("groq"),
            }));
        }
    }
    groq.vault.set_key("groq", &key);
    st.transcriber.set_local_only(false);
    st.transcriber.select_engine("groq_whisper");
    ok(json!({
        "success": true,
        "message": "Groq Cloud API key verified & activated! Ultra-fast Whisper Large v3 Turbo is now active.",
        "masked_key": groq.vault.get_masked_key("groq"),
        "active_engine": st.transcriber.active_engine_name(),
    }))
}

/// `DELETE /api/transcription/groq/key`.
pub async fn groq_key_delete(State(st): State<Arc<AppState>>) -> Response {
    st.registry.parts.groq_whisper.vault.delete_key("groq");
    if st.registry.active_engine_id() == "groq_whisper" {
        st.transcriber.select_engine("auto");
    }
    ok(json!({"success": true, "message": "Groq API key removed. Reverted to local Whisper engine."}))
}

/// `GET /api/transcription/groq/status`.
pub async fn groq_status(State(st): State<Arc<AppState>>) -> Response {
    ok(st.registry.parts.groq_whisper.groq_status(st.registry.active_engine_id()))
}

/// `GET /api/transcription/groq/usage?days=7`.
pub async fn groq_usage(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let days = p.int_or("days", 7);
    if let Err(r) = p.finish() {
        return r;
    }
    ok(st.registry.parts.groq_whisper.usage.get_summary(days))
}

/// `GET /api/transcription/ollama/status`.
pub async fn ollama_status(State(st): State<Arc<AppState>>) -> Response {
    let alive = st.registry.parts.model_api.check_ollama_alive().await;
    ok(json!({
        "ollama_alive": alive,
        "ollama_url": "http://localhost:11434",
        "notice": if alive { "Ollama ready" } else { "Ollama not detected \u{2014} install from ollama.com" },
    }))
}

/// `GET /api/transcription/sarvam/languages`.
pub async fn sarvam_languages(State(st): State<Arc<AppState>>) -> Response {
    ok(st.registry.parts.sarvam.languages_json())
}

/// server.py `_store_sarvam_key` (presence check only, no egress).
fn store_sarvam_key(st: &AppState, api_key: &str) -> Value {
    let key = api_key.trim();
    if key.is_empty() {
        st.tts.vault.delete_key("sarvam");
        return json!({"success": true, "masked_key": "", "message": "Sarvam API key removed."});
    }
    st.tts.vault.set_key("sarvam", key);
    json!({
        "success": true,
        "message": "Sarvam API key saved (presence check; live validation happens on synthesis).",
        "masked_key": st.tts.vault.get_masked_key("sarvam"),
    })
}

/// `POST /api/tts/sarvam/key` and `POST /api/transcription/sarvam/key`.
pub async fn sarvam_key_save(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<KeyRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    ok(store_sarvam_key(&st, &req.api_key))
}

/// `DELETE /api/tts/sarvam/key` and `DELETE /api/transcription/sarvam/key`.
pub async fn sarvam_key_delete(State(st): State<Arc<AppState>>) -> Response {
    st.tts.vault.delete_key("sarvam");
    st.registry.parts.sarvam.vault.delete_key("sarvam");
    ok(json!({"success": true, "message": "Sarvam API key removed."}))
}

/// `POST /api/transcription/sarvam/validate` (presence check).
pub async fn sarvam_stt_validate(State(st): State<Arc<AppState>>) -> Response {
    ok(st.registry.parts.sarvam.validate_json())
}

/// `POST /api/tts/sarvam/validate` (presence check).
pub async fn sarvam_tts_validate(State(st): State<Arc<AppState>>) -> Response {
    let (valid, message, meta) = st.tts.sarvam.validate_key(None);
    ok(json!({"valid": valid, "message": message, "meta": meta}))
}

// ---------------------------------------------------------------- TTS

fn audio_response(audio: Vec<u8>, headers: &[(&'static str, String)]) -> Response {
    let mut resp = (StatusCode::OK, [(header::CONTENT_TYPE, "audio/wav")], audio).into_response();
    for (k, v) in headers {
        set_header(&mut resp, k, v);
    }
    resp
}

fn meta_str(meta: &Value, key: &str) -> String {
    match meta.get(key) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(Value::Bool(b)) => b.to_string(),
        Some(other) => other.to_string(),
    }
}

/// `POST /api/tts/speak`.
pub async fn tts_speak(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<TtsSpeakRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if req.text.trim().is_empty() {
        return http_error(400, "Speech text cannot be empty.");
    }
    match st.tts.synthesize(&req.text, req.engine.as_deref(), req.voice_id.as_deref(), req.language.as_deref()).await {
        Ok((audio, meta)) => audio_response(
            audio,
            &[
                ("X-TTS-Engine", meta_str(&meta, "engine_used")),
                ("X-TTS-Fallback", meta_str(&meta, "fallback_triggered").to_lowercase()),
                ("X-TTS-Fallback-Reason", meta_str(&meta, "fallback_reason")),
                ("X-TTS-Latency-Ms", meta_str(&meta, "latency_ms")),
                ("X-TTS-Voice", meta_str(&meta, "voice_id")),
                (
                    "Access-Control-Expose-Headers",
                    "X-TTS-Engine, X-TTS-Fallback, X-TTS-Fallback-Reason, X-TTS-Latency-Ms, X-TTS-Voice".into(),
                ),
            ],
        ),
        Err(TtsError::Cancelled(m)) => http_error(409, format!("TTS synthesis cancelled (barge-in stop): {m}")),
        Err(e) => {
            tracing::error!("TTS synthesis endpoint error: {e}");
            http_error(500, e.to_string())
        }
    }
}

/// `POST /api/tts/preview`.
pub async fn tts_preview(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<TtsSpeakRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let text = if req.text.trim().is_empty() {
        "Hello, this is a voice preview from Kelvra Talkback.".to_string()
    } else {
        req.text.clone()
    };
    match st.tts.synthesize(&text, req.engine.as_deref(), req.voice_id.as_deref(), req.language.as_deref()).await {
        Ok((audio, meta)) => audio_response(
            audio,
            &[
                ("X-TTS-Engine", meta_str(&meta, "engine_used")),
                ("X-TTS-Voice", meta_str(&meta, "voice_id")),
                ("Access-Control-Expose-Headers", "X-TTS-Engine, X-TTS-Voice".into()),
            ],
        ),
        Err(TtsError::Cancelled(m)) => http_error(409, format!("TTS preview cancelled (barge-in stop): {m}")),
        Err(e) => {
            tracing::error!("TTS preview endpoint error: {e}");
            http_error(500, e.to_string())
        }
    }
}

/// `POST /api/tts/stop`.
pub async fn tts_stop(State(st): State<Arc<AppState>>) -> Response {
    let mut v = st.tts.request_stop();
    if let Value::Object(m) = &mut v {
        m.insert("success".into(), json!(true));
        m.insert("note".into(), json!("Server-side synthesis stop only; HUD must also stop <audio> playback."));
    }
    ok(v)
}

/// `GET /api/tts/status`.
pub async fn tts_status(State(st): State<Arc<AppState>>) -> Response {
    ok(st.tts.get_status())
}

/// `POST /api/tts/engine/select`.
pub async fn tts_engine_select(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<TtsEngineSelectRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match st.tts.select_engine(&req.engine) {
        Ok(v) => ok(v),
        Err(e) => http_error(400, e.to_string()),
    }
}

/// `POST /api/tts/voice/select`.
pub async fn tts_voice_select(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<TtsVoiceSelectRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match st.tts.select_voice(&req.engine, &req.voice_id) {
        Ok(v) => ok(v),
        Err(e) => http_error(400, e.to_string()),
    }
}

/// `GET /api/tts/voices`.
pub async fn tts_voices(State(st): State<Arc<AppState>>) -> Response {
    ok(st.tts.voices_json())
}

/// `POST /api/tts/piper/download` (background download).
pub async fn piper_download(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<TtsPiperDownloadRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let piper = st.tts.piper.clone();
    let voice = req.voice_id.clone();
    tokio::spawn(async move {
        if let Err(e) = piper.download_voice(&voice).await {
            tracing::warn!("Piper voice download failed for {voice}: {e}");
        }
    });
    ok(json!({"success": true, "voice_id": req.voice_id, "status": "downloading"}))
}

/// `GET /api/tts/piper/download/status?voice_id=`.
pub async fn piper_download_status(State(st): State<Arc<AppState>>, Query(q): Query<QueryMap>) -> Response {
    let mut p = Params::query(&q);
    let voice_id = p.required_str("voice_id");
    if let Err(r) = p.finish() {
        return r;
    }
    ok(st.tts.piper.get_download_status(&voice_id))
}

/// `POST /api/tts/deepgram/key`.
pub async fn deepgram_key_save(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<KeyRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let key = req.api_key.trim().to_string();
    if key.is_empty() {
        st.tts.vault.delete_key("deepgram");
        return ok(json!({"success": true, "masked_key": "", "message": "Deepgram API key removed."}));
    }
    let mut message = "Key saved successfully.".to_string();
    let mut meta: Option<Value> = None;
    if req.do_validate {
        let (valid, msg, m) = st.tts.deepgram.validate_key(Some(&key)).await;
        if !valid {
            return ok(json!({
                "success": false,
                "message": msg,
                "masked_key": st.tts.vault.get_masked_key("deepgram"),
            }));
        }
        message = msg;
        meta = m;
    }
    st.tts.vault.set_key("deepgram", &key);
    ok(json!({
        "success": true,
        "message": message,
        "masked_key": st.tts.vault.get_masked_key("deepgram"),
        "meta": meta,
    }))
}

/// `DELETE /api/tts/deepgram/key`.
pub async fn deepgram_key_delete(State(st): State<Arc<AppState>>) -> Response {
    st.tts.vault.delete_key("deepgram");
    ok(json!({"success": true, "message": "Deepgram API key removed."}))
}

/// `POST /api/tts/deepgram/validate`.
pub async fn deepgram_validate(State(st): State<Arc<AppState>>) -> Response {
    let (valid, message, meta) = st.tts.deepgram.validate_key(None).await;
    ok(json!({"valid": valid, "message": message, "meta": meta}))
}
