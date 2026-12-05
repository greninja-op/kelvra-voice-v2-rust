//! Speakers (P2-10), wake word (P1-4), VAD (P1-6) and audio devices (P2-11).

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use serde_json::{json, Map, Value};
use voice_audio::{enumerate_devices, measure_noise_floor, new_profile_id, AudioError};

use crate::http::{http_error, internal_error, ok, parse_model, read_form, Params};
use crate::models::*;
use crate::routes_stream::MAX_CHUNK_BYTES;
use crate::routes_transcribe::require_file;
use crate::state::AppState;

fn merge(base: Value, extra: Value) -> Value {
    let mut m: Map<String, Value> = match base {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    if let Value::Object(e) = extra {
        for (k, v) in e {
            m.insert(k, v);
        }
    }
    Value::Object(m)
}

fn audio_error(e: AudioError) -> Response {
    match e {
        AudioError::Invalid(m) => http_error(400, m),
        AudioError::Device(m) => http_error(503, m),
        AudioError::Other(_) => internal_error(),
    }
}

// ---------------------------------------------------------------- speakers

/// `GET /api/speakers`.
pub async fn list_speakers(State(st): State<Arc<AppState>>) -> Response {
    ok(st.speakers.get_status())
}

/// `POST /api/speakers/enroll` (multipart: file, profile_id?, display_name?).
pub async fn enroll(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let form = match read_form(req).await {
        Ok(f) => f,
        Err(r) => return r,
    };
    let file = match require_file(&form, "file") {
        Ok(f) => f,
        Err(r) => return r,
    };
    let mut p = Params::form(&form.fields);
    let profile_id = p.opt_str("profile_id");
    let display_name = p.opt_str("display_name");
    if let Err(r) = p.finish() {
        return r;
    }
    if file.data.is_empty() {
        return http_error(400, "Enrollment audio is empty.");
    }
    let pid = profile_id.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).unwrap_or_else(new_profile_id);
    match st.speakers.enroll(&pid, &file.data, display_name.as_deref().unwrap_or("")) {
        Ok(res) => ok(merge(
            res,
            json!({"local_only": true, "network_egress": "0 bytes outbound (speaker path is on-device)"}),
        )),
        Err(AudioError::Invalid(m)) => http_error(400, m),
        Err(_) => internal_error(),
    }
}

/// `POST /api/speakers/identify` (multipart: file).
pub async fn identify(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let form = match read_form(req).await {
        Ok(f) => f,
        Err(r) => return r,
    };
    let file = match require_file(&form, "file") {
        Ok(f) => f,
        Err(r) => return r,
    };
    if file.data.is_empty() {
        return http_error(400, "Audio is empty.");
    }
    let res = st.speakers.identify(&file.data);
    ok(merge(res, json!({"embedder": st.speakers.embedder_name()})))
}

/// `DELETE /api/speakers/{profile_id}`.
pub async fn remove_speaker(State(st): State<Arc<AppState>>, Path(pid): Path<String>) -> Response {
    if !st.speakers.remove(&pid) {
        return http_error(404, format!("Speaker '{pid}' not found."));
    }
    ok(json!({"success": true, "removed": pid}))
}

/// `POST /api/speakers/purge`.
pub async fn purge_speakers(State(st): State<Arc<AppState>>) -> Response {
    ok(st.speakers.purge())
}

// ---------------------------------------------------------------- wake word

/// `GET /api/wake-word/status`.
pub async fn wake_status(State(st): State<Arc<AppState>>) -> Response {
    ok(st.wake.get_status())
}

/// `POST /api/wake-word/enable`.
pub async fn wake_enable(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<WakeWordToggleRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if req.wake_word.is_some() || req.threshold.is_some() {
        st.wake.configure(req.wake_word.as_deref(), req.threshold);
    }
    ok(st.wake.set_enabled(req.enabled))
}

/// `POST /api/wake-word/acknowledge`.
pub async fn wake_ack(State(st): State<Arc<AppState>>) -> Response {
    ok(st.wake.acknowledge_wake())
}

// ---------------------------------------------------------------- VAD

/// `GET /api/vad/status`.
pub async fn vad_status(State(st): State<Arc<AppState>>) -> Response {
    ok(st.capture.vad().get_status())
}

/// `POST /api/vad/enable`.
pub async fn vad_enable(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<VadToggleRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if req.threshold.is_some() || req.silence_ms_to_end.is_some() || req.min_utterance_ms.is_some() || req.pre_roll_ms.is_some()
    {
        st.capture.vad().configure(req.threshold, req.silence_ms_to_end, req.min_utterance_ms, req.pre_roll_ms);
    }
    ok(st.capture.set_vad_enabled(req.enabled))
}

/// `POST /api/vad/acknowledge`.
pub async fn vad_ack(State(st): State<Arc<AppState>>) -> Response {
    ok(st.capture.acknowledge_endpoint())
}

// ---------------------------------------------------------------- devices

/// `GET /api/audio/devices`.
pub async fn devices(State(st): State<Arc<AppState>>) -> Response {
    let en = tokio::task::spawn_blocking(enumerate_devices).await.unwrap_or_else(|_| json!({}));
    let status = st.devices.get_status();
    ok(json!({
        "inputs": en.get("inputs").cloned().unwrap_or_else(|| json!([])),
        "outputs": en.get("outputs").cloned().unwrap_or_else(|| json!([])),
        "selected": status["selected"],
        "gains": status["gains"],
        "gain_range": status["gain_range"],
        "source": en.get("source").cloned().unwrap_or_else(|| json!("none")),
        "note": en.get("note").cloned().unwrap_or_else(|| json!("")),
        "echo_cancellation": status["echo_cancellation"],
        "noise_suppression": status["noise_suppression"],
        "local_only": true,
        "browser_api_used": false,
    }))
}

/// `POST /api/audio/device/select`.
pub async fn device_select(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<AudioDeviceSelectRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let res = match st.devices.select(&req.kind, &req.device_id) {
        Ok(v) => v,
        Err(e) => return audio_error(e),
    };
    st.capture.sync_from_device_manager(&st.devices);
    let status = st.devices.get_status();
    ok(merge(res, json!({"input_gain": status["input_gain"], "capture": st.capture.get_capture_status()})))
}

/// `POST /api/audio/device/gain`.
pub async fn device_gain(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let (req, _) = match parse_model::<AudioGainRequest>(&body, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let res = match st.devices.set_gain(req.gain, req.device_id.as_deref()) {
        Ok(v) => v,
        Err(e) => return audio_error(e),
    };
    st.capture.sync_from_device_manager(&st.devices);
    ok(merge(
        res,
        json!({
            "gain_range": {"min": 0.0, "max": 4.0, "default": 1.0},
            "capture": st.capture.get_capture_status(),
        }),
    ))
}

/// `GET /api/audio/status`.
pub async fn audio_status(State(st): State<Arc<AppState>>) -> Response {
    let status = st.devices.get_status();
    let source = tokio::task::spawn_blocking(enumerate_devices)
        .await
        .ok()
        .and_then(|v| v.get("source").cloned())
        .unwrap_or_else(|| json!("none"));
    ok(merge(
        status,
        json!({
            "vad_threshold": st.capture.vad().config().threshold,
            "capture": st.capture.get_capture_status(),
            "devices_source": source,
        }),
    ))
}

/// `POST /api/audio/noise-floor` (raw PCM or WAV body).
pub async fn noise_floor(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    if body.is_empty() {
        return http_error(400, "Empty calibration clip.");
    }
    if body.len() > MAX_CHUNK_BYTES {
        return http_error(413, "Calibration clip too large.");
    }
    let current = st.capture.vad().config().threshold;
    let mut res = measure_noise_floor(&body, 16000, Some(current));
    if let Value::Object(m) = &mut res {
        m.insert("selected_input".into(), json!(st.devices.selected_input()));
    }
    ok(merge(json!({"success": true}), res))
}
