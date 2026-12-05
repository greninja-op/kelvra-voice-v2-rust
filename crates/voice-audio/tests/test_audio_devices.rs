//! Port of `tests/test_audio_devices.py` (P2-11 devices, gain, noise floor).
//! HTTP cases (`TestAudioEndpoints`) belong to the server crate; the
//! manager/capture halves of those assertions are mirrored here.

#[allow(dead_code)]
mod common;

use common::*;
use serde_json::{json, Value};
use voice_audio::audio_capture::AudioCapture;
use voice_audio::audio_devices::{
    apply_input_gain, enumerate_devices, measure_noise_floor, normalize_device_id_value, validate_gain,
    validate_gain_value, AudioDeviceManager,
};

fn manager(dir: &std::path::Path) -> AudioDeviceManager {
    AudioDeviceManager::new(dir.join("audio_devices.json"), 1.0)
}

// -- TestEnumerationShape -------------------------------------------------

#[test]
fn shape_and_honest_empty() {
    let en = enumerate_devices();
    for key in ["inputs", "outputs", "source", "note"] {
        assert!(en.get(key).is_some(), "missing {key}");
    }
    assert!(en["inputs"].is_array());
    assert!(en["outputs"].is_array());
    let source = en["source"].as_str().unwrap();
    assert!(source == "cpal" || source == "none", "source {source}");
    assert!(!en["note"].as_str().unwrap().is_empty());
    if source == "none" {
        assert_eq!(en["inputs"], json!([]));
        assert_eq!(en["outputs"], json!([]));
    }
    let all: Vec<&Value> =
        en["inputs"].as_array().unwrap().iter().chain(en["outputs"].as_array().unwrap().iter()).collect();
    for dev in all {
        for key in ["device_id", "label", "kind", "source"] {
            assert!(dev.get(key).is_some(), "device missing {key}");
        }
    }
}

#[test]
fn module_has_no_network_imports() {
    assert_no_network("audio_devices.rs", include_str!("../src/audio_devices.rs"));
    assert_no_network("audio_capture.rs", include_str!("../src/audio_capture.rs"));
}

#[test]
fn enumeration_never_panics_twice_in_a_row() {
    // Python ran this with sockets blocked; here the point is that repeated
    // backend probing is safe and keeps the shape.
    assert!(enumerate_devices().get("inputs").is_some());
    assert!(enumerate_devices().get("inputs").is_some());
}

// -- TestSelectionPersistence ---------------------------------------------

#[test]
fn defaults_are_default_route_unity() {
    let tmp = tempfile::tempdir().unwrap();
    let mgr = manager(tmp.path());
    assert_eq!(mgr.selected_input(), "default");
    assert_eq!(mgr.selected_output(), "default");
    assert_eq!(mgr.get_gain("default").unwrap(), 1.0);
    // Missing file is created with the defaults (Python _load behavior).
    let raw: Value = serde_json::from_str(&std::fs::read_to_string(mgr.json_path()).unwrap()).unwrap();
    assert_eq!(raw, json!({"version": 1, "selected": {"input": "default", "output": "default"}, "gains": {"default": 1.0}}));
}

#[test]
fn select_persists_to_disk() {
    let tmp = tempfile::tempdir().unwrap();
    let mgr = manager(tmp.path());
    mgr.select("input", "headset-mic-123").unwrap();
    mgr.select("output", "headset-speakers-456").unwrap();
    assert_eq!(mgr.selected_input(), "headset-mic-123");
    assert_eq!(mgr.selected_output(), "headset-speakers-456");
    let mgr2 = manager(tmp.path());
    assert_eq!(mgr2.selected_input(), "headset-mic-123");
    assert_eq!(mgr2.selected_output(), "headset-speakers-456");
}

#[test]
fn kind_aliases_normalize() {
    let tmp = tempfile::tempdir().unwrap();
    let mgr = manager(tmp.path());
    mgr.select("audioinput", "mic-a").unwrap();
    assert_eq!(mgr.selected_input(), "mic-a");
    mgr.select("audiooutput", "spk-a").unwrap();
    assert_eq!(mgr.selected_output(), "spk-a");
    mgr.select("Microphone", "mic-b").unwrap();
    assert_eq!(mgr.selected_input(), "mic-b");
    mgr.select("speaker", "spk-b").unwrap();
    assert_eq!(mgr.selected_output(), "spk-b");
}

#[test]
fn invalid_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    let mgr = manager(tmp.path());
    assert!(mgr.select("microphone_array_xyz", "mic-a").unwrap_err().is_invalid());
    assert!(mgr.select("input", "").unwrap_err().is_invalid());
    assert!(mgr.select("input", "   ").unwrap_err().is_invalid());
    // Non-string id (Python `select("output", None)`): rejected at the JSON layer.
    assert!(normalize_device_id_value(&Value::Null).unwrap_err().is_invalid());
    assert!(normalize_device_id_value(&json!(5)).unwrap_err().is_invalid());
    assert!(mgr.select("input", &"x".repeat(513)).unwrap_err().is_invalid());
    assert_eq!(mgr.selected_input(), "default");
}

#[test]
fn gain_persists_per_device() {
    let tmp = tempfile::tempdir().unwrap();
    let mgr = manager(tmp.path());
    mgr.select("input", "laptop-mic").unwrap();
    mgr.set_gain(0.5, Some("laptop-mic")).unwrap();
    mgr.select("input", "headset-mic").unwrap();
    mgr.set_gain(2.0, Some("headset-mic")).unwrap();
    assert!((mgr.get_gain("laptop-mic").unwrap() - 0.5).abs() < 1e-9);
    assert!((mgr.get_gain("headset-mic").unwrap() - 2.0).abs() < 1e-9);
    let mgr2 = manager(tmp.path());
    assert!((mgr2.get_gain("laptop-mic").unwrap() - 0.5).abs() < 1e-9);
    assert!((mgr2.get_gain("headset-mic").unwrap() - 2.0).abs() < 1e-9);
    // device_id omitted targets the current input device.
    let r = mgr2.set_gain(3.0, None).unwrap();
    assert_eq!(r["device_id"], "headset-mic");
    assert_eq!(mgr2.get_status()["input_gain"], 3.0);
}

#[test]
fn gain_range_enforced() {
    let tmp = tempfile::tempdir().unwrap();
    let mgr = manager(tmp.path());
    for bad in [-0.1, -1.0, 4.1, 99.0, f64::NAN] {
        assert!(mgr.set_gain(bad, Some("mic-a")).unwrap_err().is_invalid(), "gain {bad} must fail");
    }
    for bad in [json!("loud"), Value::Null, json!({}), json!([1.0])] {
        assert!(validate_gain_value(&bad).unwrap_err().is_invalid(), "gain {bad} must fail");
    }
    assert_eq!(validate_gain_value(&json!("2.5")).unwrap(), 2.5);
    for good in [0.0, 1.0, 2.5, 4.0] {
        mgr.set_gain(good, Some("mic-a")).unwrap();
        assert!((mgr.get_gain("mic-a").unwrap() - good).abs() < 1e-9);
    }
}

#[test]
fn bad_entries_in_file_are_dropped_and_unknown_keys_kept() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("audio_devices.json");
    std::fs::write(
        &path,
        r#"{"version": 1, "selected": {"input": "", "output": 7}, "gains": {"ok": 2.0, "bad": 9.0, "  ": 1.0}, "custom": "kept"}"#,
    )
    .unwrap();
    let mgr = AudioDeviceManager::new(&path, 1.0);
    assert_eq!(mgr.selected_input(), "default");
    assert_eq!(mgr.selected_output(), "default");
    let st = mgr.get_status();
    assert_eq!(st["gains"], json!({"ok": 2.0, "default": 1.0}));
    mgr.select("input", "ok").unwrap();
    let raw: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(raw["custom"], "kept");
    assert_eq!(raw["selected"]["input"], "ok");
}

#[test]
fn corrupt_file_falls_back_to_defaults_without_panic() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("audio_devices.json");
    std::fs::write(&path, "{not json").unwrap();
    let mgr = AudioDeviceManager::new(&path, 1.0);
    assert_eq!(mgr.selected_input(), "default");
    assert_eq!(mgr.get_gain("default").unwrap(), 1.0);
}

// -- TestGainMath ---------------------------------------------------------

#[test]
fn unity_default_bit_identical() {
    let p = pcm(&sine(0.1, 440.0, 0.5));
    assert_eq!(apply_input_gain(&p, 1.0).unwrap(), p);
    assert_eq!(validate_gain(1.0).unwrap(), 1.0);
}

#[test]
fn zero_mutes() {
    let p = pcm(&sine(0.1, 440.0, 0.5));
    let muted = apply_input_gain(&p, 0.0).unwrap();
    assert_eq!(muted.len(), p.len());
    assert!(to_floats(&muted).iter().all(|v| *v == 0.0));
}

#[test]
fn gain_doubles_quiet_signal() {
    let p = pcm(&sine(0.1, 440.0, 0.2));
    let boosted = apply_input_gain(&p, 2.0).unwrap();
    let before = max_abs(&to_floats(&p));
    let after = max_abs(&to_floats(&boosted));
    assert!((after - before * 2.0).abs() <= 0.002, "{after} vs {}", before * 2.0);
}

#[test]
fn clipping_guard_no_wrap() {
    let mut s = vec![0.9; 160];
    s.extend(vec![-0.9; 160]);
    let out = apply_input_gain(&pcm(&s), 4.0).unwrap();
    let f = to_floats(&out);
    let mx = f.iter().cloned().fold(f64::MIN, f64::max);
    let mn = f.iter().cloned().fold(f64::MAX, f64::min);
    assert!(mx <= 1.0);
    assert!(mn >= -1.0);
    assert!((mx - 32767.0 / 32768.0).abs() <= 0.002);
    assert!((mn - -1.0).abs() <= 0.002);
}

#[test]
fn empty_passthrough() {
    assert!(apply_input_gain(b"", 2.0).unwrap().is_empty());
    assert!(apply_input_gain(&[1u8], 2.0).unwrap().is_empty());
    assert!(apply_input_gain(b"\x01\x00", 9.0).unwrap_err().is_invalid());
}

#[test]
fn capture_path_applies_gain() {
    let cap = AudioCapture::default();
    assert_eq!(cap.input_gain(), 1.0);
    assert_eq!(cap.input_device_id(), "default");
    cap.set_input_gain(2.0).unwrap();
    cap.set_input_device("headset-mic-123").unwrap();
    assert_eq!(cap.input_gain(), 2.0);
    assert_eq!(cap.input_device_id(), "headset-mic-123");
    cap.start_recording(Some("manual")).unwrap();
    let p = pcm(&sine(0.2, 440.0, 0.2));
    assert!(!cap.feed_pcm_bytes(&p));
    let wav = cap.stop_recording();
    assert!(!cap.is_recording());
    assert!(wav.starts_with(b"RIFF"));
    let raw = &wav[44..];
    let after = max_abs(&to_floats(&raw[..p.len()]));
    let before = max_abs(&to_floats(&p));
    assert!((after - before * 2.0).abs() <= 0.01);
    assert!(cap.set_input_gain(99.0).unwrap_err().is_invalid());
}

#[test]
fn capture_status_keys_and_sync_from_manager() {
    let tmp = tempfile::tempdir().unwrap();
    let mgr = manager(tmp.path());
    mgr.select("input", "headset-mic-test").unwrap();
    mgr.select("output", "headset-out").unwrap();
    mgr.set_gain(1.75, Some("headset-mic-test")).unwrap();
    let cap = AudioCapture::default();
    cap.sync_from_device_manager(&mgr);
    let st = cap.get_capture_status();
    let keys: Vec<&String> = st.as_object().unwrap().keys().collect();
    assert_eq!(keys.len(), 7);
    for key in [
        "is_recording",
        "capture_mode",
        "vad_enabled",
        "vad_state",
        "input_device_id",
        "output_device_id",
        "input_gain",
    ] {
        assert!(st.get(key).is_some(), "missing {key}");
    }
    assert_eq!(st["input_device_id"], "headset-mic-test");
    assert_eq!(st["output_device_id"], "headset-out");
    assert_eq!(st["input_gain"], 1.75);
    assert_eq!(mgr.get_status()["input_gain"], 1.75);
}

// -- TestNoiseFloorHelper -------------------------------------------------

#[test]
fn silence_suggests_floor_default() {
    let res = measure_noise_floor(&pcm(&silence(1.0)), 16000, None);
    assert!(res["rms"].as_f64().unwrap().abs() <= 0.005);
    assert_eq!(res["suggested_vad_threshold"], 0.02);
    assert_eq!(res["method"], "rms-energy-gate");
    assert_eq!(res["local_only"], true);
    assert_eq!(res["current_vad_threshold"], 0.08);
}

#[test]
fn loud_room_suggests_higher_threshold() {
    let quiet = measure_noise_floor(&pcm(&silence(1.0)), 16000, None);
    let loud = measure_noise_floor(&pcm(&noise(1.0, 0.10, 7)), 16000, None);
    let f = |v: &Value, k: &str| v[k].as_f64().unwrap();
    assert!(f(&loud, "rms") > f(&quiet, "rms"));
    assert!(f(&loud, "suggested_vad_threshold") > f(&quiet, "suggested_vad_threshold"));
    assert!(f(&loud, "suggested_vad_threshold") >= 0.02);
    assert!(f(&loud, "suggested_vad_threshold") <= 0.50);
}

#[test]
fn wav_header_accepted() {
    let wav = voice_audio::wav::encode_pcm16(&pcm(&silence(0.5)), 16000, 1);
    let res = measure_noise_floor(&wav, 16000, None);
    assert_eq!(res["samples"], 8000);
    assert_eq!(res["suggested_vad_threshold"], 0.02);
}

#[test]
fn suggestion_on_vad_scale() {
    let res = measure_noise_floor(&pcm(&sine(0.5, 440.0, 0.4)), 16000, Some(0.1));
    let s = res["suggested_vad_threshold"].as_f64().unwrap();
    assert!((0.02..=0.50).contains(&s));
    assert_eq!(res["current_vad_threshold"], 0.1);
}

// -- TestAudioEndpoints (library halves) ----------------------------------

#[test]
fn status_shape_and_boundaries() {
    let tmp = tempfile::tempdir().unwrap();
    let mgr = manager(tmp.path());
    let st = mgr.get_status();
    for key in [
        "selected",
        "selected_input",
        "selected_output",
        "gains",
        "input_gain",
        "gain_range",
        "local_only",
        "network_egress",
        "browser_api_used",
        "echo_cancellation",
        "noise_suppression",
    ] {
        assert!(st.get(key).is_some(), "missing {key}");
    }
    assert!(st["selected"].get("input").is_some());
    assert!(st["selected"].get("output").is_some());
    assert_eq!(st["gain_range"], json!({"min": 0.0, "max": 4.0, "default": 1.0}));
    assert_eq!(st["echo_cancellation"]["server_side"], false);
    assert_eq!(st["noise_suppression"]["available"], false);
}

#[test]
fn select_result_shape() {
    let tmp = tempfile::tempdir().unwrap();
    let mgr = manager(tmp.path());
    let r = mgr.select("mic", "headset-mic-test").unwrap();
    assert_eq!(r["success"], true);
    assert_eq!(r["kind"], "input");
    assert_eq!(r["device_id"], "headset-mic-test");
    assert_eq!(r["selected"]["input"], "headset-mic-test");
    assert_eq!(mgr.get_status()["selected_input"], "headset-mic-test");
    assert_eq!(mgr.get_gain("headset-mic-test").unwrap(), 1.0);
}
