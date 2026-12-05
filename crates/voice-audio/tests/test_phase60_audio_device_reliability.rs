//! Port of `tests/test_phase60_audio_device_reliability.py`.
//!
//! Python tests 03 and 04 only exercised a `MagicMock`; here they run the
//! real error path: opening a microphone that does not exist must return a
//! `Device` error, record `last_error`, and leave the capture usable.
//! Test 15 (Hindi dictionary round trip) belongs to the text crate.

#[allow(dead_code)]
mod common;

use common::*;
use voice_audio::audio_capture::AudioCapture;
use voice_audio::audio_devices::{AudioDeviceManager, DEFAULT_GAIN, GAIN_MAX, GAIN_MIN, KIND_INPUT, KIND_OUTPUT};
use voice_audio::vad::{VadConfig, VoiceActivityDetector, STATE_ENDPOINTED, STATE_IDLE, STATE_LISTENING, STATE_SPEECH};
use voice_audio::wake_word::{
    EnergyKeywordSpotter, WakeWordConfig, WakeWordDetector, STATE_IDLE as WAKE_IDLE,
    STATE_LISTENING as WAKE_LISTENING, STATE_WAKE_FIRED,
};

struct Fixture {
    _tmp: tempfile::TempDir,
    path: std::path::PathBuf,
    mgr: AudioDeviceManager,
}

fn fixture() -> Fixture {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("audio_devices.json");
    let mgr = AudioDeviceManager::new(&path, DEFAULT_GAIN);
    Fixture { _tmp: tmp, path, mgr }
}

/// `np.linspace(0, secs, n, endpoint=False)` sine.
fn lin_sine(secs: f64, freq: f64, amp: f64) -> Vec<f64> {
    sine(secs, freq, amp)
}

#[test]
fn test_00_constants() {
    assert_eq!(GAIN_MIN, 0.0);
    assert_eq!(GAIN_MAX, 4.0);
    assert_eq!(DEFAULT_GAIN, 1.0);
    assert_eq!(KIND_INPUT, "input");
    assert_eq!(KIND_OUTPUT, "output");
}

#[test]
fn test_01_audio_device_enumeration() {
    let f = fixture();
    let res = f.mgr.list_devices();
    for key in ["input_devices", "output_devices", "selected_input", "selected_output"] {
        assert!(res.get(key).is_some(), "missing {key}");
    }
    assert!(res["input_devices"].is_array());
    assert!(res["output_devices"].is_array());
    assert!(res.get("source").is_some());
}

#[test]
fn test_02_device_selection_valid_and_invalid() {
    let f = fixture();
    let sel = f.mgr.select_device(KIND_INPUT, "usb-mic-01", Some(1.5)).unwrap();
    assert_eq!(sel["success"], true);
    assert_eq!(sel["selected_input"], "usb-mic-01");
    assert_eq!(f.mgr.get_device_gain("usb-mic-01").unwrap(), 1.5);
    assert!(f.mgr.select_device("invalid_kind", "usb-mic-01", None).unwrap_err().is_invalid());
    assert!(f.mgr.select_device(KIND_INPUT, "usb-mic-01", Some(10.0)).unwrap_err().is_invalid());
    // Python keeps the stored gain when the new one is rejected.
    assert_eq!(f.mgr.get_device_gain("usb-mic-01").unwrap(), 1.5);
}

#[test]
fn test_03_permission_or_missing_device_reported_without_crash() {
    let cap = AudioCapture::default();
    cap.set_input_device("kelvra-test-no-such-device-0001").unwrap();
    let err = cap.start_microphone().unwrap_err();
    assert!(!err.is_invalid(), "hardware failures are Device errors, not Invalid");
    assert!(!cap.is_microphone_active());
    let last = cap.last_error().expect("last_error recorded");
    assert!(!last.is_empty());
    let status = cap.get_microphone_status();
    assert_eq!(status["active"], false);
    assert!(status["last_error"].is_string());
}

#[test]
fn test_04_capture_initialization_failure_keeps_feed_path_working() {
    let cap = AudioCapture::default();
    cap.set_input_device("cpal:999999").unwrap();
    assert!(cap.start_microphone().is_err());
    assert!(cap.last_error().is_some());
    // The feed-only path is unaffected by the failed open.
    cap.start_recording(Some("manual")).unwrap();
    assert!(!cap.feed_pcm_bytes(&pcm(&sine(0.1, 440.0, 0.5))));
    let wav = cap.stop_recording();
    assert_eq!(wav.len(), 44 + 3200);
}

#[test]
fn test_05_vad_synthetic_signal_processing() {
    let vad = VoiceActivityDetector::new(
        VadConfig { threshold: 0.1, silence_ms_to_end: 300, ..VadConfig::default() },
        true,
    );
    assert_eq!(vad.state(), STATE_LISTENING);
    let p = pcm(&lin_sine(0.5, 440.0, 0.5));
    vad.process_pcm_bytes(&p);
    assert!([STATE_SPEECH, STATE_LISTENING, STATE_ENDPOINTED].contains(&vad.state()));
}

#[test]
fn test_06_silence_and_speech_transitions() {
    let vad = VoiceActivityDetector::new(
        VadConfig { threshold: 0.08, silence_ms_to_end: 200, min_utterance_ms: 50, ..VadConfig::default() },
        true,
    );
    assert_eq!(vad.state(), STATE_LISTENING);
    vad.process_pcm_bytes(&pcm(&lin_sine(0.2, 300.0, 0.8)));
    assert_eq!(vad.state(), STATE_SPEECH);
    let fired = vad.process_pcm_bytes(&pcm(&silence(0.3)));
    assert!(fired || vad.state() == STATE_ENDPOINTED);
}

#[test]
fn test_07_wake_state_transitions() {
    let det = WakeWordDetector::new(WakeWordConfig::default(), Some(Box::new(EnergyKeywordSpotter)), false);
    assert_eq!(det.state(), WAKE_IDLE);
    det.enable();
    assert_eq!(det.state(), WAKE_LISTENING);
    let fired = det.process_pcm_bytes(&pcm(&lin_sine(0.2, 500.0, 0.9)));
    assert!(fired);
    assert_eq!(det.state(), STATE_WAKE_FIRED);
    det.acknowledge_wake();
    assert_eq!(det.state(), WAKE_LISTENING);
}

#[test]
fn test_08_interruption_during_active_output() {
    // Python simulated the barge-in with a local closure; the real contract
    // is the classifier: endpointed speech while TTS plays is a barge event.
    let vad = VoiceActivityDetector::default();
    let fires = feed_chunks(|c| vad.process_pcm_bytes(c), &pcm(&cat(&[sine(0.5, 440.0, 0.6), silence(1.2)])), 100);
    let endpoint = count(&fires) == 1;
    let mut tts_playback_active = true;
    let mut interrupted = false;
    if voice_audio::vad::is_barge_event(endpoint, tts_playback_active) {
        tts_playback_active = false;
        interrupted = true;
    }
    assert!(interrupted);
    assert!(!tts_playback_active);
}

#[test]
fn test_09_device_disconnect_handling() {
    let f = fixture();
    f.mgr.select_device(KIND_INPUT, "usb-headset-mic", None).unwrap();
    assert_eq!(f.mgr.selected_input(), "usb-headset-mic");
    let d = f.mgr.handle_device_disconnected("usb-headset-mic").unwrap();
    assert_eq!(d["disconnected"], true);
    assert_eq!(d["fallback_to_default"], true);
    assert_eq!(f.mgr.selected_input(), "default");
    // Persisted.
    let mgr2 = AudioDeviceManager::new(&f.path, DEFAULT_GAIN);
    assert_eq!(mgr2.selected_input(), "default");
}

#[test]
fn test_10_device_reconnection_and_recovery() {
    let f = fixture();
    f.mgr.select_device(KIND_INPUT, "bluetooth-mic", None).unwrap();
    f.mgr.handle_device_disconnected("bluetooth-mic").unwrap();
    assert_eq!(f.mgr.selected_input(), "default");
    let r = f.mgr.handle_device_reconnected("bluetooth-mic", KIND_INPUT).unwrap();
    assert_eq!(r["reconnected"], true);
    assert_eq!(f.mgr.selected_input(), "bluetooth-mic");
    assert!(f.mgr.handle_device_reconnected("bluetooth-mic", "bogus").unwrap_err().is_invalid());
}

#[test]
fn test_11_repeated_capture_start_stop_cycles() {
    let vad = VoiceActivityDetector::new(VadConfig::default(), true);
    for _ in 0..5 {
        vad.set_enabled(true);
        assert_eq!(vad.state(), STATE_LISTENING);
        vad.set_enabled(false);
        assert_eq!(vad.state(), STATE_IDLE);
    }
    let cap = AudioCapture::default();
    for _ in 0..5 {
        assert!(cap.start_recording(None).unwrap());
        assert!(cap.is_recording());
        assert!(cap.stop_recording().starts_with(b"RIFF"));
        assert!(!cap.is_recording());
    }
}

#[test]
fn test_12_resource_cleanup_on_stop() {
    let vad = VoiceActivityDetector::new(VadConfig::default(), true);
    vad.set_enabled(true);
    vad.process_pcm_bytes(&pcm(&vec![0.1; 1600]));
    assert!(vad.history_len() > 0);
    vad.set_enabled(false);
    assert_eq!(vad.state(), STATE_IDLE);
    assert_eq!(vad.utterance_len(), 0);
    assert_eq!(vad.history_len(), 0);
    // Capture: stop releases the buffer and any microphone handle.
    let cap = AudioCapture::default();
    cap.start_recording(Some("manual")).unwrap();
    cap.feed_pcm_bytes(&pcm(&vec![0.1; 1600]));
    cap.stop_recording();
    assert!(!cap.is_microphone_active());
    assert!(cap.stop_recording().is_empty());
}

#[test]
fn test_13_error_reporting_and_diagnostics() {
    let f = fixture();
    let diag = f.mgr.get_device_diagnostics();
    for key in ["selected_input", "selected_output", "input_gain", "last_error", "devices_file", "configured_devices_count"] {
        assert!(diag.get(key).is_some(), "missing {key}");
    }
    assert!(diag["last_error"].is_null());
    assert_eq!(diag["configured_devices_count"], 1);
}

#[test]
fn test_14_configuration_parsing_and_validation() {
    let f = fixture();
    f.mgr.select_device(KIND_INPUT, "test-mic", Some(1.2)).unwrap();
    let raw = std::fs::read_to_string(&f.path).unwrap();
    assert!(raw.contains("test-mic"));
    assert!(raw.contains("1.2"));
    let parsed: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(parsed["version"], 1);
    assert_eq!(parsed["selected"]["input"], "test-mic");
    assert_eq!(parsed["gains"]["test-mic"], 1.2);
}
