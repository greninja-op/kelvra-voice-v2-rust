//! Port of `tests/test_vad.py` (P1-6 silence-based endpointing).
//! HTTP-level cases (`TestVadEndpoints`) belong to the server crate; the
//! status-shape assertions are mirrored here at the library level.

#[allow(dead_code)]
mod common;

use common::*;
use voice_audio::audio_capture::AudioCapture;
use voice_audio::vad::{
    is_barge_event, VadConfig, VoiceActivityDetector, STATE_ENDPOINTED, STATE_IDLE, STATE_LISTENING,
    STATE_SPEECH,
};

fn feed_vad(det: &VoiceActivityDetector, pcm: &[u8]) -> Vec<bool> {
    feed_chunks(|c| det.process_pcm_bytes(c), pcm, 100)
}

// -- TestVadConfig --------------------------------------------------------

#[test]
fn defaults_on_and_16khz() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = test_config(tmp.path());
    assert!(cfg.vad_enabled);
    assert_eq!(cfg.vad_sample_rate, 16000);
    let det = VoiceActivityDetector::default();
    assert!(det.enabled());
    assert_eq!(det.state(), STATE_LISTENING);
}

#[test]
fn defaults_conservative() {
    let cfg = VadConfig::default();
    assert_eq!(cfg.sample_rate, 16000);
    assert!(0.0 < cfg.threshold && cfg.threshold < 0.2);
    assert!(cfg.silence_ms_to_end >= 500);
    assert!(cfg.pre_roll_ms > 0);
    assert!(cfg.min_utterance_ms > 0);
    let tmp = tempfile::tempdir().unwrap();
    let app = test_config(tmp.path());
    assert_eq!(app.vad_threshold, cfg.threshold);
    assert_eq!(app.vad_silence_ms_to_end, cfg.silence_ms_to_end);
    assert_eq!(app.vad_min_utterance_ms, cfg.min_utterance_ms);
    assert_eq!(app.vad_pre_roll_ms, cfg.pre_roll_ms);
    assert_eq!(VadConfig::from_config(&app), cfg);
}

// -- TestVadStateMachine --------------------------------------------------

#[test]
fn idle_listening_speech_endpointed() {
    let det = VoiceActivityDetector::new(VadConfig::default(), false);
    assert_eq!(det.state(), STATE_IDLE);
    let loud = pcm(&sine(0.5, 440.0, 0.6));
    assert!(!det.process_pcm_bytes(&loud));
    assert_eq!(det.state(), STATE_IDLE);
    det.set_enabled(true);
    assert_eq!(det.state(), STATE_LISTENING);
    assert!(!det.process_pcm_bytes(&pcm(&silence(0.5))));
    assert_eq!(det.state(), STATE_LISTENING);
    det.process_pcm_bytes(&pcm(&sine(0.3, 440.0, 0.6)));
    assert_eq!(det.state(), STATE_SPEECH);
    assert!(det.process_pcm_bytes(&pcm(&silence(1.2))));
    assert_eq!(det.state(), STATE_ENDPOINTED);
    det.acknowledge_endpoint();
    assert_eq!(det.state(), STATE_LISTENING);
    det.set_enabled(false);
    assert_eq!(det.state(), STATE_IDLE);
}

#[test]
fn short_blip_below_min_utterance_never_starts() {
    let det = VoiceActivityDetector::default();
    let fires = feed_vad(&det, &pcm(&cat(&[sine(0.06, 440.0, 0.6), silence(1.2)])));
    assert_eq!(count(&fires), 0);
    assert_eq!(det.state(), STATE_LISTENING);
}

#[test]
fn background_noise_never_starts() {
    let det = VoiceActivityDetector::default();
    let fires = feed_vad(&det, &pcm(&noise(2.0, 0.03, 7)));
    assert_eq!(count(&fires), 0);
    assert_eq!(det.state(), STATE_LISTENING);
}

#[test]
fn max_utterance_safety_cap_fires() {
    let det = VoiceActivityDetector::new(VadConfig { max_utterance_s: 1.0, ..VadConfig::default() }, true);
    let fires = feed_vad(&det, &pcm(&sine(2.0, 440.0, 0.6)));
    assert_eq!(count(&fires), 1);
    assert_eq!(det.state(), STATE_ENDPOINTED);
}

// -- TestVadNoSplitOnShortPauses ------------------------------------------

#[test]
fn sub_threshold_pause_does_not_split() {
    let det = VoiceActivityDetector::default();
    let stream = pcm(&cat(&[sine(0.4, 440.0, 0.6), silence(0.3), sine(0.4, 440.0, 0.6), silence(1.2)]));
    let fires = feed_vad(&det, &stream);
    assert_eq!(count(&fires), 1, "expected exactly one endpoint, got {}", count(&fires));
    assert_eq!(det.state(), STATE_ENDPOINTED);
    let utter = to_floats(&det.get_utterance_pcm());
    let utter_s = utter.len() as f64 / SR as f64;
    assert!(utter_s >= 0.8, "utterance {utter_s}");
    let half = utter.len() / 2;
    let th = det.config().threshold;
    assert!(rms(&utter[..half]) > th);
    assert!(rms(&utter[half..]) > th);
}

// -- TestVadSingleEndFire -------------------------------------------------

#[test]
fn trailing_silence_ends_exactly_once() {
    let det = VoiceActivityDetector::default();
    det.process_pcm_bytes(&pcm(&sine(0.5, 440.0, 0.6)));
    assert_eq!(det.state(), STATE_SPEECH);
    let fires = feed_vad(&det, &pcm(&silence(3.0)));
    assert_eq!(count(&fires), 1, "expected single end-fire, got {}", count(&fires));
    assert_eq!(det.state(), STATE_ENDPOINTED);
    assert!(!det.process_pcm_bytes(&pcm(&silence(1.0))));
    assert!(!det.process_pcm_bytes(&pcm(&sine(0.5, 440.0, 0.6))));
}

// -- TestVadOnsetIntact ---------------------------------------------------

#[test]
fn pre_roll_preserves_onset() {
    let det = VoiceActivityDetector::default();
    let stream = pcm(&cat(&[silence(0.4), sine(0.5, 440.0, 0.6), silence(1.2)]));
    let fires = feed_vad(&det, &stream);
    assert_eq!(count(&fires), 1);
    let utter = to_floats(&det.get_utterance_pcm());
    let utter_s = utter.len() as f64 / SR as f64;
    let cfg = det.config();
    assert!(rms(&utter[..(SR as f64 * 0.1) as usize]) < cfg.threshold);
    assert!(utter_s >= 0.70, "utterance {utter_s}");
    let frame = (SR as f64 * 0.02) as usize;
    let mut first_speech = None;
    let mut i = 0;
    while i < utter.len() {
        let end = (i + frame).min(utter.len());
        if rms(&utter[i..end]) >= cfg.threshold {
            first_speech = Some(i as f64 / SR as f64);
            break;
        }
        i += frame;
    }
    let first = first_speech.expect("utterance must contain speech");
    let window = (cfg.pre_roll_ms + cfg.min_utterance_ms) as f64 / 1000.0 + 0.05;
    assert!(first < window, "first speech {first} window {window}");
}

// -- TestVadZeroNetwork ---------------------------------------------------

#[test]
fn module_has_no_network_imports() {
    let src = include_str!("../src/vad.rs");
    assert_no_network("vad.rs", src);
    assert_no_browser_api("vad.rs", src);
}

#[test]
fn endpointing_works_offline() {
    // Python patched socket.socket to raise; Rust has no runtime hook, so the
    // guarantee is the source scan above plus a plain run here.
    let det = VoiceActivityDetector::default();
    assert!(!det.process_pcm_bytes(&pcm(&silence(0.5))));
    let det2 = VoiceActivityDetector::default();
    let fires = feed_vad(&det2, &pcm(&cat(&[sine(0.5, 440.0, 0.6), silence(1.2)])));
    assert_eq!(count(&fires), 1);
}

// -- TestAudioCaptureVadIntegration ---------------------------------------

fn parse_wav(wav: &[u8]) -> (u32, usize) {
    let d = voice_audio::wav::decode(wav, None).unwrap();
    (d.sample_rate, d.samples.len())
}

#[test]
fn auto_mode_endpoints_and_returns_valid_wav() {
    let cap = AudioCapture::default();
    assert_eq!(cap.capture_mode(), "auto");
    assert!(cap.vad_enabled());
    assert!(cap.start_recording(None).unwrap());
    let stream = pcm(&cat(&[sine(0.4, 440.0, 0.6), silence(0.3), sine(0.4, 440.0, 0.6), silence(1.2)]));
    let fires = feed_chunks(|c| cap.feed_pcm_bytes(c), &stream, 100);
    assert_eq!(count(&fires), 1);
    assert_eq!(cap.vad_state(), STATE_ENDPOINTED);
    let wav = cap.stop_recording();
    assert!(wav.starts_with(b"RIFF"));
    let (rate, frames) = parse_wav(&wav);
    assert_eq!(rate, 16000);
    assert!(frames > SR as usize);
}

#[test]
fn manual_fallback_never_auto_ends() {
    let cap = AudioCapture::default();
    assert!(cap.start_recording(Some("manual")).unwrap());
    assert_eq!(cap.capture_mode(), "manual");
    let stream = pcm(&cat(&[sine(0.4, 440.0, 0.6), silence(0.3), sine(0.4, 440.0, 0.6), silence(1.5)]));
    let fires = feed_chunks(|c| cap.feed_pcm_bytes(c), &stream, 100);
    assert_eq!(count(&fires), 0, "manual mode must never auto-end");
    let wav = cap.stop_recording();
    assert!(wav.starts_with(b"RIFF"));
    let err = cap.start_recording(Some("browser_speech_api")).unwrap_err();
    assert!(err.is_invalid());
}

#[test]
fn stop_without_audio_returns_silence_and_not_recording_returns_empty() {
    let cap = AudioCapture::default();
    assert!(cap.stop_recording().is_empty());
    cap.start_recording(Some("manual")).unwrap();
    let wav = cap.stop_recording();
    let (rate, frames) = parse_wav(&wav);
    assert_eq!(rate, 16000);
    assert_eq!(frames, 24000);
    assert_eq!(wav.len(), 44 + 48000);
}

// -- TestVadEndpoints (library-level shape checks) ------------------------

#[test]
fn status_shape_default_on() {
    let det = VoiceActivityDetector::default();
    let data = det.get_status();
    for key in [
        "enabled",
        "state",
        "threshold",
        "sample_rate",
        "frame_ms",
        "silence_ms_to_end",
        "min_utterance_ms",
        "pre_roll_ms",
        "max_utterance_s",
        "utterance_seconds",
        "local_only",
        "network_egress",
        "browser_api_used",
    ] {
        assert!(data.get(key).is_some(), "missing {key}");
    }
    assert_eq!(data.as_object().unwrap().len(), 13);
    assert_eq!(data["enabled"], true);
    assert_eq!(data["sample_rate"], 16000);
    assert_eq!(data["local_only"], true);
    assert_eq!(data["browser_api_used"], false);
}

#[test]
fn toggle_state_machine_snapshots() {
    let cap = AudioCapture::default();
    let r1 = cap.set_vad_enabled(false);
    assert_eq!(r1["enabled"], false);
    assert_eq!(r1["state"], STATE_IDLE);
    assert_eq!(cap.vad().get_status()["enabled"], false);
    let r3 = cap.set_vad_enabled(true);
    assert_eq!(r3["enabled"], true);
    assert_eq!(r3["state"], STATE_LISTENING);
}

#[test]
fn dictate_start_mode_manual_fallback() {
    let cap = AudioCapture::default();
    cap.start_recording(Some("manual")).unwrap();
    assert_eq!(cap.get_capture_status()["capture_mode"], "manual");
    cap.stop_recording();
}

#[test]
fn configure_clamps_like_python() {
    let det = VoiceActivityDetector::default();
    let s = det.configure(Some(5.0), Some(1), Some(99999), Some(-5));
    assert_eq!(s["threshold"], 0.9);
    assert_eq!(s["silence_ms_to_end"], 100);
    assert_eq!(s["min_utterance_ms"], 2000);
    assert_eq!(s["pre_roll_ms"], 0);
}

#[test]
fn hooks_fire_once_with_event_shape() {
    use std::sync::{Arc, Mutex};
    let det = VoiceActivityDetector::default();
    let seen: Arc<Mutex<Vec<serde_json::Value>>> = Arc::new(Mutex::new(Vec::new()));
    let s2 = seen.clone();
    det.register_utterance_hook(Arc::new(move |ev| s2.lock().unwrap().push(ev.clone())));
    let fires = feed_vad(&det, &pcm(&cat(&[sine(0.5, 440.0, 0.6), silence(1.2)])));
    assert_eq!(count(&fires), 1);
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0]["state"], STATE_ENDPOINTED);
    assert!(seen[0]["utterance_seconds"].as_f64().unwrap() > 0.4);
}

#[test]
fn barge_event_classifier() {
    assert!(is_barge_event(true, true));
    assert!(!is_barge_event(true, false));
    assert!(!is_barge_event(false, true));
}
