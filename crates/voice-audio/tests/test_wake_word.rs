//! Port of `tests/test_wake_word.py` (P1-4 on-device wake word).
//! HTTP-level cases (`TestWakeWordEndpoints`) belong to the server crate; the
//! status-shape assertions are mirrored here at the library level.

#[allow(dead_code)]
mod common;

use std::sync::{Arc, Mutex};

use common::*;
use voice_audio::wake_word::{
    measure_false_accept_rate, EnergyKeywordSpotter, KeywordSpotter, TemplateKeywordSpotter, WakeWordConfig,
    WakeWordDetector, STATE_IDLE, STATE_LISTENING, STATE_WAKE_FIRED,
};

fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

// -- TestWakeWordConfig ---------------------------------------------------

#[test]
fn defaults_off_and_16khz() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = test_config(tmp.path());
    assert!(!cfg.wake_word_enabled);
    assert_eq!(cfg.wake_word_sample_rate, 16000);
    let det = WakeWordDetector::default();
    assert!(!det.enabled());
    assert_eq!(det.state(), STATE_IDLE);
    let server_det = WakeWordDetector::from_config(&cfg);
    assert!(!server_det.enabled());
    assert_eq!(server_det.state(), STATE_IDLE);
}

#[test]
fn env_defaults_match_module() {
    let cfg = WakeWordConfig::default();
    assert_eq!(cfg.sample_rate, 16000);
    assert!(0.0 < cfg.threshold && cfg.threshold < 1.0);
}

// -- TestWakeWordStateMachine ---------------------------------------------

#[test]
fn idle_to_listening_to_wake_fired() {
    let det = WakeWordDetector::default();
    assert_eq!(det.state(), STATE_IDLE);
    let loud = pcm(&sine(0.5, 440.0, 0.6));
    assert!(!det.process_pcm_bytes(&loud));
    assert_eq!(det.state(), STATE_IDLE);
    det.set_enabled(true);
    assert!(det.enabled());
    assert_eq!(det.state(), STATE_LISTENING);
    assert!(det.process_pcm_bytes(&loud));
    assert_eq!(det.state(), STATE_WAKE_FIRED);
    det.acknowledge_wake();
    assert_eq!(det.state(), STATE_LISTENING);
    det.set_enabled(false);
    assert_eq!(det.state(), STATE_IDLE);
    assert!(!det.process_pcm_bytes(&loud));
}

#[test]
fn start_listening_requires_consent() {
    let det = WakeWordDetector::default();
    det.start_listening();
    assert_eq!(det.state(), STATE_IDLE);
    det.set_enabled(true);
    det.stop_listening();
    assert_eq!(det.state(), STATE_IDLE);
    det.start_listening();
    assert_eq!(det.state(), STATE_LISTENING);
}

// -- TestWakeWordFalseAcceptHarness ---------------------------------------

#[test]
fn harness_runs_and_reports() {
    let mut non_keyword: Vec<Vec<u8>> = Vec::new();
    for _ in 0..5 {
        non_keyword.push(pcm(&silence(1.0)));
    }
    for i in 0..10 {
        non_keyword.push(pcm(&noise(1.0, 0.03, i)));
    }
    for _ in 0..5 {
        non_keyword.push(pcm(&sine(1.0, 440.0, 0.08)));
    }
    let keyword: Vec<Vec<u8>> = (0..5).map(|_| pcm(&sine(0.3, 440.0, 0.6))).collect();
    let report = measure_false_accept_rate(WakeWordDetector::default, &non_keyword, &keyword);
    let far = report["false_accept_rate"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&far));
    assert_eq!(report["false_accepts"], 0);
    assert_eq!(report["true_accepts"], keyword.len());
    assert_eq!(report["false_accept_rate"], 0.0);
    assert_eq!(report["true_accept_rate"], 1.0);
    assert_eq!(report["non_keyword_trials"], 20);
    assert_eq!(report["keyword_trials"], 5);
}

// -- TestWakeWordZeroNetwork ----------------------------------------------

#[test]
fn module_has_no_network_imports() {
    assert_no_network("wake_word.rs", include_str!("../src/wake_word.rs"));
}

#[test]
fn detection_works_offline() {
    let det = WakeWordDetector::default();
    det.set_enabled(true);
    assert!(!det.process_pcm_bytes(&pcm(&silence(0.5))));
    let det2 = WakeWordDetector::default();
    det2.set_enabled(true);
    assert!(det2.process_pcm_bytes(&pcm(&sine(0.5, 440.0, 0.6))));
}

// -- TestWakeWordSpottersAndHooks -----------------------------------------

struct LoudSpotter;

impl KeywordSpotter for LoudSpotter {
    fn name(&self) -> &str {
        "LoudSpotter"
    }
    fn score_frame(&self, _samples: &[f32]) -> anyhow::Result<f64> {
        Ok(1.0)
    }
}

#[test]
fn custom_spotter_slot() {
    let det = WakeWordDetector::new(WakeWordConfig::default(), Some(Box::new(LoudSpotter)), false);
    det.set_enabled(true);
    assert!(det.process_pcm_bytes(&pcm(&silence(0.5))));
    assert_eq!(det.spotter_name(), "LoudSpotter");
}

struct FailingSpotter;

impl KeywordSpotter for FailingSpotter {
    fn name(&self) -> &str {
        "FailingSpotter"
    }
    fn score_frame(&self, _samples: &[f32]) -> anyhow::Result<f64> {
        anyhow::bail!("model crashed")
    }
}

#[test]
fn spotter_error_never_fires_or_crashes() {
    let det = WakeWordDetector::new(WakeWordConfig::default(), Some(Box::new(FailingSpotter)), false);
    det.set_enabled(true);
    assert!(!det.process_pcm_bytes(&pcm(&sine(0.5, 440.0, 0.6))));
    assert_eq!(det.state(), STATE_LISTENING);
}

#[test]
fn template_spotter_fallback_and_enroll() {
    let mut spot = TemplateKeywordSpotter::default();
    assert!(!spot.has_template());
    let frame = f32s(&sine(0.02, 440.0, 0.6));
    let a = spot.score_frame(&frame).unwrap();
    let b = EnergyKeywordSpotter.score_frame(&frame).unwrap();
    assert!((a - b).abs() < 1e-12);
    spot.register_template(&f32s(&sine(0.2, 440.0, 0.6))).unwrap();
    assert!(spot.has_template());
    assert!(spot.score_frame(&frame).unwrap() >= 0.0);
    spot.clear_template();
    assert!(!spot.has_template());
    assert!(spot.register_template(&[0.0f32; 4]).unwrap_err().is_invalid());
}

#[test]
fn engine_hooks_fire_only_when_enabled() {
    let det = WakeWordDetector::default();
    let calls: Arc<Mutex<Vec<(String, serde_json::Value)>>> = Arc::new(Mutex::new(Vec::new()));
    for eid in ["windows_local", "macos_native", "model_api"] {
        let c = calls.clone();
        let id = eid.to_string();
        det.register_engine_hook(eid, Arc::new(move |ev| c.lock().unwrap().push((id.clone(), ev.clone()))))
            .unwrap();
    }
    let loud = pcm(&sine(0.5, 440.0, 0.6));
    assert!(!det.process_pcm_bytes(&loud));
    assert!(calls.lock().unwrap().is_empty());
    det.set_enabled(true);
    assert!(det.process_pcm_bytes(&loud));
    let mut ids: Vec<String> = calls.lock().unwrap().iter().map(|(e, _)| e.clone()).collect();
    ids.sort();
    assert_eq!(ids, vec!["macos_native", "model_api", "windows_local"]);
    for (eid, ev) in calls.lock().unwrap().iter() {
        assert_eq!(ev["engine_id"], eid.as_str());
        assert_eq!(ev["state"], STATE_WAKE_FIRED);
        assert_eq!(ev["wake_word"], "kelvra");
        assert_eq!(ev["spotter"], "EnergyKeywordSpotter");
    }
    let err = det.register_engine_hook("browser_speech_api", Arc::new(|_| {})).unwrap_err();
    assert!(err.is_invalid());
}

#[test]
fn configure_trims_and_clamps() {
    let det = WakeWordDetector::default();
    let long = format!("  {}  ", "x".repeat(40));
    let s = det.configure(Some(&long), Some(5.0));
    assert_eq!(s["wake_word"].as_str().unwrap().len(), 32);
    assert_eq!(s["threshold"], 0.99);
    let s = det.configure(Some("   "), Some(-1.0));
    assert_eq!(s["wake_word"].as_str().unwrap().len(), 32);
    assert_eq!(s["threshold"], 0.01);
}

// -- TestWakeWordEndpoints (library-level shape checks) -------------------

#[test]
fn status_shape_defaults_off() {
    let det = WakeWordDetector::default();
    let data = det.get_status();
    for key in [
        "enabled",
        "state",
        "wake_word",
        "threshold",
        "sample_rate",
        "spotter",
        "last_wake_at",
        "engine_hooks",
        "local_only",
        "network_egress",
        "browser_api_used",
    ] {
        assert!(data.get(key).is_some(), "missing {key}");
    }
    assert_eq!(data["enabled"], false);
    assert_eq!(data["state"], STATE_IDLE);
    assert_eq!(data["sample_rate"], 16000);
    assert_eq!(data["local_only"], true);
    assert_eq!(data["browser_api_used"], false);
    assert!(data["last_wake_at"].is_null());
    assert_eq!(data["engine_hooks"]["windows_local"], 0);
}

#[test]
fn toggle_state_machine_snapshots() {
    let det = WakeWordDetector::default();
    let r1 = det.set_enabled(true);
    assert_eq!(r1["enabled"], true);
    assert_eq!(r1["state"], STATE_LISTENING);
    assert_eq!(det.get_status()["enabled"], true);
    let r3 = det.set_enabled(false);
    assert_eq!(r3["enabled"], false);
    assert_eq!(r3["state"], STATE_IDLE);
}
