//! Silence-based utterance endpointing. Port of `src/vad.py` (P1-6).
//!
//! Pure local DSP: normalized RMS energy plus a hangover state machine
//! `idle -> listening -> speech -> endpointed` (latched). A rolling history
//! (pre-roll + onset window) seeds the utterance when speech is confirmed, so
//! the onset is never clipped. Trailing hangover silence is trimmed from the
//! stored utterance. The endpoint fires exactly once per utterance until
//! acknowledged. No network I/O anywhere in this module.
//!
//! Documented edges (energy VAD physics, same as the Python module): a pause
//! longer than `silence_ms_to_end` ends the utterance; speech quieter than
//! `threshold` is silence; loud non-speech bursts longer than
//! `min_utterance_ms` open an utterance; utterances longer than
//! `max_utterance_s` auto-end.

use std::collections::VecDeque;
use std::sync::Arc;

use parking_lot::Mutex;
use serde_json::{json, Value};

use crate::pcm::{floats_to_pcm_bytes, pcm_bytes_to_floats, rms_normalized, strip_wav_header, unix_time};

pub const STATE_IDLE: &str = "idle";
pub const STATE_LISTENING: &str = "listening";
pub const STATE_SPEECH: &str = "speech";
pub const STATE_ENDPOINTED: &str = "endpointed";

pub const DEFAULT_THRESHOLD: f64 = 0.08;
pub const DEFAULT_SAMPLE_RATE: u32 = 16000;
pub const DEFAULT_FRAME_MS: u32 = 20;
pub const DEFAULT_SILENCE_MS_TO_END: u32 = 800;
pub const DEFAULT_MIN_UTTERANCE_MS: u32 = 200;
pub const DEFAULT_PRE_ROLL_MS: u32 = 250;
pub const DEFAULT_MAX_UTTERANCE_S: f64 = 30.0;

/// P1-5 barge-in classifier: endpointed speech during TTS playback.
/// When true the caller stops TTS first, then handles the utterance as a
/// normal command.
pub fn is_barge_event(endpoint_fired: bool, tts_playing: bool) -> bool {
    endpoint_fired && tts_playing
}

/// Tunable VAD parameters (Python `VadConfig`).
#[derive(Debug, Clone, PartialEq)]
pub struct VadConfig {
    pub threshold: f64,
    pub sample_rate: u32,
    pub frame_ms: u32,
    pub silence_ms_to_end: u32,
    pub min_utterance_ms: u32,
    pub pre_roll_ms: u32,
    pub max_utterance_s: f64,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold: DEFAULT_THRESHOLD,
            sample_rate: DEFAULT_SAMPLE_RATE,
            frame_ms: DEFAULT_FRAME_MS,
            silence_ms_to_end: DEFAULT_SILENCE_MS_TO_END,
            min_utterance_ms: DEFAULT_MIN_UTTERANCE_MS,
            pre_roll_ms: DEFAULT_PRE_ROLL_MS,
            max_utterance_s: DEFAULT_MAX_UTTERANCE_S,
        }
    }
}

impl VadConfig {
    /// The `KELVRA_VAD_*` settings (what `AudioCapture()` builds in Python).
    pub fn from_config(cfg: &voice_config::Config) -> Self {
        Self {
            threshold: cfg.vad_threshold,
            sample_rate: cfg.vad_sample_rate,
            frame_ms: cfg.vad_frame_ms,
            silence_ms_to_end: cfg.vad_silence_ms_to_end,
            min_utterance_ms: cfg.vad_min_utterance_ms,
            pre_roll_ms: cfg.vad_pre_roll_ms,
            max_utterance_s: cfg.vad_max_utterance_s,
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "threshold": self.threshold,
            "sample_rate": self.sample_rate,
            "frame_ms": self.frame_ms,
            "silence_ms_to_end": self.silence_ms_to_end,
            "min_utterance_ms": self.min_utterance_ms,
            "pre_roll_ms": self.pre_roll_ms,
            "max_utterance_s": self.max_utterance_s,
        })
    }
}

/// Endpoint-event callback. Receives `{"utterance_seconds", "timestamp",
/// "state"}`. Runs while the detector lock is held: it must not call back
/// into the detector and must not do network I/O.
pub type UtteranceHook = Arc<dyn Fn(&Value) + Send + Sync>;

struct VadInner {
    config: VadConfig,
    enabled: bool,
    state: &'static str,
    history: VecDeque<f32>,
    history_cap: usize,
    onset_ms: f64,
    in_speech: bool,
    silence_ms: f64,
    utterance: Vec<f32>,
    utterance_seconds: f64,
    endpointed_at: Option<f64>,
    hooks: Vec<UtteranceHook>,
}

impl VadInner {
    fn history_capacity(&self) -> usize {
        let ms = self.config.pre_roll_ms + self.config.min_utterance_ms + self.config.frame_ms;
        16usize.max((self.config.sample_rate as f64 * ms as f64 / 1000.0) as usize)
    }

    fn frame_ms(&self, n: usize) -> f64 {
        1000.0 * n as f64 / self.config.sample_rate.max(1) as f64
    }

    fn reset(&mut self) {
        self.history.clear();
        self.onset_ms = 0.0;
        self.in_speech = false;
        self.silence_ms = 0.0;
        self.utterance = Vec::new();
        self.utterance_seconds = 0.0;
        self.endpointed_at = None;
    }

    fn utter_s(&self) -> f64 {
        if self.in_speech && !self.utterance.is_empty() {
            self.utterance.len() as f64 / self.config.sample_rate.max(1) as f64
        } else {
            self.utterance_seconds
        }
    }

    fn snapshot(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "state": self.state,
            "threshold": self.config.threshold,
            "sample_rate": self.config.sample_rate,
            "frame_ms": self.config.frame_ms,
            "silence_ms_to_end": self.config.silence_ms_to_end,
            "min_utterance_ms": self.config.min_utterance_ms,
            "pre_roll_ms": self.config.pre_roll_ms,
            "max_utterance_s": self.config.max_utterance_s,
            "utterance_seconds": self.utter_s(),
        })
    }

    fn fire(&mut self, now: f64) -> bool {
        let trim_n = (self.config.sample_rate as f64 * (self.silence_ms / 1000.0)) as usize;
        if trim_n > 0 && trim_n < self.utterance.len() {
            let keep = self.utterance.len() - trim_n;
            self.utterance.truncate(keep);
        }
        self.state = STATE_ENDPOINTED;
        self.in_speech = false;
        self.onset_ms = 0.0;
        self.silence_ms = 0.0;
        self.utterance_seconds = self.utterance.len() as f64 / self.config.sample_rate.max(1) as f64;
        self.endpointed_at = Some(now);
        let event = json!({
            "utterance_seconds": self.utterance_seconds,
            "timestamp": now,
            "state": STATE_ENDPOINTED,
        });
        tracing::info!("VAD endpoint fired (utterance {:.2}s).", self.utterance_seconds);
        for cb in &self.hooks {
            let cb = cb.clone();
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(&event))).is_err() {
                tracing::warn!("VAD utterance hook panicked (ignored).");
            }
        }
        true
    }
}

/// Energy-based utterance endpointing with hangover. Default ON.
pub struct VoiceActivityDetector {
    inner: Mutex<VadInner>,
}

impl Default for VoiceActivityDetector {
    fn default() -> Self {
        Self::new(VadConfig::default(), true)
    }
}

impl VoiceActivityDetector {
    pub fn new(config: VadConfig, enabled: bool) -> Self {
        let mut inner = VadInner {
            config,
            enabled,
            state: if enabled { STATE_LISTENING } else { STATE_IDLE },
            history: VecDeque::new(),
            history_cap: 0,
            onset_ms: 0.0,
            in_speech: false,
            silence_ms: 0.0,
            utterance: Vec::new(),
            utterance_seconds: 0.0,
            endpointed_at: None,
            hooks: Vec::new(),
        };
        inner.history_cap = inner.history_capacity();
        Self { inner: Mutex::new(inner) }
    }

    pub fn enabled(&self) -> bool {
        self.inner.lock().enabled
    }

    pub fn state(&self) -> &'static str {
        self.inner.lock().state
    }

    /// Copy of the live config (Python `detector.config`).
    pub fn config(&self) -> VadConfig {
        self.inner.lock().config.clone()
    }

    pub fn endpointed_at(&self) -> Option<f64> {
        self.inner.lock().endpointed_at
    }

    pub fn utterance_seconds(&self) -> f64 {
        self.inner.lock().utter_s()
    }

    /// Samples currently held in the rolling pre-roll history.
    pub fn history_len(&self) -> usize {
        self.inner.lock().history.len()
    }

    /// Samples currently held in the utterance buffer.
    pub fn utterance_len(&self) -> usize {
        self.inner.lock().utterance.len()
    }

    /// Master toggle. Disabling returns to idle and drops any utterance.
    pub fn set_enabled(&self, enabled: bool) -> Value {
        let mut g = self.inner.lock();
        g.enabled = enabled;
        g.reset();
        g.state = if enabled { STATE_LISTENING } else { STATE_IDLE };
        tracing::info!("VAD auto-endpointing {}.", if enabled { "ENABLED" } else { "DISABLED" });
        g.snapshot()
    }

    pub fn enable(&self) -> Value {
        self.set_enabled(true)
    }

    pub fn disable(&self) -> Value {
        self.set_enabled(false)
    }

    /// Arm endpointing for a new capture session. No-op unless enabled.
    pub fn start_listening(&self) -> Value {
        let mut g = self.inner.lock();
        if !g.enabled {
            return g.snapshot();
        }
        g.reset();
        g.state = STATE_LISTENING;
        g.snapshot()
    }

    pub fn stop_listening(&self) -> Value {
        let mut g = self.inner.lock();
        g.reset();
        g.state = STATE_IDLE;
        g.snapshot()
    }

    /// Clear a latched endpoint and re-arm if still enabled.
    pub fn acknowledge_endpoint(&self) -> Value {
        let mut g = self.inner.lock();
        g.reset();
        g.state = if g.enabled { STATE_LISTENING } else { STATE_IDLE };
        g.snapshot()
    }

    /// Retune (POST /api/vad/enable body). Values are clamped exactly as in
    /// Python: threshold [0.005, 0.9], silence [100, 5000], min utterance
    /// [20, 2000], pre-roll [0, 2000]. Resets any utterance in progress.
    pub fn configure(
        &self,
        threshold: Option<f64>,
        silence_ms_to_end: Option<i64>,
        min_utterance_ms: Option<i64>,
        pre_roll_ms: Option<i64>,
    ) -> Value {
        let mut g = self.inner.lock();
        if let Some(t) = threshold {
            g.config.threshold = t.clamp(0.005, 0.9);
        }
        if let Some(v) = silence_ms_to_end {
            g.config.silence_ms_to_end = v.clamp(100, 5000) as u32;
        }
        if let Some(v) = min_utterance_ms {
            g.config.min_utterance_ms = v.clamp(20, 2000) as u32;
        }
        if let Some(v) = pre_roll_ms {
            g.config.pre_roll_ms = v.clamp(0, 2000) as u32;
        }
        g.history_cap = g.history_capacity();
        g.reset();
        g.snapshot()
    }

    pub fn register_utterance_hook(&self, cb: UtteranceHook) {
        self.inner.lock().hooks.push(cb);
    }

    pub fn clear_utterance_hooks(&self) {
        self.inner.lock().hooks.clear();
    }

    /// Score one frame of mono float samples. Returns true exactly once per
    /// utterance, on the frame where the endpoint fires.
    pub fn process_samples(&self, frame: &[f32]) -> bool {
        let mut g = self.inner.lock();
        if !g.enabled || g.state == STATE_IDLE || g.state == STATE_ENDPOINTED {
            return false;
        }
        if frame.is_empty() {
            return false;
        }
        let ms = g.frame_ms(frame.len());
        g.history.extend(frame.iter().copied());
        let cap = g.history_cap;
        while g.history.len() > cap {
            g.history.pop_front();
        }
        let rms = rms_normalized(frame);
        let is_speech = rms >= g.config.threshold;

        if !g.in_speech {
            if is_speech {
                g.onset_ms += ms;
                if g.onset_ms >= g.config.min_utterance_ms as f64 {
                    g.in_speech = true;
                    g.utterance = g.history.iter().copied().collect();
                    g.silence_ms = 0.0;
                    g.onset_ms = 0.0;
                    g.state = STATE_SPEECH;
                }
            } else {
                g.onset_ms = 0.0;
            }
            return false;
        }

        g.utterance.extend_from_slice(frame);
        if is_speech {
            g.silence_ms = 0.0;
        } else {
            g.silence_ms += ms;
        }
        let utterance_ms = 1000.0 * g.utterance.len() as f64 / g.config.sample_rate.max(1) as f64;
        let max_ms = g.config.max_utterance_s * 1000.0;
        if g.silence_ms >= g.config.silence_ms_to_end as f64 || utterance_ms >= max_ms {
            return g.fire(unix_time());
        }
        false
    }

    /// Score raw 16-bit mono PCM bytes (any length; framed internally).
    pub fn process_pcm_bytes(&self, pcm: &[u8]) -> bool {
        if pcm.is_empty() {
            return false;
        }
        let cfg = self.config();
        let frame_len = 16usize.max((cfg.sample_rate as f64 * cfg.frame_ms as f64 / 1000.0) as usize);
        let floats = pcm_bytes_to_floats(pcm);
        for frame in floats.chunks(frame_len) {
            if frame.len() < frame_len / 2 {
                break;
            }
            if self.process_samples(frame) {
                return true;
            }
        }
        false
    }

    /// Score WAV bytes (44-byte header stripped) or raw PCM bytes.
    pub fn process_wav_bytes(&self, data: &[u8]) -> bool {
        self.process_pcm_bytes(strip_wav_header(data))
    }

    /// The endpointed utterance as 16-bit mono PCM (pre-roll included,
    /// trailing hangover trimmed). Empty until the first endpoint fires.
    pub fn get_utterance_pcm(&self) -> Vec<u8> {
        floats_to_pcm_bytes(&self.inner.lock().utterance)
    }

    /// GET /api/vad/status shape.
    pub fn get_status(&self) -> Value {
        let mut snap = self.inner.lock().snapshot();
        let o = snap.as_object_mut().expect("snapshot is an object");
        o.insert("local_only".into(), Value::Bool(true));
        o.insert("network_egress".into(), json!("0 bytes outbound (VAD path is on-device)"));
        o.insert("browser_api_used".into(), Value::Bool(false));
        snap
    }
}
