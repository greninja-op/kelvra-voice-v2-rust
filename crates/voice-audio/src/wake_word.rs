//! On-device wake-word detection. Port of `src/wake_word.py` (P1-4).
//!
//! Default OFF: the detector never listens without explicit consent
//! (`set_enabled(true)` / POST /api/wake-word/enable). State machine
//! `idle -> listening -> wake-fired` (latched until `acknowledge_wake`).
//! Scoring is pluggable through `KeywordSpotter`; the default is a normalized
//! RMS energy gate. No network I/O anywhere in this module.

use std::collections::BTreeMap;
use std::sync::Arc;

use parking_lot::Mutex;
use serde_json::{json, Map, Value};

use crate::error::{AudioError, AudioResult};
use crate::pcm::{pcm_bytes_to_floats, rms_normalized, strip_wav_header, unix_time};

pub const STATE_IDLE: &str = "idle";
pub const STATE_LISTENING: &str = "listening";
pub const STATE_WAKE_FIRED: &str = "wake-fired";

/// Per-OS engine hook ids (notification-only).
pub const WAKE_ENGINE_IDS: [&str; 3] = ["windows_local", "macos_native", "model_api"];

pub const DEFAULT_WAKE_WORD: &str = "kelvra";
pub const DEFAULT_THRESHOLD: f64 = 0.20;
pub const DEFAULT_SAMPLE_RATE: u32 = 16000;
pub const DEFAULT_FRAME_MS: u32 = 20;
pub const DEFAULT_MIN_TRIGGER_FRAMES: u32 = 6;
pub const DEFAULT_COOLDOWN_S: f64 = 2.0;

/// Tunable wake-word parameters (Python `WakeWordConfig`).
#[derive(Debug, Clone, PartialEq)]
pub struct WakeWordConfig {
    pub wake_word: String,
    pub threshold: f64,
    pub sample_rate: u32,
    pub frame_ms: u32,
    pub min_trigger_frames: u32,
    pub cooldown_s: f64,
}

impl Default for WakeWordConfig {
    fn default() -> Self {
        Self {
            wake_word: DEFAULT_WAKE_WORD.to_string(),
            threshold: DEFAULT_THRESHOLD,
            sample_rate: DEFAULT_SAMPLE_RATE,
            frame_ms: DEFAULT_FRAME_MS,
            min_trigger_frames: DEFAULT_MIN_TRIGGER_FRAMES,
            cooldown_s: DEFAULT_COOLDOWN_S,
        }
    }
}

impl WakeWordConfig {
    /// What server.py builds: label, threshold and sample rate from config.
    pub fn from_config(cfg: &voice_config::Config) -> Self {
        Self {
            wake_word: cfg.wake_word_label.clone(),
            threshold: cfg.wake_word_threshold,
            sample_rate: cfg.wake_word_sample_rate,
            ..Self::default()
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "wake_word": self.wake_word,
            "threshold": self.threshold,
            "sample_rate": self.sample_rate,
            "frame_ms": self.frame_ms,
            "min_trigger_frames": self.min_trigger_frames,
            "cooldown_s": self.cooldown_s,
        })
    }
}

/// Pluggable keyword-spotter slot. Scores one frame of mono samples with a
/// confidence in [0, 1]. Implementations must stay local-only.
pub trait KeywordSpotter: Send + Sync {
    /// Reported as `spotter` in status (Python used the class name).
    fn name(&self) -> &str;
    /// An error is logged and treated as "no fire" for that frame.
    fn score_frame(&self, samples: &[f32]) -> anyhow::Result<f64>;
}

/// Default spotter: normalized RMS energy, clipped to [0, 1].
#[derive(Debug, Default, Clone)]
pub struct EnergyKeywordSpotter;

impl KeywordSpotter for EnergyKeywordSpotter {
    fn name(&self) -> &str {
        "EnergyKeywordSpotter"
    }

    fn score_frame(&self, samples: &[f32]) -> anyhow::Result<f64> {
        Ok(rms_normalized(samples).clamp(0.0, 1.0))
    }
}

/// Enrolled-template matcher with energy fallback. Without a template it
/// scores exactly like `EnergyKeywordSpotter`.
#[derive(Debug, Clone)]
pub struct TemplateKeywordSpotter {
    pub correlation_weight: f64,
    template: Option<Vec<f64>>,
}

impl Default for TemplateKeywordSpotter {
    fn default() -> Self {
        Self::new(0.7)
    }
}

impl TemplateKeywordSpotter {
    pub fn new(correlation_weight: f64) -> Self {
        Self { correlation_weight: correlation_weight.clamp(0.0, 1.0), template: None }
    }

    pub fn has_template(&self) -> bool {
        self.template.as_ref().map(|t| !t.is_empty()).unwrap_or(false)
    }

    /// Register a short template burst (>= 16 samples), normalized to unit
    /// energy so correlation is gain-invariant.
    pub fn register_template(&mut self, samples: &[f32]) -> AudioResult<()> {
        let tmpl: Vec<f64> = samples.iter().map(|&s| (s as f64).clamp(-1.0, 1.0)).collect();
        if tmpl.len() < 16 {
            return Err(AudioError::invalid("Template too short: need >= 16 samples."));
        }
        let mut energy = tmpl.iter().map(|s| s * s).sum::<f64>().sqrt();
        if energy == 0.0 {
            energy = 1.0;
        }
        self.template = Some(tmpl.into_iter().map(|s| s / energy).collect());
        Ok(())
    }

    pub fn clear_template(&mut self) {
        self.template = None;
    }
}

impl KeywordSpotter for TemplateKeywordSpotter {
    fn name(&self) -> &str {
        "TemplateKeywordSpotter"
    }

    fn score_frame(&self, samples: &[f32]) -> anyhow::Result<f64> {
        let energy_score = rms_normalized(samples).clamp(0.0, 1.0);
        let tmpl = match (&self.template, samples.is_empty()) {
            (Some(t), false) if !t.is_empty() => t,
            _ => return Ok(energy_score),
        };
        let norm = samples.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>().sqrt();
        if norm <= 1e-9 {
            return Ok(0.0);
        }
        let unit: Vec<f64> = samples.iter().map(|&s| s as f64 / norm).collect();
        let mut best = 0.0f64;
        let max_offset = unit.len().saturating_sub(tmpl.len());
        let step = (max_offset / 8 + 1).max(1);
        let mut off = 0usize;
        while off <= max_offset {
            if off + tmpl.len() > unit.len() {
                break;
            }
            let corr: f64 = unit[off..off + tmpl.len()].iter().zip(tmpl.iter()).map(|(a, b)| a * b).sum();
            if corr > best {
                best = corr;
            }
            off += step;
        }
        let best = best.clamp(0.0, 1.0);
        let w = self.correlation_weight;
        Ok((w * best + (1.0 - w) * energy_score).clamp(0.0, 1.0))
    }
}

/// Wake-event callback. Receives `{"wake_word", "timestamp", "state",
/// "spotter", "engine_id"}`. Runs while the detector lock is held: it must
/// not call back into the detector and must not do network I/O.
pub type WakeHook = Arc<dyn Fn(&Value) + Send + Sync>;

struct WakeInner {
    config: WakeWordConfig,
    spotter: Box<dyn KeywordSpotter>,
    enabled: bool,
    state: &'static str,
    consecutive: u32,
    last_wake_at: Option<f64>,
    last_fire_time: f64,
    hooks: BTreeMap<&'static str, Vec<WakeHook>>,
}

impl WakeInner {
    fn snapshot(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "state": self.state,
            "wake_word": self.config.wake_word,
            "threshold": self.config.threshold,
            "sample_rate": self.config.sample_rate,
            "spotter": self.spotter.name(),
            "last_wake_at": self.last_wake_at,
        })
    }

    fn fire(&mut self, now: f64) -> bool {
        self.state = STATE_WAKE_FIRED;
        self.last_wake_at = Some(now);
        self.last_fire_time = now;
        self.consecutive = 0;
        let spotter = self.spotter.name().to_string();
        tracing::info!("Wake word '{}' fired (spotter={}).", self.config.wake_word, spotter);
        for eid in WAKE_ENGINE_IDS {
            for cb in self.hooks.get(eid).into_iter().flatten() {
                let event = json!({
                    "wake_word": self.config.wake_word,
                    "timestamp": now,
                    "state": STATE_WAKE_FIRED,
                    "spotter": spotter,
                    "engine_id": eid,
                });
                let cb = cb.clone();
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(&event))).is_err() {
                    tracing::warn!("Wake engine hook '{}' panicked (ignored).", eid);
                }
            }
        }
        true
    }
}

/// On-device hotword detector. Default OFF.
pub struct WakeWordDetector {
    inner: Mutex<WakeInner>,
}

impl Default for WakeWordDetector {
    fn default() -> Self {
        Self::new(WakeWordConfig::default(), None, false)
    }
}

impl WakeWordDetector {
    /// Note: like Python, the initial state is `idle` even when `enabled` is
    /// true; arming happens on `set_enabled` / `start_listening`.
    pub fn new(config: WakeWordConfig, spotter: Option<Box<dyn KeywordSpotter>>, enabled: bool) -> Self {
        let mut hooks = BTreeMap::new();
        for eid in WAKE_ENGINE_IDS {
            hooks.insert(eid, Vec::new());
        }
        Self {
            inner: Mutex::new(WakeInner {
                config,
                spotter: spotter.unwrap_or_else(|| Box::new(EnergyKeywordSpotter)),
                enabled,
                state: STATE_IDLE,
                consecutive: 0,
                last_wake_at: None,
                last_fire_time: 0.0,
                hooks,
            }),
        }
    }

    /// The server instance: config from `KELVRA_WAKE_*`, enabled per
    /// `KELVRA_WAKE_ENABLED` (default false).
    pub fn from_config(cfg: &voice_config::Config) -> Self {
        Self::new(WakeWordConfig::from_config(cfg), None, cfg.wake_word_enabled)
    }

    pub fn enabled(&self) -> bool {
        self.inner.lock().enabled
    }

    pub fn state(&self) -> &'static str {
        self.inner.lock().state
    }

    pub fn config(&self) -> WakeWordConfig {
        self.inner.lock().config.clone()
    }

    pub fn last_wake_at(&self) -> Option<f64> {
        self.inner.lock().last_wake_at
    }

    pub fn set_spotter(&self, spotter: Box<dyn KeywordSpotter>) {
        self.inner.lock().spotter = spotter;
    }

    pub fn spotter_name(&self) -> String {
        self.inner.lock().spotter.name().to_string()
    }

    /// Explicit user consent toggle. Enabling arms the listener.
    pub fn set_enabled(&self, enabled: bool) -> Value {
        let mut g = self.inner.lock();
        g.enabled = enabled;
        g.consecutive = 0;
        g.state = if enabled { STATE_LISTENING } else { STATE_IDLE };
        tracing::info!(
            "Wake-word detector {} (wake word '{}').",
            if enabled { "ENABLED" } else { "DISABLED" },
            g.config.wake_word
        );
        g.snapshot()
    }

    pub fn enable(&self) -> Value {
        self.set_enabled(true)
    }

    pub fn disable(&self) -> Value {
        self.set_enabled(false)
    }

    /// Arm frame scoring. No-op unless explicitly enabled first.
    pub fn start_listening(&self) -> Value {
        let mut g = self.inner.lock();
        if !g.enabled {
            return g.snapshot();
        }
        g.state = STATE_LISTENING;
        g.consecutive = 0;
        g.snapshot()
    }

    pub fn stop_listening(&self) -> Value {
        let mut g = self.inner.lock();
        g.state = STATE_IDLE;
        g.consecutive = 0;
        g.snapshot()
    }

    /// Clear the latched wake-fired state and re-arm if still enabled.
    pub fn acknowledge_wake(&self) -> Value {
        let mut g = self.inner.lock();
        g.consecutive = 0;
        g.state = if g.enabled { STATE_LISTENING } else { STATE_IDLE };
        g.snapshot()
    }

    /// Wake word: trimmed, first 32 chars, ignored when blank. Threshold
    /// clamped to [0.01, 0.99].
    pub fn configure(&self, wake_word: Option<&str>, threshold: Option<f64>) -> Value {
        let mut g = self.inner.lock();
        if let Some(w) = wake_word {
            let t = w.trim();
            if !t.is_empty() {
                g.config.wake_word = t.chars().take(32).collect();
            }
        }
        if let Some(th) = threshold {
            g.config.threshold = th.clamp(0.01, 0.99);
        }
        g.consecutive = 0;
        g.snapshot()
    }

    /// Allowed ids: `windows_local` | `macos_native` | `model_api`.
    pub fn register_engine_hook(&self, engine_id: &str, cb: WakeHook) -> AudioResult<()> {
        let eid = WAKE_ENGINE_IDS
            .iter()
            .find(|e| **e == engine_id)
            .ok_or_else(|| {
                AudioError::invalid(format!(
                    "Unknown engine id '{engine_id}'. Expected one of {:?}.",
                    WAKE_ENGINE_IDS
                ))
            })?;
        self.inner.lock().hooks.entry(eid).or_default().push(cb);
        Ok(())
    }

    pub fn clear_engine_hooks(&self, engine_id: Option<&str>) -> AudioResult<()> {
        let mut g = self.inner.lock();
        match engine_id {
            None => {
                for v in g.hooks.values_mut() {
                    v.clear();
                }
                Ok(())
            }
            Some(id) => match WAKE_ENGINE_IDS.iter().find(|e| **e == id) {
                Some(eid) => {
                    g.hooks.entry(eid).or_default().clear();
                    Ok(())
                }
                None => Err(AudioError::invalid(format!("Unknown engine id '{id}'."))),
            },
        }
    }

    /// Score one frame. Returns true on wake fire.
    pub fn process_samples(&self, samples: &[f32]) -> bool {
        let mut g = self.inner.lock();
        if !g.enabled || g.state != STATE_LISTENING {
            return false;
        }
        let score = match g.spotter.score_frame(samples) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("Wake spotter error (ignored): {}", e);
                return false;
            }
        };
        if score >= g.config.threshold {
            g.consecutive += 1;
        } else {
            g.consecutive = 0;
        }
        if g.consecutive >= g.config.min_trigger_frames {
            let now = unix_time();
            if now - g.last_fire_time >= g.config.cooldown_s {
                return g.fire(now);
            }
            g.consecutive = 0;
        }
        false
    }

    /// Score raw 16-bit mono PCM bytes (framed internally).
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

    pub fn process_wav_bytes(&self, data: &[u8]) -> bool {
        self.process_pcm_bytes(strip_wav_header(data))
    }

    /// GET /api/wake-word/status shape.
    pub fn get_status(&self) -> Value {
        let g = self.inner.lock();
        let mut snap = g.snapshot();
        let mut hooks = Map::new();
        for eid in WAKE_ENGINE_IDS {
            hooks.insert(eid.to_string(), json!(g.hooks.get(eid).map(|v| v.len()).unwrap_or(0)));
        }
        let o = snap.as_object_mut().expect("snapshot is an object");
        o.insert("engine_hooks".into(), Value::Object(hooks));
        o.insert("local_only".into(), Value::Bool(true));
        o.insert("network_egress".into(), json!("0 bytes outbound (wake path is on-device)"));
        o.insert("browser_api_used".into(), Value::Bool(false));
        snap
    }
}

/// False-accept measurement harness: each chunk goes to a fresh, enabled
/// detector. Reports the rate; asserts nothing itself.
pub fn measure_false_accept_rate<F: Fn() -> WakeWordDetector>(
    detector_factory: F,
    non_keyword_chunks: &[Vec<u8>],
    keyword_chunks: &[Vec<u8>],
) -> Value {
    let run = |chunks: &[Vec<u8>]| {
        chunks
            .iter()
            .filter(|c| {
                let det = detector_factory();
                det.set_enabled(true);
                det.process_pcm_bytes(c)
            })
            .count()
    };
    let false_fires = run(non_keyword_chunks);
    let true_fires = run(keyword_chunks);
    let n_neg = non_keyword_chunks.len();
    let n_pos = keyword_chunks.len();
    json!({
        "non_keyword_trials": n_neg,
        "keyword_trials": n_pos,
        "false_accepts": false_fires,
        "true_accepts": true_fires,
        "false_accept_rate": if n_neg > 0 { false_fires as f64 / n_neg as f64 } else { 0.0 },
        "true_accept_rate": if n_pos > 0 { true_fires as f64 / n_pos as f64 } else { 0.0 },
    })
}
