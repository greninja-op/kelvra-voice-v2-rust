//! Audio device management. Port of `src/audio_devices.py` (P2-11).
//!
//! - Enumeration through `cpal` (Python probed sounddevice, then pyaudio).
//!   No backend or no devices gives honest-empty lists, never an error and
//!   never a panic. Device ids are `cpal:<index>` over `host.devices()`; any
//!   other non-empty id (for example a HUD-seen browser deviceId) can still be
//!   selected and is persisted verbatim.
//! - Selection and per-device gain persisted in `data/audio_devices.json`
//!   with the Python format: `{"version": 1, "selected": {"input", "output"},
//!   "gains": {device_id: gain}}`, indent 2, unknown keys preserved.
//! - Gain: linear multiplier in [0.0, 4.0] with an int16 clipping guard.
//! - Noise floor: RMS energy-gate helper that suggests a VAD threshold. Not
//!   noise suppression.
//! - Echo cancellation: documented boundary only, none is built.

use std::path::{Path, PathBuf};

use parking_lot::Mutex;
use serde::ser::{SerializeMap, Serializer};
use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::error::{AudioError, AudioResult};
use crate::pcm::{round_to, strip_wav_header};

pub const GAIN_MIN: f64 = voice_config::config::AUDIO_GAIN_MIN;
pub const GAIN_MAX: f64 = voice_config::config::AUDIO_GAIN_MAX;
pub const DEFAULT_GAIN: f64 = 1.0;
pub const SELECTED_DEFAULT: &str = "default";
pub const KIND_INPUT: &str = "input";
pub const KIND_OUTPUT: &str = "output";
/// `source` value when devices were enumerated through cpal.
pub const SOURCE_CPAL: &str = "cpal";
/// `source` value when no backend answered.
pub const SOURCE_NONE: &str = "none";

/// Python float repr for whole numbers ("4.0", not "4").
fn py_float(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e16 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

/// Normalize a kind (input/audioinput/mic/microphone, output/audiooutput/speaker).
pub fn normalize_kind(kind: &str) -> AudioResult<&'static str> {
    match kind.trim().to_lowercase().as_str() {
        "input" | "audioinput" | "mic" | "microphone" => Ok(KIND_INPUT),
        "output" | "audiooutput" | "speaker" => Ok(KIND_OUTPUT),
        _ => Err(AudioError::invalid(format!(
            "Unknown device kind '{kind}'. Expected 'input' or 'output'."
        ))),
    }
}

/// Validate a device id: trimmed, non-empty, at most 512 chars.
pub fn normalize_device_id(device_id: &str) -> AudioResult<String> {
    let dev = device_id.trim();
    if dev.is_empty() {
        return Err(AudioError::invalid("device_id must be a non-empty string (or 'default')."));
    }
    if dev.chars().count() > 512 {
        return Err(AudioError::invalid("device_id too long (max 512 chars)."));
    }
    Ok(dev.to_string())
}

/// JSON-body variant: anything that is not a string is rejected.
pub fn normalize_device_id_value(device_id: &Value) -> AudioResult<String> {
    match device_id.as_str() {
        Some(s) => normalize_device_id(s),
        None => Err(AudioError::invalid("device_id must be a string.")),
    }
}

/// Gain in [GAIN_MIN, GAIN_MAX]; NaN rejected.
pub fn validate_gain(gain: f64) -> AudioResult<f64> {
    if gain.is_nan() {
        return Err(AudioError::invalid(format!(
            "gain must be a number in [{}, {}].",
            py_float(GAIN_MIN),
            py_float(GAIN_MAX)
        )));
    }
    if !(GAIN_MIN..=GAIN_MAX).contains(&gain) {
        return Err(AudioError::invalid(format!(
            "gain {} out of range [{}, {}].",
            py_float(gain),
            py_float(GAIN_MIN),
            py_float(GAIN_MAX)
        )));
    }
    Ok(gain)
}

/// JSON-body variant mirroring Python `float(gain)`: numbers, numeric
/// strings and booleans convert; null, objects and other strings fail.
pub fn validate_gain_value(gain: &Value) -> AudioResult<f64> {
    let bad = || {
        AudioError::invalid(format!(
            "gain must be a number in [{}, {}].",
            py_float(GAIN_MIN),
            py_float(GAIN_MAX)
        ))
    };
    let g = match gain {
        Value::Number(n) => n.as_f64().ok_or_else(bad)?,
        Value::Bool(b) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        Value::String(s) => s.trim().parse::<f64>().map_err(|_| bad())?,
        _ => return Err(bad()),
    };
    validate_gain(g)
}

/// Apply a linear gain to 16-bit mono PCM with an int16 clipping guard
/// (clamp, never wrap). Unity returns the input unchanged (bit-identical,
/// odd byte included); 0.0 returns zeros; otherwise an odd trailing byte is
/// dropped. Rounding is ties-to-even like Python `round()`.
pub fn apply_input_gain(pcm: &[u8], gain: f64) -> AudioResult<Vec<u8>> {
    let g = validate_gain(gain)?;
    if pcm.is_empty() {
        return Ok(Vec::new());
    }
    if g == 1.0 {
        return Ok(pcm.to_vec());
    }
    let n = pcm.len() / 2;
    if n == 0 {
        return Ok(Vec::new());
    }
    if g == 0.0 {
        return Ok(vec![0u8; n * 2]);
    }
    let mut out = Vec::with_capacity(n * 2);
    for c in pcm.chunks_exact(2) {
        let s = i16::from_le_bytes([c[0], c[1]]) as f64;
        let v = (s * g).round_ties_even().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// RMS floor of a calibration clip plus a suggested VAD threshold:
/// `clamp(floor * 3 + 0.02, 0.02, 0.50)`. A 44-byte WAV header is stripped.
/// `current_vad_threshold = None` reports the VAD module default (0.08).
pub fn measure_noise_floor(pcm: &[u8], sample_rate: u32, current_vad_threshold: Option<f64>) -> Value {
    let raw = strip_wav_header(pcm);
    let n = raw.len() / 2;
    let (floor, peak) = if n == 0 {
        (0.0, 0.0)
    } else {
        let mut peak = 0.0f64;
        let mut sum_sq = 0.0f64;
        for c in raw.chunks_exact(2) {
            let f = i16::from_le_bytes([c[0], c[1]]) as f64 / 32768.0;
            peak = peak.max(f.abs());
            sum_sq += f * f;
        }
        ((sum_sq / n as f64).sqrt(), peak)
    };
    let suggested = (floor * 3.0 + 0.02).clamp(0.02, 0.50);
    json!({
        "rms": round_to(floor, 6),
        "peak": round_to(peak, 6),
        "suggested_vad_threshold": round_to(suggested, 4),
        "current_vad_threshold": current_vad_threshold.unwrap_or(crate::vad::DEFAULT_THRESHOLD),
        "samples": n,
        "sample_rate": if sample_rate == 0 { 16000 } else { sample_rate },
        "local_only": true,
        "method": "rms-energy-gate",
        "note": "Energy-gate helper only: places the VAD speech/silence boundary above the measured floor. Not suppression - RNNoise-class suppression is explicitly out of scope (no new native deps).",
    })
}

fn honest_empty(reason: &str) -> Value {
    json!({
        "inputs": [],
        "outputs": [],
        "source": SOURCE_NONE,
        "note": format!(
            "No audio backend answered ({reason}), so this is honestly empty. Select any HUD-seen deviceId anyway (persisted verbatim); physical routing happens in HUD getUserMedia."
        ),
    })
}

fn enumerate_cpal() -> anyhow::Result<Value> {
    use cpal::traits::{DeviceTrait, HostTrait};
    let host = cpal::default_host();
    let host_name = host.id().name().to_string();
    let default_in = host.default_input_device().and_then(|d| d.name().ok());
    let default_out = host.default_output_device().and_then(|d| d.name().ok());
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for (idx, d) in host.devices()?.enumerate() {
        let name = d.name().unwrap_or_else(|_| format!("Device {idx}"));
        let max_in = d
            .supported_input_configs()
            .map(|it| it.map(|c| c.channels()).max().unwrap_or(0))
            .unwrap_or(0);
        let max_out = d
            .supported_output_configs()
            .map(|it| it.map(|c| c.channels()).max().unwrap_or(0))
            .unwrap_or(0);
        if max_in > 0 {
            let sr = d.default_input_config().ok().map(|c| c.sample_rate().0 as f64);
            inputs.push(json!({
                "device_id": format!("cpal:{idx}"),
                "label": name,
                "kind": "audioinput",
                "sample_rate": sr,
                "channels": max_in,
                "is_default": default_in.as_deref() == Some(name.as_str()),
                "source": SOURCE_CPAL,
            }));
        }
        if max_out > 0 {
            let sr = d.default_output_config().ok().map(|c| c.sample_rate().0 as f64);
            outputs.push(json!({
                "device_id": format!("cpal:{idx}"),
                "label": name,
                "kind": "audiooutput",
                "sample_rate": sr,
                "channels": max_out,
                "is_default": default_out.as_deref() == Some(name.as_str()),
                "source": SOURCE_CPAL,
            }));
        }
    }
    let note = format!(
        "Enumerated via cpal ({host_name}): {} in / {} out.",
        inputs.len(),
        outputs.len()
    );
    Ok(json!({"inputs": inputs, "outputs": outputs, "source": SOURCE_CPAL, "note": note}))
}

/// `{"inputs", "outputs", "source": "cpal"|"none", "note"}`. Each device is
/// `{device_id, label, kind, sample_rate|null, channels, is_default, source}`.
/// Never panics; backend failure gives honest-empty lists.
pub fn enumerate_devices() -> Value {
    match std::panic::catch_unwind(enumerate_cpal) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            tracing::debug!("cpal enumeration failed (honest-empty): {}", e);
            honest_empty(&e.to_string())
        }
        Err(_) => honest_empty("audio backend panicked during enumeration"),
    }
}

/// Resolve a stored input device id to a cpal device: `default` is the
/// system default input, `cpal:<n>` the n-th host device, anything else is
/// matched against device names.
pub fn find_input_device(device_id: &str) -> AudioResult<cpal::Device> {
    use cpal::traits::{DeviceTrait, HostTrait};
    let find = || -> AudioResult<cpal::Device> {
        let host = cpal::default_host();
        let id = device_id.trim();
        if id.is_empty() || id == SELECTED_DEFAULT {
            return host
                .default_input_device()
                .ok_or_else(|| AudioError::device("No default input device is available (no microphone, or access denied)."));
        }
        let has_input = |d: &cpal::Device| {
            d.supported_input_configs().map(|mut it| it.next().is_some()).unwrap_or(false)
        };
        if let Some(n) = id.strip_prefix("cpal:").and_then(|s| s.parse::<usize>().ok()) {
            let dev = host
                .devices()
                .map_err(|e| AudioError::device(format!("Could not list audio devices: {e}")))?
                .nth(n);
            return match dev {
                Some(d) if has_input(&d) => Ok(d),
                Some(_) => Err(AudioError::device(format!("Device '{id}' has no input channels."))),
                None => Err(AudioError::device(format!("Input device '{id}' not found."))),
            };
        }
        let devices = host
            .input_devices()
            .map_err(|e| AudioError::device(format!("Could not list input devices: {e}")))?;
        for d in devices {
            if d.name().map(|n| n == id).unwrap_or(false) {
                return Ok(d);
            }
        }
        Err(AudioError::device(format!("Input device '{id}' not found.")))
    };
    match std::panic::catch_unwind(find) {
        Ok(r) => r,
        Err(_) => Err(AudioError::device("Audio backend panicked while opening the device.")),
    }
}

/// Documented echo-cancellation boundary (none is built).
pub fn echo_cancellation_info() -> Value {
    json!({
        "server_side": false,
        "hud_echo_cancellation_constraint": false,
        "note": "No server-side acoustic echo cancellation. Barge-in stops TTS rendering cooperatively (P1-5) but does not cancel acoustic echo. HUD getUserMedia does not request the echoCancellation constraint today (browser default applies, not controlled here). Keep speakers low / use a headset for talkback.",
    })
}

/// Documented noise-suppression boundary (energy gate only).
pub fn noise_suppression_info() -> Value {
    json!({
        "available": false,
        "method": "energy-gate only (per-device gain + VAD threshold)",
        "rnnoise": "explicitly out of scope (no new native deps)",
        "helper": "POST raw 16-bit mono PCM to /api/audio/noise-floor for a suggested VAD threshold",
        "note": "Gain + threshold placement keep quiet-room hiss below the speech gate; they do not remove noise from speech itself.",
    })
}

#[derive(Debug, Clone)]
struct DeviceState {
    version: Value,
    selected_input: String,
    selected_output: String,
    selected_extra: Map<String, Value>,
    /// Insertion-ordered like the Python dict.
    gains: Vec<(String, f64)>,
    extra: Map<String, Value>,
}

impl DeviceState {
    fn defaults(default_gain: f64) -> Self {
        Self {
            version: json!(1),
            selected_input: SELECTED_DEFAULT.into(),
            selected_output: SELECTED_DEFAULT.into(),
            selected_extra: Map::new(),
            gains: vec![(SELECTED_DEFAULT.into(), default_gain)],
            extra: Map::new(),
        }
    }

    fn gain(&self, dev: &str) -> Option<f64> {
        self.gains.iter().find(|(k, _)| k == dev).map(|(_, g)| *g)
    }

    fn set_gain(&mut self, dev: &str, g: f64) {
        match self.gains.iter_mut().find(|(k, _)| k == dev) {
            Some(e) => e.1 = g,
            None => self.gains.push((dev.to_string(), g)),
        }
    }

    fn selected(&self, kind: &str) -> &str {
        if kind == KIND_OUTPUT {
            &self.selected_output
        } else {
            &self.selected_input
        }
    }

    fn set_selected(&mut self, kind: &str, dev: String) {
        if kind == KIND_OUTPUT {
            self.selected_output = dev;
        } else {
            self.selected_input = dev;
        }
    }

    fn selected_json(&self) -> Value {
        let mut m = self.selected_extra.clone();
        m.insert(KIND_INPUT.into(), json!(self.selected_input));
        m.insert(KIND_OUTPUT.into(), json!(self.selected_output));
        Value::Object(m)
    }
}

struct GainsOut<'a>(&'a [(String, f64)]);

impl Serialize for GainsOut<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut m = s.serialize_map(Some(self.0.len()))?;
        for (k, v) in self.0 {
            m.serialize_entry(k, v)?;
        }
        m.end()
    }
}

#[derive(Serialize)]
struct SelectedOut<'a> {
    input: &'a str,
    output: &'a str,
    #[serde(flatten)]
    extra: &'a Map<String, Value>,
}

#[derive(Serialize)]
struct FileOut<'a> {
    version: &'a Value,
    selected: SelectedOut<'a>,
    gains: GainsOut<'a>,
    #[serde(flatten)]
    extra: &'a Map<String, Value>,
}

/// Server-side device selection + per-device gain store.
pub struct AudioDeviceManager {
    json_path: PathBuf,
    default_gain: f64,
    state: Mutex<DeviceState>,
}

impl AudioDeviceManager {
    /// An out-of-range `default_gain` falls back to 1.0.
    pub fn new(json_path: impl Into<PathBuf>, default_gain: f64) -> Self {
        let default_gain = validate_gain(default_gain).unwrap_or(DEFAULT_GAIN);
        let json_path = json_path.into();
        let state = Self::load(&json_path, default_gain);
        Self { json_path, default_gain, state: Mutex::new(state) }
    }

    /// Server instance: `paths.audio_devices_file`, `audio_gain_default`.
    pub fn from_config(cfg: &voice_config::Config) -> Self {
        Self::new(cfg.paths.audio_devices_file.clone(), cfg.audio_gain_default)
    }

    pub fn json_path(&self) -> &Path {
        &self.json_path
    }

    fn load(path: &Path, default_gain: f64) -> DeviceState {
        let defaults = DeviceState::defaults(default_gain);
        if !path.exists() {
            Self::save_to(path, &defaults);
            return defaults;
        }
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!("Could not load audio devices config, using defaults: {}", e);
                return defaults;
            }
        };
        let mut data = match serde_json::from_str::<Value>(&text) {
            Ok(Value::Object(m)) => m,
            Ok(_) => return defaults,
            Err(e) => {
                tracing::warn!("Could not load audio devices config, using defaults: {}", e);
                return defaults;
            }
        };
        let mut st = defaults.clone();
        if let Some(v) = data.remove("version") {
            st.version = v;
        }
        if let Some(Value::Object(mut sel)) = data.remove("selected") {
            let pick = |v: Option<Value>| match v {
                None => SELECTED_DEFAULT.to_string(),
                Some(v) => normalize_device_id_value(&v).unwrap_or_else(|_| SELECTED_DEFAULT.to_string()),
            };
            st.selected_input = pick(sel.remove(KIND_INPUT));
            st.selected_output = pick(sel.remove(KIND_OUTPUT));
            st.selected_extra = sel;
        }
        if let Some(Value::Object(gains)) = data.remove("gains") {
            let mut clean: Vec<(String, f64)> = Vec::new();
            for (dev, g) in gains {
                if let (Ok(d), Ok(g)) = (normalize_device_id(&dev), validate_gain_value(&g)) {
                    match clean.iter_mut().find(|(k, _)| *k == d) {
                        Some(e) => e.1 = g,
                        None => clean.push((d, g)),
                    }
                }
            }
            if !clean.iter().any(|(k, _)| k == SELECTED_DEFAULT) {
                clean.push((SELECTED_DEFAULT.into(), default_gain));
            }
            st.gains = clean;
        }
        st.extra = data;
        st
    }

    fn save_to(path: &Path, st: &DeviceState) {
        let out = FileOut {
            version: &st.version,
            selected: SelectedOut {
                input: &st.selected_input,
                output: &st.selected_output,
                extra: &st.selected_extra,
            },
            gains: GainsOut(&st.gains),
            extra: &st.extra,
        };
        let res = (|| -> anyhow::Result<()> {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(path, serde_json::to_string_pretty(&out)?)?;
            Ok(())
        })();
        if let Err(e) = res {
            tracing::warn!("Could not save audio devices config: {}", e);
        }
    }

    /// Re-read the file.
    pub fn reload(&self) {
        *self.state.lock() = Self::load(&self.json_path, self.default_gain);
    }

    pub fn selected_input(&self) -> String {
        self.state.lock().selected_input.clone()
    }

    pub fn selected_output(&self) -> String {
        self.state.lock().selected_output.clone()
    }

    pub fn get_selected(&self, kind: &str) -> AudioResult<String> {
        let k = normalize_kind(kind)?;
        Ok(self.state.lock().selected(k).to_string())
    }

    /// POST /api/audio/device/select. Any non-empty id is stored verbatim.
    /// Returns `{success, kind, device_id, selected}`.
    pub fn select(&self, kind: &str, device_id: &str) -> AudioResult<Value> {
        let k = normalize_kind(kind)?;
        let dev = normalize_device_id(device_id)?;
        let mut st = self.state.lock();
        st.set_selected(k, dev.clone());
        if st.gain(&dev).is_none() {
            let g = self.default_gain;
            st.set_gain(&dev, g);
        }
        Self::save_to(&self.json_path, &st);
        Ok(json!({"success": true, "kind": k, "device_id": dev, "selected": st.selected_json()}))
    }

    /// Stored gain for a device, else the default gain.
    pub fn get_gain(&self, device_id: &str) -> AudioResult<f64> {
        let dev = normalize_device_id(device_id)?;
        Ok(self.state.lock().gain(&dev).unwrap_or(self.default_gain))
    }

    /// POST /api/audio/device/gain. `device_id = None` targets the current
    /// input device. Returns `{success, device_id, gain}`.
    pub fn set_gain(&self, gain: f64, device_id: Option<&str>) -> AudioResult<Value> {
        let g = validate_gain(gain)?;
        let mut st = self.state.lock();
        let dev = match device_id {
            None => st.selected_input.clone(),
            Some(d) => normalize_device_id(d)?,
        };
        st.set_gain(&dev, g);
        Self::save_to(&self.json_path, &st);
        Ok(json!({"success": true, "device_id": dev, "gain": g}))
    }

    /// GET /api/audio/status shape (before the server adds `capture`,
    /// `vad_threshold`, `devices_source`).
    pub fn get_status(&self) -> Value {
        let st = self.state.lock();
        let mut gains = Map::new();
        for (k, v) in &st.gains {
            gains.insert(k.clone(), json!(v));
        }
        let input_gain = st.gain(&st.selected_input).unwrap_or(self.default_gain);
        json!({
            "selected": {KIND_INPUT: st.selected_input, KIND_OUTPUT: st.selected_output},
            "selected_input": st.selected_input,
            "selected_output": st.selected_output,
            "gains": gains,
            "input_gain": input_gain,
            "gain_range": {"min": GAIN_MIN, "max": GAIN_MAX, "default": DEFAULT_GAIN},
            "local_only": true,
            "network_egress": "0 bytes outbound (device path is on-device)",
            "browser_api_used": false,
            "echo_cancellation": echo_cancellation_info(),
            "noise_suppression": noise_suppression_info(),
        })
    }

    /// Phase 60: `{input_devices, output_devices, selected_input, selected_output, source}`.
    pub fn list_devices(&self) -> Value {
        let en = enumerate_devices();
        json!({
            "input_devices": en.get("inputs").cloned().unwrap_or_else(|| json!([])),
            "output_devices": en.get("outputs").cloned().unwrap_or_else(|| json!([])),
            "selected_input": self.selected_input(),
            "selected_output": self.selected_output(),
            "source": en.get("source").cloned().unwrap_or_else(|| json!("honest-empty")),
        })
    }

    /// Select plus optional gain. Adds `selected_input` / `selected_output`.
    pub fn select_device(&self, kind: &str, device_id: &str, gain: Option<f64>) -> AudioResult<Value> {
        // Python selects first, then validates the gain (the selection stays
        // persisted even when the gain is rejected).
        let mut res = self.select(kind, device_id)?;
        if let Some(g) = gain {
            self.set_gain(g, Some(device_id))?;
        }
        let o = res.as_object_mut().expect("object");
        o.insert("selected_input".into(), json!(self.selected_input()));
        o.insert("selected_output".into(), json!(self.selected_output()));
        Ok(res)
    }

    pub fn get_device_gain(&self, device_id: &str) -> AudioResult<f64> {
        self.get_gain(device_id)
    }

    /// Device unplugged: any route pointing at it falls back to `default`.
    pub fn handle_device_disconnected(&self, device_id: &str) -> AudioResult<Value> {
        let dev = normalize_device_id(device_id)?;
        let mut st = self.state.lock();
        let mut changed = false;
        if st.selected_input == dev {
            st.selected_input = SELECTED_DEFAULT.into();
            changed = true;
        }
        if st.selected_output == dev {
            st.selected_output = SELECTED_DEFAULT.into();
            changed = true;
        }
        if changed {
            Self::save_to(&self.json_path, &st);
        }
        Ok(json!({
            "disconnected": true,
            "device_id": dev,
            "fallback_to_default": true,
            "selected_input": st.selected_input,
            "selected_output": st.selected_output,
        }))
    }

    /// Device re-attached: restore it as the active route for `kind`.
    pub fn handle_device_reconnected(&self, device_id: &str, kind: &str) -> AudioResult<Value> {
        let dev = normalize_device_id(device_id)?;
        let k = normalize_kind(kind)?;
        let mut st = self.state.lock();
        st.set_selected(k, dev.clone());
        Self::save_to(&self.json_path, &st);
        Ok(json!({
            "reconnected": true,
            "device_id": dev,
            "kind": k,
            "selected_input": st.selected_input,
            "selected_output": st.selected_output,
        }))
    }

    /// `{selected_input, selected_output, input_gain, last_error, devices_file, configured_devices_count}`.
    /// `last_error` is always null here, as in Python; the capture module
    /// reports its own `last_error`.
    pub fn get_device_diagnostics(&self) -> Value {
        let st = self.state.lock();
        json!({
            "selected_input": st.selected_input,
            "selected_output": st.selected_output,
            "input_gain": st.gain(&st.selected_input).unwrap_or(self.default_gain),
            "last_error": Value::Null,
            "devices_file": self.json_path.display().to_string(),
            "configured_devices_count": st.gains.len(),
        })
    }
}
