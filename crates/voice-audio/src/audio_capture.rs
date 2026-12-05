//! Capture buffer + native microphone. Port of `src/audio_capture.py`.
//!
//! The Python class is a feed-only buffer: callers push 16-bit mono PCM with
//! `feed_pcm_bytes`, the VAD auto-ends the utterance (mode `auto`, the
//! default) or the caller stops explicitly (mode `manual`), and
//! `stop_recording` returns a 16 kHz mono 16-bit WAV. That contract is kept
//! exactly.
//!
//! Added here: `start_microphone`, which opens the selected input device with
//! `cpal`, downmixes to mono, resamples to 16 kHz and feeds the same buffer.
//! The cpal stream lives on a dedicated thread (streams are not `Send` on
//! every platform); the audio callback only converts samples and sends them
//! over a channel, and the owner thread runs gain + VAD + the endpoint
//! callback. `stop_recording` signals that thread without joining it, so it
//! is safe to call from inside the endpoint callback.

use std::sync::mpsc;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use parking_lot::{Mutex, RwLock};
use serde_json::{json, Value};

use crate::audio_devices::{apply_input_gain, find_input_device, normalize_device_id, validate_gain, SELECTED_DEFAULT};
use crate::error::{AudioError, AudioResult};
use crate::pcm::floats_to_pcm_bytes;
use crate::resample::{downmix_to_mono, StreamResampler};
use crate::vad::{VadConfig, VoiceActivityDetector};
use crate::wav::encode_pcm16;

pub const CAPTURE_MODE_AUTO: &str = "auto";
pub const CAPTURE_MODE_MANUAL: &str = "manual";

/// Called on the microphone thread when the VAD endpoint fires during native
/// capture. It may call `stop_recording` on a clone of the capture.
pub type EndpointCallback = Arc<dyn Fn() + Send + Sync>;

/// Receives every buffered 16-bit mono chunk (after input gain) while a
/// session records, so a streaming engine can transcribe during capture.
/// Runs on the feeding thread (the microphone thread for native capture):
/// keep it cheap, e.g. send into a channel.
pub type FrameTap = Arc<dyn Fn(&[u8]) + Send + Sync>;

struct RecState {
    is_recording: bool,
    frames: Vec<u8>,
    capture_mode: &'static str,
}

struct Settings {
    input_device_id: String,
    output_device_id: String,
    input_gain: f64,
    vad_master_enabled: bool,
}

enum MicMsg {
    Data(Vec<f32>),
    Error(String),
    Stop,
}

struct MicHandle {
    tx: mpsc::Sender<MicMsg>,
    info: Value,
}

struct CaptureInner {
    sample_rate: u32,
    channels: u16,
    rec: Mutex<RecState>,
    settings: Mutex<Settings>,
    vad: VoiceActivityDetector,
    mic: Mutex<Option<MicHandle>>,
    last_error: Mutex<Option<String>>,
    endpoint_cb: RwLock<Option<EndpointCallback>>,
    frame_tap: RwLock<Option<FrameTap>>,
}

impl Drop for CaptureInner {
    fn drop(&mut self) {
        if let Some(h) = self.mic.get_mut().take() {
            let _ = h.tx.send(MicMsg::Stop);
        }
    }
}

/// Recording state + buffer. Cheap to clone (shared handle); `Send + Sync`.
#[derive(Clone)]
pub struct AudioCapture {
    inner: Arc<CaptureInner>,
}

impl AudioCapture {
    /// `sample_rate`/`channels` describe the WAV written by `stop_recording`
    /// (16000 / 1 in the service). Devices start at `default`, gain at 1.0.
    pub fn new(sample_rate: u32, channels: u16, vad_enabled: bool, vad_config: VadConfig) -> Self {
        Self {
            inner: Arc::new(CaptureInner {
                sample_rate: sample_rate.max(1),
                channels: channels.max(1),
                rec: Mutex::new(RecState { is_recording: false, frames: Vec::new(), capture_mode: CAPTURE_MODE_AUTO }),
                settings: Mutex::new(Settings {
                    input_device_id: SELECTED_DEFAULT.into(),
                    output_device_id: SELECTED_DEFAULT.into(),
                    input_gain: 1.0,
                    vad_master_enabled: vad_enabled,
                }),
                vad: VoiceActivityDetector::new(vad_config, vad_enabled),
                mic: Mutex::new(None),
                last_error: Mutex::new(None),
                endpoint_cb: RwLock::new(None),
                frame_tap: RwLock::new(None),
            }),
        }
    }

    /// Server instance: 16 kHz mono, VAD settings from `KELVRA_VAD_*`.
    pub fn from_config(cfg: &voice_config::Config) -> Self {
        Self::new(16000, 1, cfg.vad_enabled, VadConfig::from_config(cfg))
    }

    pub fn sample_rate(&self) -> u32 {
        self.inner.sample_rate
    }

    pub fn channels(&self) -> u16 {
        self.inner.channels
    }

    /// The detector (Python `audio_capture._vad`) for /api/vad/* routes.
    pub fn vad(&self) -> &VoiceActivityDetector {
        &self.inner.vad
    }

    pub fn is_recording(&self) -> bool {
        self.inner.rec.lock().is_recording
    }

    pub fn vad_enabled(&self) -> bool {
        self.inner.vad.enabled()
    }

    pub fn vad_state(&self) -> &'static str {
        self.inner.vad.state()
    }

    pub fn capture_mode(&self) -> &'static str {
        self.inner.rec.lock().capture_mode
    }

    /// Master VAD toggle (also sets the master flag the next session reads).
    pub fn set_vad_enabled(&self, enabled: bool) -> Value {
        self.inner.settings.lock().vad_master_enabled = enabled;
        self.inner.vad.set_enabled(enabled)
    }

    pub fn acknowledge_endpoint(&self) -> Value {
        self.inner.vad.acknowledge_endpoint()
    }

    pub fn input_device_id(&self) -> String {
        self.inner.settings.lock().input_device_id.clone()
    }

    pub fn output_device_id(&self) -> String {
        self.inner.settings.lock().output_device_id.clone()
    }

    pub fn input_gain(&self) -> f64 {
        self.inner.settings.lock().input_gain
    }

    /// `{input_device_id}`. Takes effect on the next `start_microphone`.
    pub fn set_input_device(&self, device_id: &str) -> AudioResult<Value> {
        let dev = normalize_device_id(device_id)?;
        self.inner.settings.lock().input_device_id = dev.clone();
        Ok(json!({"input_device_id": dev}))
    }

    /// `{output_device_id}` (tag only; playback routing stays HUD-side).
    pub fn set_output_device(&self, device_id: &str) -> AudioResult<Value> {
        let dev = normalize_device_id(device_id)?;
        self.inner.settings.lock().output_device_id = dev.clone();
        Ok(json!({"output_device_id": dev}))
    }

    /// `{input_gain}`; `Invalid` outside [0.0, 4.0].
    pub fn set_input_gain(&self, gain: f64) -> AudioResult<Value> {
        let g = validate_gain(gain)?;
        self.inner.settings.lock().input_gain = g;
        Ok(json!({"input_gain": g}))
    }

    /// Port of server.py `_sync_capture_to_device_manager`: tag the capture
    /// with the persisted input/output selection and apply that input's gain.
    /// Each step is independent and failures are only logged, as in Python.
    pub fn sync_from_device_manager(&self, mgr: &crate::audio_devices::AudioDeviceManager) {
        if let Err(e) = self.set_input_device(&mgr.selected_input()) {
            tracing::debug!("Could not sync capture input device: {}", e);
        }
        if let Err(e) = self.set_output_device(&mgr.selected_output()) {
            tracing::debug!("Could not sync capture output device: {}", e);
        }
        match mgr.get_gain(&mgr.selected_input()).and_then(|g| self.set_input_gain(g)) {
            Ok(_) => {}
            Err(e) => tracing::debug!("Could not sync capture input gain: {}", e),
        }
    }

    /// Same keys as Python `get_capture_status`.
    pub fn get_capture_status(&self) -> Value {
        let (rec, mode) = {
            let r = self.inner.rec.lock();
            (r.is_recording, r.capture_mode)
        };
        let s = self.inner.settings.lock();
        json!({
            "is_recording": rec,
            "capture_mode": mode,
            "vad_enabled": self.inner.vad.enabled(),
            "vad_state": self.inner.vad.state(),
            "input_device_id": s.input_device_id,
            "output_device_id": s.output_device_id,
            "input_gain": s.input_gain,
        })
    }

    /// Feed 16-bit mono PCM (at `sample_rate`). Gain is applied first, then
    /// the chunk is buffered and, in `auto` mode, scored by the VAD. Returns
    /// true exactly once per utterance when the endpoint fires. Always false
    /// in manual mode, when not recording, or for empty input.
    pub fn feed_pcm_bytes(&self, pcm: &[u8]) -> bool {
        let gain = self.inner.settings.lock().input_gain;
        let pcm = match apply_input_gain(pcm, gain) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!("Input-gain apply failed (buffering raw): {}", e);
                pcm.to_vec()
            }
        };
        let mode = {
            let mut r = self.inner.rec.lock();
            if !r.is_recording || pcm.is_empty() {
                return false;
            }
            r.frames.extend_from_slice(&pcm);
            r.capture_mode
        };
        let tap = self.inner.frame_tap.read().clone();
        if let Some(tap) = tap {
            tap(&pcm);
        }
        if mode != CAPTURE_MODE_AUTO {
            return false;
        }
        self.inner.vad.process_pcm_bytes(&pcm)
    }

    /// Start a session. `mode`: `Some("auto")`, `Some("manual")`, or `None`
    /// (auto when the VAD master toggle is on, else manual). Any other mode is
    /// `Invalid`. Already recording returns `Ok(true)` unchanged.
    pub fn start_recording(&self, mode: Option<&str>) -> AudioResult<bool> {
        let master = self.inner.settings.lock().vad_master_enabled;
        let mut r = self.inner.rec.lock();
        if r.is_recording {
            return Ok(true);
        }
        let mode: &'static str = match mode {
            None => {
                if master {
                    CAPTURE_MODE_AUTO
                } else {
                    CAPTURE_MODE_MANUAL
                }
            }
            Some(m) if m == CAPTURE_MODE_AUTO => CAPTURE_MODE_AUTO,
            Some(m) if m == CAPTURE_MODE_MANUAL => CAPTURE_MODE_MANUAL,
            Some(m) => {
                return Err(AudioError::invalid(format!(
                    "Unknown capture mode '{m}'. Expected 'auto' or 'manual'."
                )))
            }
        };
        r.capture_mode = mode;
        r.frames.clear();
        r.is_recording = true;
        tracing::info!("Audio recording session started (mode={}).", mode);
        if mode == CAPTURE_MODE_AUTO && master {
            if !self.inner.vad.enabled() {
                self.inner.vad.set_enabled(true);
            }
            self.inner.vad.start_listening();
        }
        Ok(true)
    }

    /// Stop the session (and the microphone, if open) and return a WAV at
    /// `sample_rate`/`channels`, 16-bit. With no audio captured the WAV holds
    /// 1.5 s of silence (Python behavior). Not recording returns empty bytes.
    pub fn stop_recording(&self) -> Vec<u8> {
        self.stop_microphone();
        let mut r = self.inner.rec.lock();
        if !r.is_recording {
            return Vec::new();
        }
        r.is_recording = false;
        tracing::info!("Audio recording session stopped.");
        let sr = self.inner.sample_rate;
        let ch = self.inner.channels;
        if r.frames.is_empty() {
            let silence = vec![0u8; 2 * (sr as f64 * 1.5) as usize * ch as usize];
            encode_pcm16(&silence, sr, ch)
        } else {
            let frames = std::mem::take(&mut r.frames);
            encode_pcm16(&frames, sr, ch)
        }
    }

    /// Install (or clear with `None`) the per-chunk [`FrameTap`].
    pub fn set_frame_tap(&self, tap: Option<FrameTap>) {
        *self.inner.frame_tap.write() = tap;
    }

    pub fn has_frame_tap(&self) -> bool {
        self.inner.frame_tap.read().is_some()
    }

    /// Callback for VAD endpoints during native capture.
    pub fn set_endpoint_callback(&self, cb: Option<EndpointCallback>) {
        *self.inner.endpoint_cb.write() = cb;
    }

    /// Last microphone error (permission denied, device lost, not found).
    pub fn last_error(&self) -> Option<String> {
        self.inner.last_error.lock().clone()
    }

    pub fn is_microphone_active(&self) -> bool {
        self.inner.mic.lock().is_some()
    }

    /// `{active, last_error, ...device info}` for diagnostics.
    pub fn get_microphone_status(&self) -> Value {
        let mic = self.inner.mic.lock();
        let mut v = match mic.as_ref() {
            Some(h) => h.info.clone(),
            None => json!({}),
        };
        let o = v.as_object_mut().expect("object");
        o.insert("active".into(), json!(mic.is_some()));
        o.insert("last_error".into(), json!(self.last_error()));
        v
    }

    /// Signal the microphone thread to close its stream. Does not block.
    pub fn stop_microphone(&self) {
        if let Some(h) = self.inner.mic.lock().take() {
            let _ = h.tx.send(MicMsg::Stop);
        }
    }

    /// Open the selected input device and feed it into this capture,
    /// converted to mono at `sample_rate`. Does not start a session: call
    /// `start_recording` first (frames arriving while not recording are
    /// dropped, as with `feed_pcm_bytes`). Errors are `Device` and are also
    /// stored in `last_error`. Returns the opened device info.
    pub fn start_microphone(&self) -> AudioResult<Value> {
        if let Some(h) = self.inner.mic.lock().as_ref() {
            return Ok(h.info.clone());
        }
        let device_id = self.input_device_id();
        match self.open_microphone(&device_id) {
            Ok(info) => {
                *self.inner.last_error.lock() = None;
                Ok(info)
            }
            Err(e) => {
                tracing::warn!("Microphone start failed: {}", e);
                *self.inner.last_error.lock() = Some(e.to_string());
                Err(e)
            }
        }
    }

    fn open_microphone(&self, device_id: &str) -> AudioResult<Value> {
        let (tx, rx) = mpsc::channel::<MicMsg>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<AudioResult<Value>>(1);
        let weak = Arc::downgrade(&self.inner);
        let device_id_owned = device_id.to_string();
        let target_rate = self.inner.sample_rate;
        let tx_cb = tx.clone();
        thread::Builder::new()
            .name("kelvra-mic".into())
            .spawn(move || {
                let opened = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    open_stream(&device_id_owned, target_rate, tx_cb)
                }))
                .unwrap_or_else(|_| Err(AudioError::device("Audio backend panicked while opening the stream.")));
                let (stream, info, dev_rate, dev_channels) = match opened {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(info));
                let mut resampler = StreamResampler::new(dev_rate, target_rate);
                while let Ok(msg) = rx.recv() {
                    let inner = match weak.upgrade() {
                        Some(i) => i,
                        None => break,
                    };
                    match msg {
                        MicMsg::Data(interleaved) => {
                            let mono = downmix_to_mono(&interleaved, dev_channels as usize);
                            let out = resampler.process(&mono);
                            if out.is_empty() {
                                continue;
                            }
                            let cap = AudioCapture { inner: inner.clone() };
                            if cap.feed_pcm_bytes(&floats_to_pcm_bytes(&out)) {
                                let cb = inner.endpoint_cb.read().clone();
                                if let Some(cb) = cb {
                                    cb();
                                }
                            }
                        }
                        MicMsg::Error(e) => {
                            tracing::warn!("Microphone stream error: {}", e);
                            *inner.last_error.lock() = Some(e);
                            inner.mic.lock().take();
                            break;
                        }
                        MicMsg::Stop => break,
                    }
                }
                drop(stream);
            })
            .map_err(|e| AudioError::device(format!("Could not start the microphone thread: {e}")))?;
        let info = match ready_rx.recv_timeout(Duration::from_secs(10)) {
            Ok(r) => r?,
            Err(_) => {
                let _ = tx.send(MicMsg::Stop);
                return Err(AudioError::device("Timed out opening the input device."));
            }
        };
        *self.inner.mic.lock() = Some(MicHandle { tx, info: info.clone() });
        Ok(info)
    }
}

type OpenedStream = (cpal::Stream, Value, u32, u16);

fn open_stream(device_id: &str, target_rate: u32, tx: mpsc::Sender<MicMsg>) -> AudioResult<OpenedStream> {
    use cpal::traits::{DeviceTrait, StreamTrait};
    use cpal::SampleFormat;
    let device = find_input_device(device_id)?;
    let label = device.name().unwrap_or_else(|_| "unknown".into());
    let supported = device
        .default_input_config()
        .map_err(|e| AudioError::device(format!("Failed to open audio device '{label}': {e}")))?;
    let format = supported.sample_format();
    let config: cpal::StreamConfig = supported.config();
    let rate = config.sample_rate.0;
    let channels = config.channels;
    let stream = match format {
        SampleFormat::F32 => build::<f32>(&device, &config, tx),
        SampleFormat::F64 => build::<f64>(&device, &config, tx),
        SampleFormat::I16 => build::<i16>(&device, &config, tx),
        SampleFormat::U16 => build::<u16>(&device, &config, tx),
        SampleFormat::I32 => build::<i32>(&device, &config, tx),
        SampleFormat::U32 => build::<u32>(&device, &config, tx),
        SampleFormat::I8 => build::<i8>(&device, &config, tx),
        SampleFormat::U8 => build::<u8>(&device, &config, tx),
        other => {
            return Err(AudioError::device(format!("Unsupported input sample format {other:?}.")));
        }
    }
    .map_err(|e| AudioError::device(format!("Failed to open audio device '{label}': {e}")))?;
    stream
        .play()
        .map_err(|e| AudioError::device(format!("Failed to start audio device '{label}': {e}")))?;
    let info = json!({
        "device_id": device_id,
        "label": label,
        "device_sample_rate": rate,
        "device_channels": channels,
        "sample_format": format!("{format:?}"),
        "target_sample_rate": target_rate,
    });
    Ok((stream, info, rate, channels))
}

fn build<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    tx: mpsc::Sender<MicMsg>,
) -> Result<cpal::Stream, cpal::BuildStreamError>
where
    T: cpal::SizedSample,
    f32: cpal::FromSample<T>,
{
    use cpal::traits::DeviceTrait;
    let err_tx = tx.clone();
    device.build_input_stream(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            let v: Vec<f32> = data.iter().map(|s| s.to_sample::<f32>()).collect();
            let _ = tx.send(MicMsg::Data(v));
        },
        move |err| {
            let _ = err_tx.send(MicMsg::Error(err.to_string()));
        },
        None,
    )
}

impl Default for AudioCapture {
    /// `AudioCapture()` in Python: 16 kHz mono, VAD on, default VAD config.
    fn default() -> Self {
        Self::new(16000, 1, true, VadConfig::default())
    }
}

