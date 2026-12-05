//! Household speaker profiles + speaker-identification slot. Port of
//! `src/speakers.py` (P2-10).
//!
//! Local-only: embeddings are biometric data, they never leave the device and
//! are purged on demand. No identification without enrollment: with zero
//! profiles, and for any below-threshold match, the answer is
//! `"unidentified"` (never the closest guess).
//!
//! HONESTY CONTRACT for `BaselineSpectralEmbedder` (same as Python): it CAN
//! separate steady synthetic tones of clearly different pitch on the same
//! mic, independent of loudness. It CANNOT identify real human voices (no
//! vocal-tract, prosody or channel modeling), cannot separate same-pitch
//! speakers, and degrades under noise, reverb, far-field speech and codecs.
//! It MUST NEVER be presented as human speaker recognition. The real-model
//! slot is `SpeakerEmbedder` (ECAPA-TDNN or a Resemblyzer-class embedding,
//! vendored locally). Silence or an empty clip embeds to the zero vector,
//! which never matches.
//!
//! Persistence: Python uses SQLite (`db.upsert_speaker` and friends) as the
//! primary store and always rewrites a flat-JSON fallback file. Here the
//! primary store is the `SpeakerStore` trait (the DB crate implements it);
//! the registry still writes the same JSON fallback file.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use parking_lot::{Mutex, RwLock};
use regex::Regex;
use rustfft::num_complex::Complex;
use rustfft::FftPlanner;
use serde_json::{json, Map, Value};

use crate::error::{AudioError, AudioResult};
use crate::pcm::{pcm_bytes_to_floats, round_to, strip_wav_header};

/// Never-misattribute fallback label. Reserved: cannot be enrolled.
pub const UNIDENTIFIED: &str = "unidentified";

pub const DEFAULT_SAMPLE_RATE: u32 = 16000;
pub const DEFAULT_EMBEDDING_BANDS: usize = 24;
pub const DEFAULT_MATCH_THRESHOLD: f64 = 0.85;
pub const MAX_ENROLL_SECONDS: f64 = 10.0;

/// Reserved handles (db.RESERVED_SPEAKER_IDS).
pub const RESERVED_SPEAKER_IDS: [&str; 5] = ["unidentified", "unknown", "global", "all", "*"];

fn speaker_id_rx() -> &'static Regex {
    static RX: OnceLock<Regex> = OnceLock::new();
    RX.get_or_init(|| Regex::new(r"^[a-z0-9][a-z0-9_-]{0,63}$").expect("valid regex"))
}

/// Copy of `db.normalize_speaker_scope`: `None`/blank -> `""` (shared
/// scope); otherwise strip + lowercase, reject reserved ids and anything not
/// matching `^[a-z0-9][a-z0-9_-]{0,63}$`.
pub fn normalize_speaker_scope(value: Option<&str>) -> AudioResult<String> {
    let s = match value {
        None => return Ok(String::new()),
        Some(v) => v.trim().to_lowercase(),
    };
    if s.is_empty() {
        return Ok(String::new());
    }
    if RESERVED_SPEAKER_IDS.contains(&s.as_str()) {
        return Err(AudioError::invalid(format!(
            "Reserved speaker id '{s}': cannot be enrolled or scoped."
        )));
    }
    if !speaker_id_rx().is_match(&s) {
        return Err(AudioError::invalid(format!(
            "Invalid speaker id '{s}': use 1-64 chars of [a-z0-9_-], starting alphanumeric."
        )));
    }
    Ok(s)
}

/// Household profile id: `normalize_speaker_scope`, and empty is an error.
pub fn normalize_profile_id(value: &str) -> AudioResult<String> {
    let pid = normalize_speaker_scope(Some(value))?;
    if pid.is_empty() {
        return Err(AudioError::invalid(
            "Empty speaker profile id: enroll with an explicit profile id.",
        ));
    }
    Ok(pid)
}

/// `spk-<6 hex>`.
pub fn new_profile_id() -> String {
    let hex = uuid::Uuid::new_v4().simple().to_string();
    format!("spk-{}", &hex[..6])
}

/// Tunable parameters (Python `SpeakerConfig`).
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerConfig {
    pub sample_rate: u32,
    pub embedding_bands: usize,
    pub match_threshold: f64,
}

impl Default for SpeakerConfig {
    fn default() -> Self {
        Self {
            sample_rate: DEFAULT_SAMPLE_RATE,
            embedding_bands: DEFAULT_EMBEDDING_BANDS,
            match_threshold: DEFAULT_MATCH_THRESHOLD,
        }
    }
}

impl SpeakerConfig {
    pub fn from_config(cfg: &voice_config::Config) -> Self {
        Self {
            sample_rate: cfg.speaker_sample_rate,
            embedding_bands: DEFAULT_EMBEDDING_BANDS,
            match_threshold: cfg.speaker_match_threshold,
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "sample_rate": self.sample_rate,
            "embedding_bands": self.embedding_bands,
            "match_threshold": self.match_threshold,
        })
    }
}

/// Pluggable speaker-embedding slot. Must stay local-only.
pub trait SpeakerEmbedder: Send + Sync {
    fn name(&self) -> &str;

    fn embedding_dim(&self) -> usize {
        DEFAULT_EMBEDDING_BANDS
    }

    /// Raw PCM16 mono bytes (a 44-byte WAV header is tolerated) to a vector.
    fn embed(&self, pcm: &[u8]) -> anyhow::Result<Vec<f64>>;

    /// Cosine similarity in [0, 1] (negatives clipped to 0).
    fn similarity(&self, a: &[f64], b: &[f64]) -> f64 {
        cosine_similarity(a, b)
    }
}

/// Cosine similarity clipped to [0, 1]; 0 for empty, mismatched or zero vectors.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    let denom = na * nb;
    if denom <= 1e-12 {
        return 0.0;
    }
    (dot / denom).clamp(0.0, 1.0)
}

/// Default baseline: normalized spectral-band-energy fingerprint (see the
/// module honesty contract). Magnitude spectrum of a Hann-windowed,
/// DC-removed clip pooled into N log-spaced bands over 40 Hz..Nyquist and
/// L2-normalized.
#[derive(Debug, Clone)]
pub struct BaselineSpectralEmbedder {
    bands: usize,
    sample_rate: u32,
}

impl Default for BaselineSpectralEmbedder {
    fn default() -> Self {
        Self::new(DEFAULT_EMBEDDING_BANDS, DEFAULT_SAMPLE_RATE)
    }
}

impl BaselineSpectralEmbedder {
    pub fn new(bands: usize, sample_rate: u32) -> Self {
        let bands = if bands == 0 { DEFAULT_EMBEDDING_BANDS } else { bands };
        let sample_rate = if sample_rate == 0 { DEFAULT_SAMPLE_RATE } else { sample_rate };
        Self { bands: bands.max(4), sample_rate }
    }

    fn trim_silence(floats: &[f32], thresh: f32) -> &[f32] {
        let (mut lo, mut hi) = (0usize, floats.len());
        while lo < hi && floats[lo].abs() < thresh {
            lo += 1;
        }
        while hi > lo && floats[hi - 1].abs() < thresh {
            hi -= 1;
        }
        if hi - lo >= 64 {
            &floats[lo..hi]
        } else {
            floats
        }
    }

    fn band_edges(&self, n_bins: usize) -> Vec<(usize, usize)> {
        let lo_f = 40.0f64;
        let hi_f = self.sample_rate as f64 / 2.0;
        let n = n_bins as i64;
        (0..self.bands)
            .map(|i| {
                let f0 = lo_f * (hi_f / lo_f).powf(i as f64 / self.bands as f64);
                let f1 = lo_f * (hi_f / lo_f).powf((i + 1) as f64 / self.bands as f64);
                let b0 = ((f0 / hi_f * n_bins as f64) as i64).min(n - 1).max(0);
                let b1 = ((f1 / hi_f * n_bins as f64) as i64 + 1).min(n).max(b0 + 1);
                (b0 as usize, b1 as usize)
            })
            .collect()
    }

    fn embed_fft(&self, floats: &[f32]) -> Vec<f64> {
        let n = floats.len();
        let mean = floats.iter().map(|&s| s as f64).sum::<f64>() / n as f64;
        let arr: Vec<f64> = floats.iter().map(|&s| s as f64 - mean).collect();
        let max_abs = arr.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if max_abs <= 1e-9 {
            return vec![0.0; self.bands];
        }
        // numpy.hanning(n): 0.5 - 0.5 cos(2 pi k / (n - 1)); [1.0] for n == 1.
        let mut buf: Vec<Complex<f64>> = arr
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                let w = if n == 1 {
                    1.0
                } else {
                    0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / (n - 1) as f64).cos()
                };
                Complex::new(v * w, 0.0)
            })
            .collect();
        let fft = FftPlanner::<f64>::new().plan_fft_forward(n);
        fft.process(&mut buf);
        let n_bins = n / 2 + 1;
        let spec: Vec<f64> = buf[..n_bins].iter().map(|c| c.norm()).collect();
        let vec: Vec<f64> = self
            .band_edges(n_bins)
            .into_iter()
            .map(|(b0, b1)| spec[b0.min(n_bins)..b1.min(n_bins)].iter().sum())
            .collect();
        let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm <= 1e-12 {
            return vec![0.0; self.bands];
        }
        vec.into_iter().map(|v| v / norm).collect()
    }
}

impl SpeakerEmbedder for BaselineSpectralEmbedder {
    fn name(&self) -> &str {
        "BaselineSpectralEmbedder"
    }

    fn embedding_dim(&self) -> usize {
        self.bands
    }

    fn embed(&self, pcm: &[u8]) -> anyhow::Result<Vec<f64>> {
        let mut floats = pcm_bytes_to_floats(strip_wav_header(pcm));
        if floats.is_empty() {
            return Ok(vec![0.0; self.bands]);
        }
        let cap = (self.sample_rate as f64 * MAX_ENROLL_SECONDS) as usize;
        floats.truncate(cap);
        let trimmed = Self::trim_silence(&floats, 0.02);
        if trimmed.is_empty() {
            return Ok(vec![0.0; self.bands]);
        }
        Ok(self.embed_fft(trimmed))
    }
}

/// One stored profile row (db.get_speakers shape). `embedding` is only
/// filled when `include_embedding` was requested.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerRecord {
    pub profile_id: String,
    pub display_name: String,
    pub embedding_dim: usize,
    pub sample_rate: u32,
    pub created_at: String,
    pub updated_at: String,
    pub embedding: Option<Vec<f64>>,
}

/// Primary profile store. Mirrors db.py `upsert_speaker` / `get_speakers` /
/// `remove_speaker` / `purge_speakers`. The DB crate implements this over
/// the `speaker_profiles` table.
pub trait SpeakerStore: Send + Sync {
    /// Insert or replace. Returns false for an empty id (db.py behavior).
    fn upsert_speaker(&self, profile_id: &str, display_name: &str, embedding: &[f64], sample_rate: u32) -> anyhow::Result<bool>;
    /// Sorted by profile id ascending.
    fn get_speakers(&self, include_embedding: bool) -> anyhow::Result<Vec<SpeakerRecord>>;
    /// False when unknown or invalid.
    fn remove_speaker(&self, profile_id: &str) -> anyhow::Result<bool>;
    /// Rows removed.
    fn purge_speakers(&self) -> anyhow::Result<usize>;
}

fn now_stamp() -> String {
    chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string()
}

fn clip_name(name: &str) -> String {
    name.trim().chars().take(64).collect()
}

/// In-memory store (tests, or a host with no database).
#[derive(Default)]
pub struct MemorySpeakerStore {
    rows: Mutex<BTreeMap<String, SpeakerRecord>>,
}

impl MemorySpeakerStore {
    pub fn new() -> Self {
        Self::default()
    }
}

impl SpeakerStore for MemorySpeakerStore {
    fn upsert_speaker(&self, profile_id: &str, display_name: &str, embedding: &[f64], sample_rate: u32) -> anyhow::Result<bool> {
        let pid = normalize_speaker_scope(Some(profile_id)).map_err(|e| anyhow::anyhow!(e.to_string()))?;
        if pid.is_empty() {
            return Ok(false);
        }
        let now = now_stamp();
        let mut rows = self.rows.lock();
        let created = rows.get(&pid).map(|r| r.created_at.clone()).unwrap_or_else(|| now.clone());
        rows.insert(
            pid.clone(),
            SpeakerRecord {
                profile_id: pid,
                display_name: clip_name(display_name),
                embedding_dim: embedding.len(),
                sample_rate: if sample_rate == 0 { 16000 } else { sample_rate },
                created_at: created,
                updated_at: now,
                embedding: Some(embedding.to_vec()),
            },
        );
        Ok(true)
    }

    fn get_speakers(&self, include_embedding: bool) -> anyhow::Result<Vec<SpeakerRecord>> {
        Ok(self
            .rows
            .lock()
            .values()
            .map(|r| {
                let mut r = r.clone();
                if !include_embedding {
                    r.embedding = None;
                }
                r
            })
            .collect())
    }

    fn remove_speaker(&self, profile_id: &str) -> anyhow::Result<bool> {
        match normalize_speaker_scope(Some(profile_id)) {
            Ok(pid) if !pid.is_empty() => Ok(self.rows.lock().remove(&pid).is_some()),
            _ => Ok(false),
        }
    }

    fn purge_speakers(&self) -> anyhow::Result<usize> {
        let mut rows = self.rows.lock();
        let n = rows.len();
        rows.clear();
        Ok(n)
    }
}

/// Read the Python flat-JSON fallback file:
/// `{"version": "1.0", "profiles": {pid: {display_name, embedding, sample_rate, updated_at}}}`.
/// Invalid ids are skipped; unreadable files read as empty.
pub fn read_speakers_json(path: &Path, default_sample_rate: u32) -> BTreeMap<String, SpeakerRecord> {
    let mut out = BTreeMap::new();
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(_) => return out,
    };
    let data: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!("Could not read speakers fallback {}: {}", path.display(), e);
            return out;
        }
    };
    let raw = match data.get("profiles").and_then(|p| p.as_object()) {
        Some(m) => m,
        None => return out,
    };
    for (pid, rec) in raw {
        let norm = match normalize_profile_id(pid) {
            Ok(p) => p,
            Err(_) => continue,
        };
        let empty = Map::new();
        let rec = rec.as_object().unwrap_or(&empty);
        let emb: Vec<f64> = rec
            .get("embedding")
            .and_then(|e| e.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
            .unwrap_or_default();
        let sr = rec
            .get("sample_rate")
            .and_then(|v| v.as_u64())
            .filter(|v| *v > 0)
            .map(|v| v as u32)
            .unwrap_or(default_sample_rate);
        out.insert(
            norm.clone(),
            SpeakerRecord {
                profile_id: norm,
                display_name: rec.get("display_name").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                embedding_dim: emb.len(),
                sample_rate: sr,
                created_at: String::new(),
                updated_at: rec.get("updated_at").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                embedding: Some(emb),
            },
        );
    }
    out
}

/// Write the Python flat-JSON fallback file (indent 2).
pub fn write_speakers_json<'a, I>(path: &Path, profiles: I) -> anyhow::Result<()>
where
    I: IntoIterator<Item = &'a SpeakerRecord>,
{
    let mut map = Map::new();
    for p in profiles {
        map.insert(
            p.profile_id.clone(),
            json!({
                "display_name": p.display_name,
                "embedding": p.embedding.clone().unwrap_or_default(),
                "sample_rate": p.sample_rate,
                "updated_at": p.updated_at,
            }),
        );
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let payload = json!({"version": "1.0", "profiles": Value::Object(map)});
    std::fs::write(path, serde_json::to_string_pretty(&payload)?)?;
    Ok(())
}

/// Store backed only by the Python flat-JSON fallback format. Use this when
/// no SQLite store is available. Do not combine it with a registry whose
/// `json_path` is the same file (the registry already writes that file).
pub struct JsonSpeakerStore {
    path: PathBuf,
    lock: Mutex<()>,
}

impl JsonSpeakerStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into(), lock: Mutex::new(()) }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl SpeakerStore for JsonSpeakerStore {
    fn upsert_speaker(&self, profile_id: &str, display_name: &str, embedding: &[f64], sample_rate: u32) -> anyhow::Result<bool> {
        let pid = normalize_speaker_scope(Some(profile_id)).map_err(|e| anyhow::anyhow!(e.to_string()))?;
        if pid.is_empty() {
            return Ok(false);
        }
        let _g = self.lock.lock();
        let mut rows = read_speakers_json(&self.path, DEFAULT_SAMPLE_RATE);
        rows.insert(
            pid.clone(),
            SpeakerRecord {
                profile_id: pid,
                display_name: clip_name(display_name),
                embedding_dim: embedding.len(),
                sample_rate: if sample_rate == 0 { 16000 } else { sample_rate },
                created_at: String::new(),
                updated_at: now_stamp(),
                embedding: Some(embedding.to_vec()),
            },
        );
        write_speakers_json(&self.path, rows.values())?;
        Ok(true)
    }

    fn get_speakers(&self, include_embedding: bool) -> anyhow::Result<Vec<SpeakerRecord>> {
        let _g = self.lock.lock();
        Ok(read_speakers_json(&self.path, DEFAULT_SAMPLE_RATE)
            .into_values()
            .map(|mut r| {
                if !include_embedding {
                    r.embedding = None;
                }
                r
            })
            .collect())
    }

    fn remove_speaker(&self, profile_id: &str) -> anyhow::Result<bool> {
        let pid = match normalize_speaker_scope(Some(profile_id)) {
            Ok(p) if !p.is_empty() => p,
            _ => return Ok(false),
        };
        let _g = self.lock.lock();
        let mut rows = read_speakers_json(&self.path, DEFAULT_SAMPLE_RATE);
        if rows.remove(&pid).is_none() {
            return Ok(false);
        }
        write_speakers_json(&self.path, rows.values())?;
        Ok(true)
    }

    fn purge_speakers(&self) -> anyhow::Result<usize> {
        let _g = self.lock.lock();
        let rows = read_speakers_json(&self.path, DEFAULT_SAMPLE_RATE);
        let n = rows.len();
        write_speakers_json(&self.path, std::iter::empty())?;
        Ok(n)
    }
}

/// Enrolled household member (embedding kept in the registry).
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerProfile {
    pub profile_id: String,
    pub display_name: String,
    pub embedding: Vec<f64>,
    pub sample_rate: u32,
    pub created_at: String,
    pub updated_at: String,
}

impl SpeakerProfile {
    /// List-safe shape: metadata only, never the biometric vector.
    pub fn to_public_json(&self) -> Value {
        json!({
            "profile_id": self.profile_id,
            "display_name": self.display_name,
            "embedding_dim": self.embedding.len(),
            "sample_rate": self.sample_rate,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        })
    }

    fn to_record(&self) -> SpeakerRecord {
        SpeakerRecord {
            profile_id: self.profile_id.clone(),
            display_name: self.display_name.clone(),
            embedding_dim: self.embedding.len(),
            sample_rate: self.sample_rate,
            created_at: self.created_at.clone(),
            updated_at: self.updated_at.clone(),
            embedding: Some(self.embedding.clone()),
        }
    }
}

struct RegistryState {
    profiles: BTreeMap<String, SpeakerProfile>,
    loaded: bool,
}

/// Household speaker-profile store + threshold matcher. Local-only.
pub struct SpeakerRegistry {
    config: SpeakerConfig,
    embedder: RwLock<Arc<dyn SpeakerEmbedder>>,
    store: Option<Arc<dyn SpeakerStore>>,
    json_path: Option<PathBuf>,
    state: Mutex<RegistryState>,
}

impl SpeakerRegistry {
    /// `store` is the primary (SQLite in production). `json_path` is the
    /// flat-JSON fallback file, rewritten after every change and read when the
    /// store is empty (then migrated into the store), as in Python.
    pub fn new(
        config: SpeakerConfig,
        embedder: Option<Arc<dyn SpeakerEmbedder>>,
        store: Option<Arc<dyn SpeakerStore>>,
        json_path: Option<PathBuf>,
    ) -> Self {
        let embedder = embedder.unwrap_or_else(|| {
            Arc::new(BaselineSpectralEmbedder::new(config.embedding_bands, config.sample_rate))
        });
        Self {
            config,
            embedder: RwLock::new(embedder),
            store,
            json_path,
            state: Mutex::new(RegistryState { profiles: BTreeMap::new(), loaded: false }),
        }
    }

    /// Server instance: thresholds from config, JSON fallback at
    /// `paths.speakers_file`.
    pub fn from_config(cfg: &voice_config::Config, store: Option<Arc<dyn SpeakerStore>>) -> Self {
        Self::new(SpeakerConfig::from_config(cfg), None, store, Some(cfg.paths.speakers_file.clone()))
    }

    pub fn config(&self) -> &SpeakerConfig {
        &self.config
    }

    pub fn embedder_name(&self) -> String {
        self.embedder.read().name().to_string()
    }

    pub fn embedder(&self) -> Arc<dyn SpeakerEmbedder> {
        self.embedder.read().clone()
    }

    pub fn set_embedder(&self, embedder: Arc<dyn SpeakerEmbedder>) {
        *self.embedder.write() = embedder;
    }

    fn ensure_loaded(&self, st: &mut RegistryState) {
        if st.loaded {
            return;
        }
        let mut profiles = BTreeMap::new();
        if let Some(store) = &self.store {
            match store.get_speakers(true) {
                Ok(rows) => {
                    for r in rows {
                        let pid = match normalize_profile_id(&r.profile_id) {
                            Ok(p) => p,
                            Err(_) => continue,
                        };
                        profiles.insert(
                            pid.clone(),
                            SpeakerProfile {
                                profile_id: pid,
                                display_name: r.display_name,
                                embedding: r.embedding.unwrap_or_default(),
                                sample_rate: if r.sample_rate == 0 { self.config.sample_rate } else { r.sample_rate },
                                created_at: r.created_at,
                                updated_at: r.updated_at,
                            },
                        );
                    }
                }
                Err(e) => tracing::warn!("Could not load speaker profiles from store: {}", e),
            }
        }
        if profiles.is_empty() {
            if let Some(path) = &self.json_path {
                for (pid, r) in read_speakers_json(path, self.config.sample_rate) {
                    profiles.insert(
                        pid.clone(),
                        SpeakerProfile {
                            profile_id: pid,
                            display_name: r.display_name,
                            embedding: r.embedding.unwrap_or_default(),
                            sample_rate: r.sample_rate,
                            // Python's fallback reader drops both timestamps.
                            created_at: String::new(),
                            updated_at: String::new(),
                        },
                    );
                }
            }
            if !profiles.is_empty() {
                if let Some(store) = &self.store {
                    for p in profiles.values() {
                        if let Err(e) = store.upsert_speaker(&p.profile_id, &p.display_name, &p.embedding, p.sample_rate) {
                            tracing::warn!("Could not migrate speakers JSON to store: {}", e);
                            break;
                        }
                    }
                }
            }
        }
        st.profiles = profiles;
        st.loaded = true;
    }

    fn write_json_fallback(&self, st: &RegistryState) {
        if let Some(path) = &self.json_path {
            let recs: Vec<SpeakerRecord> = st.profiles.values().map(|p| p.to_record()).collect();
            if let Err(e) = write_speakers_json(path, recs.iter()) {
                tracing::warn!("Could not persist speakers fallback: {}", e);
            }
        }
    }

    /// Drop in-memory state and re-read the store.
    pub fn reload(&self) {
        let mut st = self.state.lock();
        st.loaded = false;
        st.profiles.clear();
        self.ensure_loaded(&mut st);
    }

    /// Explicit enrollment. `Invalid` for reserved/malformed ids and for
    /// silent/empty clips. Re-enrolling an id replaces its embedding.
    /// Returns `{success, profile_id, display_name, embedding_dim, profiles_count}`.
    pub fn enroll(&self, profile_id: &str, pcm: &[u8], display_name: &str) -> AudioResult<Value> {
        let pid = normalize_profile_id(profile_id)?;
        let embedding = self.embedder().embed(pcm)?;
        if embedding.is_empty() || embedding.iter().all(|v| v.abs() <= 1e-9) {
            return Err(AudioError::invalid("Enrollment clip is silent/empty: nothing to enroll."));
        }
        let now = now_stamp();
        let mut st = self.state.lock();
        self.ensure_loaded(&mut st);
        let created = st.profiles.get(&pid).map(|p| p.created_at.clone()).unwrap_or_else(|| now.clone());
        let profile = SpeakerProfile {
            profile_id: pid.clone(),
            display_name: clip_name(display_name),
            embedding: embedding.clone(),
            sample_rate: self.config.sample_rate,
            created_at: created,
            updated_at: now,
        };
        if let Some(store) = &self.store {
            if let Err(e) = store.upsert_speaker(&pid, &profile.display_name, &profile.embedding, self.config.sample_rate) {
                tracing::warn!("Could not persist speaker to store: {}", e);
            }
        }
        let display = profile.display_name.clone();
        st.profiles.insert(pid.clone(), profile);
        self.write_json_fallback(&st);
        let count = st.profiles.len();
        drop(st);
        tracing::info!("Enrolled speaker profile '{}' (embedder={}).", pid, self.embedder_name());
        Ok(json!({
            "success": true,
            "profile_id": pid,
            "display_name": display,
            "embedding_dim": embedding.len(),
            "profiles_count": count,
        }))
    }

    /// Metadata only, sorted by profile id. Embeddings are never listed.
    pub fn list_profiles(&self) -> Vec<Value> {
        let mut st = self.state.lock();
        self.ensure_loaded(&mut st);
        st.profiles.values().map(|p| p.to_public_json()).collect()
    }

    /// False when unknown or invalid.
    pub fn remove(&self, profile_id: &str) -> bool {
        let pid = match normalize_profile_id(profile_id) {
            Ok(p) => p,
            Err(_) => return false,
        };
        let mut st = self.state.lock();
        self.ensure_loaded(&mut st);
        if st.profiles.remove(&pid).is_none() {
            return false;
        }
        if let Some(store) = &self.store {
            if let Err(e) = store.remove_speaker(&pid) {
                tracing::warn!("Could not remove speaker from store: {}", e);
            }
        }
        self.write_json_fallback(&st);
        tracing::info!("Removed speaker profile '{}'.", pid);
        true
    }

    /// Erase every profile and embedding. `{success, purged}`.
    pub fn purge(&self) -> Value {
        let mut st = self.state.lock();
        self.ensure_loaded(&mut st);
        let removed = st.profiles.len();
        st.profiles.clear();
        if let Some(store) = &self.store {
            if let Err(e) = store.purge_speakers() {
                tracing::warn!("Could not purge speakers from store: {}", e);
            }
        }
        self.write_json_fallback(&st);
        tracing::info!("Purged {} speaker profile(s).", removed);
        json!({"success": true, "purged": removed})
    }

    /// `(profile_id | None, confidence)`; `(None, 0.0)` with nothing enrolled,
    /// `(None, best)` when nobody clears the threshold. Confidence is rounded
    /// to 4 decimals.
    pub fn match_embedding(&self, embedding: &[f64]) -> (Option<String>, f64) {
        let embedder = self.embedder();
        let mut st = self.state.lock();
        self.ensure_loaded(&mut st);
        if st.profiles.is_empty() || embedding.is_empty() {
            return (None, 0.0);
        }
        let mut best_id: Option<String> = None;
        let mut best = 0.0f64;
        for (pid, prof) in &st.profiles {
            let score = embedder.similarity(embedding, &prof.embedding);
            if score > best {
                best = score;
                best_id = Some(pid.clone());
            }
        }
        if best_id.is_some() && best >= self.config.match_threshold {
            (best_id, round_to(best, 4))
        } else {
            (None, round_to(best, 4))
        }
    }

    /// `{speaker_id | "unidentified", confidence, threshold, enrolled_count}`.
    /// Never fails: an embed error maps to unidentified.
    pub fn identify(&self, pcm: &[u8]) -> Value {
        let embedding = match self.embedder().embed(strip_wav_header(pcm)) {
            Ok(e) => e,
            Err(e) => {
                tracing::warn!("Speaker embed error (mapped to unidentified): {}", e);
                return json!({
                    "speaker_id": UNIDENTIFIED,
                    "confidence": 0.0,
                    "threshold": self.config.match_threshold,
                    "enrolled_count": self.enrolled_count(),
                });
            }
        };
        let (pid, confidence) = self.match_embedding(&embedding);
        json!({
            "speaker_id": pid.unwrap_or_else(|| UNIDENTIFIED.to_string()),
            "confidence": confidence,
            "threshold": self.config.match_threshold,
            "enrolled_count": self.enrolled_count(),
        })
    }

    pub fn enrolled_count(&self) -> usize {
        let mut st = self.state.lock();
        self.ensure_loaded(&mut st);
        st.profiles.len()
    }

    /// GET /api/speakers shape.
    pub fn get_status(&self) -> Value {
        let profiles = self.list_profiles();
        let embedder = self.embedder();
        json!({
            "count": profiles.len(),
            "profiles": profiles,
            "unidentified_label": UNIDENTIFIED,
            "embedder": embedder.name(),
            "embedding_dim": embedder.embedding_dim(),
            "match_threshold": self.config.match_threshold,
            "sample_rate": self.config.sample_rate,
            "local_only": true,
            "network_egress": "0 bytes outbound (speaker path is on-device)",
            "browser_api_used": false,
        })
    }
}

/// Port of server.py `_resolve_speaker` (advisory, never fails). Explicit
/// valid claim wins (`speaker_source: "explicit"`, confidence 1.0); else the
/// registry identifies (`"identified"`); else `"unidentified"` with
/// `scope_speaker: null`.
pub fn resolve_speaker(registry: &SpeakerRegistry, audio: &[u8], explicit: Option<&str>, do_identify: bool) -> Value {
    let claimed = explicit
        .filter(|e| !e.trim().is_empty())
        .and_then(|e| normalize_profile_id(e).ok());
    let mut identified = UNIDENTIFIED.to_string();
    let mut confidence = 0.0f64;
    if do_identify {
        let res = registry.identify(audio);
        identified = res["speaker_id"].as_str().unwrap_or(UNIDENTIFIED).to_string();
        confidence = res["confidence"].as_f64().unwrap_or(0.0);
    }
    if let Some(c) = claimed {
        return json!({
            "speaker_id": c,
            "speaker_confidence": 1.0,
            "speaker_source": "explicit",
            "scope_speaker": c,
        });
    }
    if identified != UNIDENTIFIED {
        return json!({
            "speaker_id": identified,
            "speaker_confidence": confidence,
            "speaker_source": "identified",
            "scope_speaker": identified,
        });
    }
    json!({
        "speaker_id": UNIDENTIFIED,
        "speaker_confidence": confidence,
        "speaker_source": "unidentified",
        "scope_speaker": Value::Null,
    })
}
