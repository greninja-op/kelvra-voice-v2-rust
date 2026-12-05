//! Per-session streaming transcription.
//!
//! A [`StreamSession`] owns the state of one utterance, so two concurrent
//! streams never share a buffer. Engines that can stream privately return one
//! from [`crate::TranscriptionEngine::open_stream`]; for the rest the facade
//! wraps the shared engine in a [`SharedEngineSession`] that holds an exclusive
//! lease, and a second concurrent session on that engine is refused.
//!
//! Streaming types used here:
//! - `chunked` (windows_local): every ~1 s of new audio the growing utterance
//!   (capped at the last 30 s) is re-decoded on the blocking pool, and the
//!   successive hypotheses of that same audio feed LocalAgreement.
//! - `redecode` (Groq, OpenAI cloud): the same idea against a batch-only HTTP
//!   API, rate limited, one request in flight, run in the background. These
//!   APIs have no streaming endpoint; nothing here claims native streaming.
use crate::audio::{pcm16le_to_f32, wav_from_pcm16};
use crate::streaming_commit::LocalAgreementPolicy;
use crate::transcription::local_backends::LocalAsrBackend;
use crate::transcription::{PartialItem, TranscriptionEngine};
use async_trait::async_trait;
use parking_lot::Mutex;
use std::collections::HashSet;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// 16 kHz mono 16-bit PCM: bytes per second.
pub const PCM_BYTES_PER_SEC: usize = 32_000;

/// One streaming utterance with private state.
#[async_trait]
pub trait StreamSession: Send {
    fn engine_id(&self) -> &'static str;
    fn display_name(&self) -> String;
    fn streaming_type(&self) -> &'static str;
    /// True when audio fed here leaves the machine.
    fn is_cloud(&self) -> bool;
    /// Append raw 16 kHz mono PCM16 LE. May decode (local) or schedule a
    /// background re-decode (cloud).
    async fn feed(&mut self, pcm: &[u8]) -> anyhow::Result<()>;
    /// Every partial produced since the last call, oldest first.
    fn drain_partials(&mut self) -> Vec<PartialItem>;
    /// A background decode error not yet reported (at most one per utterance).
    fn take_error(&mut self) -> Option<String> {
        None
    }
    /// Final raw transcript of the whole utterance.
    async fn finish(&mut self, language: Option<&str>) -> anyhow::Result<String>;
    /// Discard the utterance. Never uploads anything.
    async fn cancel(&mut self);
    fn last_detected_language(&self) -> Option<String> {
        None
    }
}

// ---------------------------------------------------------------- growing utterance core

/// Re-decode cadence and cost bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RedecodeConfig {
    /// New audio required before the next decode.
    pub step_bytes: usize,
    /// Longest span decoded for a partial. Past it the segment is committed
    /// and a new one starts.
    pub max_span_bytes: usize,
}

impl RedecodeConfig {
    /// About 1 s steps, 30 s span.
    pub const LOCAL: Self = Self { step_bytes: PCM_BYTES_PER_SEC, max_span_bytes: 30 * PCM_BYTES_PER_SEC };
    /// About 0.5 s of new audio minimum (the request interval rate-limits further), 30 s span.
    pub const CLOUD: Self = Self { step_bytes: PCM_BYTES_PER_SEC / 2, max_span_bytes: 30 * PCM_BYTES_PER_SEC };
}

impl Default for RedecodeConfig {
    fn default() -> Self {
        Self::LOCAL
    }
}

/// A snapshot of the current segment to decode.
#[derive(Debug, Clone)]
pub struct DecodeJob {
    pub generation: u64,
    pub seg_start: usize,
    pub end: usize,
    pub pcm: Vec<u8>,
}

fn join_words(parts: &[&str]) -> String {
    parts.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ")
}

/// Growing utterance buffer plus LocalAgreement over successive decodes of
/// the same audio. Utterances longer than `max_span_bytes` are split into
/// segments: the last hypothesis of a full segment is committed as-is.
#[derive(Debug, Default)]
pub struct UtteranceCore {
    cfg: RedecodeConfig,
    audio: Vec<u8>,
    seg_start: usize,
    committed: Vec<String>,
    policy: LocalAgreementPolicy,
    scheduled_end: usize,
    last_hyp: Option<(String, usize)>,
    generation: u64,
    last_emitted: Option<(String, String)>,
    last_split: (String, String),
}

impl UtteranceCore {
    pub fn new(cfg: RedecodeConfig) -> Self {
        let step = cfg.step_bytes.max(2);
        let span = cfg.max_span_bytes.max(step);
        Self { cfg: RedecodeConfig { step_bytes: step, max_span_bytes: span }, ..Default::default() }
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.cfg);
    }

    pub fn push(&mut self, pcm: &[u8]) {
        self.audio.extend_from_slice(pcm);
    }

    pub fn audio(&self) -> &[u8] {
        &self.audio
    }

    pub fn take_audio(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.audio)
    }

    pub fn len(&self) -> usize {
        self.audio.len()
    }

    pub fn is_empty(&self) -> bool {
        self.audio.is_empty()
    }

    /// Committed text of closed segments.
    pub fn committed_text(&self) -> String {
        let parts: Vec<&str> = self.committed.iter().map(String::as_str).collect();
        join_words(&parts)
    }

    pub fn has_committed(&self) -> bool {
        !self.committed.is_empty()
    }

    /// PCM of the open segment (what a final decode of the tail covers).
    pub fn segment_pcm(&self) -> &[u8] {
        let end = self.audio.len() & !1;
        &self.audio[self.seg_start.min(end)..end]
    }

    pub fn last_split(&self) -> (String, String) {
        self.last_split.clone()
    }

    /// True when at least one step of new audio arrived since the last job.
    pub fn due(&self) -> bool {
        let len = self.audio.len() & !1;
        len >= self.scheduled_end + self.cfg.step_bytes
    }

    /// Next decode job, or `None` when nothing new is due.
    pub fn take_job(&mut self) -> Option<DecodeJob> {
        if !self.due() {
            return None;
        }
        let len = self.audio.len() & !1;
        if len - self.seg_start > self.cfg.max_span_bytes {
            if let Some((text, end)) = self.last_hyp.take() {
                if !text.trim().is_empty() {
                    self.committed.push(text);
                }
                self.seg_start = end;
            }
            if len - self.seg_start > self.cfg.max_span_bytes {
                self.seg_start = (len - self.cfg.max_span_bytes) & !1;
            }
            self.policy.reset();
            self.generation += 1;
        }
        self.scheduled_end = len;
        Some(DecodeJob {
            generation: self.generation,
            seg_start: self.seg_start,
            end: len,
            pcm: self.audio[self.seg_start..len].to_vec(),
        })
    }

    /// Feed one hypothesis of `job` into LocalAgreement. Returns a partial
    /// only when the confirmed/tentative split changed. Stale jobs (from a
    /// closed segment) and empty hypotheses are ignored.
    pub fn apply(&mut self, job: &DecodeJob, hypothesis: &str) -> Option<PartialItem> {
        if job.generation != self.generation {
            return None;
        }
        let hyp = hypothesis.trim();
        if hyp.is_empty() {
            return None;
        }
        let (c, t) = self.policy.update(hyp);
        self.last_hyp = Some((hyp.to_string(), job.end));
        let committed = self.committed_text();
        let confirmed = join_words(&[&committed, &c]);
        let tentative = t;
        self.last_split = (confirmed.clone(), tentative.clone());
        if self.last_emitted.as_ref() == Some(&(confirmed.clone(), tentative.clone())) {
            return None;
        }
        let text = join_words(&[&confirmed, &tentative]);
        if text.is_empty() {
            return None;
        }
        self.last_emitted = Some((confirmed.clone(), tentative.clone()));
        Some(PartialItem::Split { kind: None, text, confirmed, tentative })
    }
}

/// Peak RMS gate: true when `pcm` holds anything above about -45 dBFS.
pub fn has_voice_energy(pcm: &[u8]) -> bool {
    const FRAME: usize = 320 * 2; // 20 ms
    pcm.chunks(FRAME).any(|frame| {
        let n = frame.len() / 2;
        if n == 0 {
            return false;
        }
        let sum: f64 = frame
            .chunks_exact(2)
            .map(|c| {
                let v = i16::from_le_bytes([c[0], c[1]]) as f64 / 32768.0;
                v * v
            })
            .sum();
        (sum / n as f64).sqrt() > 0.0056
    })
}

// ---------------------------------------------------------------- local (windows_local)

/// Raw PCM to f32 samples for a local backend.
fn pcm_samples(pcm: &[u8]) -> Vec<f32> {
    pcm16le_to_f32(pcm)
}

async fn local_decode(backend: Arc<dyn LocalAsrBackend>, pcm: Vec<u8>) -> anyhow::Result<String> {
    if pcm.len() < 1000 {
        return Ok(String::new());
    }
    let samples = pcm_samples(&pcm);
    let text = tokio::task::spawn_blocking(move || backend.transcribe(&samples)).await??;
    Ok(text.trim().to_string())
}

/// windows_local stream: growing buffer, decode on the blocking pool, no lock
/// held across the decode (the session is owned by its caller).
pub struct LocalRedecodeStream {
    backend: Arc<dyn LocalAsrBackend>,
    display: String,
    core: UtteranceCore,
    partials: Vec<PartialItem>,
    error: Option<String>,
    error_reported: bool,
}

impl LocalRedecodeStream {
    pub fn new(backend: Arc<dyn LocalAsrBackend>, display: String, cfg: RedecodeConfig) -> Self {
        Self { backend, display, core: UtteranceCore::new(cfg), partials: Vec::new(), error: None, error_reported: false }
    }

    pub fn core(&self) -> &UtteranceCore {
        &self.core
    }
}

#[async_trait]
impl StreamSession for LocalRedecodeStream {
    fn engine_id(&self) -> &'static str {
        "windows_local"
    }
    fn display_name(&self) -> String {
        self.display.clone()
    }
    fn streaming_type(&self) -> &'static str {
        "chunked"
    }
    fn is_cloud(&self) -> bool {
        false
    }

    async fn feed(&mut self, pcm: &[u8]) -> anyhow::Result<()> {
        self.core.push(pcm);
        let Some(job) = self.core.take_job() else { return Ok(()) };
        match local_decode(self.backend.clone(), job.pcm.clone()).await {
            Ok(hyp) => {
                if let Some(p) = self.core.apply(&job, &hyp) {
                    self.partials.push(p);
                }
            }
            Err(e) => {
                tracing::warn!("windows_local stream decode failed: {e}");
                if !self.error_reported {
                    self.error = Some(e.to_string());
                }
            }
        }
        Ok(())
    }

    fn drain_partials(&mut self) -> Vec<PartialItem> {
        std::mem::take(&mut self.partials)
    }

    fn take_error(&mut self) -> Option<String> {
        let e = self.error.take();
        if e.is_some() {
            self.error_reported = true;
        }
        e
    }

    async fn finish(&mut self, _language: Option<&str>) -> anyhow::Result<String> {
        self.partials.clear();
        let committed = self.core.committed_text();
        let tail = self.core.segment_pcm().to_vec();
        let has_committed = self.core.has_committed();
        let full = self.core.take_audio();
        self.core.reset();
        if full.is_empty() {
            return Ok(String::new());
        }
        if !has_committed {
            return local_decode(self.backend.clone(), full).await;
        }
        let tail_text = local_decode(self.backend.clone(), tail).await?;
        Ok(join_words(&[&committed, &tail_text]))
    }

    async fn cancel(&mut self) {
        self.partials.clear();
        self.core.reset();
    }
}

// ---------------------------------------------------------------- cloud re-decode

pub type DecodeFuture = Pin<Box<dyn Future<Output = anyhow::Result<String>> + Send>>;

/// A batch HTTP transcription call over a complete WAV file.
pub trait BatchDecoder: Send + Sync + 'static {
    fn decode_wav(&self, wav: Vec<u8>, language: Option<String>) -> DecodeFuture;
}

/// Default re-decode interval, overridable with `KELVRA_REDECODE_INTERVAL_MS` (250..=10000).
pub fn default_redecode_interval() -> Duration {
    let ms = std::env::var("KELVRA_REDECODE_INTERVAL_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|v| v.clamp(250, 10_000))
        .unwrap_or(1_800);
    Duration::from_millis(ms)
}

struct CloudShared {
    core: UtteranceCore,
    partials: Vec<PartialItem>,
    in_flight: bool,
    last_request: Option<Instant>,
    voiced: bool,
    error: Option<String>,
    error_reported: bool,
    requests: u64,
}

/// Incremental re-decode over a batch-only cloud API.
pub struct CloudRedecodeStream {
    engine_id: &'static str,
    display: String,
    decoder: Arc<dyn BatchDecoder>,
    language: Option<String>,
    interval: Duration,
    shared: Arc<Mutex<CloudShared>>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl CloudRedecodeStream {
    pub fn new(
        engine_id: &'static str,
        display: String,
        decoder: Arc<dyn BatchDecoder>,
        language: Option<String>,
        interval: Duration,
        cfg: RedecodeConfig,
    ) -> Self {
        Self {
            engine_id,
            display,
            decoder,
            language,
            interval,
            shared: Arc::new(Mutex::new(CloudShared {
                core: UtteranceCore::new(cfg),
                partials: Vec::new(),
                in_flight: false,
                last_request: None,
                voiced: false,
                error: None,
                error_reported: false,
                requests: 0,
            })),
            task: None,
        }
    }

    /// Number of partial (re-decode) requests started so far.
    pub fn redecode_requests(&self) -> u64 {
        self.shared.lock().requests
    }

    fn maybe_schedule(&mut self) {
        let job = {
            let mut sh = self.shared.lock();
            if sh.in_flight || !sh.voiced {
                return;
            }
            if let Some(t) = sh.last_request {
                if t.elapsed() < self.interval {
                    return;
                }
            }
            let Some(job) = sh.core.take_job() else { return };
            sh.in_flight = true;
            sh.last_request = Some(Instant::now());
            sh.requests += 1;
            job
        };
        let decoder = self.decoder.clone();
        let shared = self.shared.clone();
        let language = self.language.clone();
        self.task = Some(tokio::spawn(async move {
            let wav = wav_from_pcm16(&job.pcm, 16_000, 1);
            let res = decoder.decode_wav(wav, language).await;
            let mut sh = shared.lock();
            sh.in_flight = false;
            match res {
                Ok(hyp) => {
                    if let Some(p) = sh.core.apply(&job, &hyp) {
                        sh.partials.push(p);
                    }
                }
                Err(e) => {
                    tracing::warn!("re-decode request failed: {e}");
                    if !sh.error_reported && sh.error.is_none() {
                        sh.error = Some(e.to_string());
                    }
                }
            }
        }));
    }

    fn stop_task(&mut self) {
        if let Some(t) = self.task.take() {
            t.abort();
        }
        self.shared.lock().in_flight = false;
    }
}

impl Drop for CloudRedecodeStream {
    fn drop(&mut self) {
        if let Some(t) = self.task.take() {
            t.abort();
        }
    }
}

#[async_trait]
impl StreamSession for CloudRedecodeStream {
    fn engine_id(&self) -> &'static str {
        self.engine_id
    }
    fn display_name(&self) -> String {
        self.display.clone()
    }
    fn streaming_type(&self) -> &'static str {
        "redecode"
    }
    fn is_cloud(&self) -> bool {
        true
    }

    async fn feed(&mut self, pcm: &[u8]) -> anyhow::Result<()> {
        {
            let mut sh = self.shared.lock();
            sh.core.push(pcm);
            if !sh.voiced && has_voice_energy(pcm) {
                sh.voiced = true;
            }
        }
        self.maybe_schedule();
        Ok(())
    }

    fn drain_partials(&mut self) -> Vec<PartialItem> {
        self.maybe_schedule();
        std::mem::take(&mut self.shared.lock().partials)
    }

    fn take_error(&mut self) -> Option<String> {
        let mut sh = self.shared.lock();
        let e = sh.error.take();
        if e.is_some() {
            sh.error_reported = true;
        }
        e
    }

    async fn finish(&mut self, language: Option<&str>) -> anyhow::Result<String> {
        self.stop_task();
        let audio = {
            let mut sh = self.shared.lock();
            sh.partials.clear();
            let a = sh.core.take_audio();
            sh.core.reset();
            a
        };
        if audio.len() < 2 {
            return Ok(String::new());
        }
        let lang = language.map(str::to_string).or_else(|| self.language.clone());
        let wav = wav_from_pcm16(&audio[..audio.len() & !1], 16_000, 1);
        self.decoder.decode_wav(wav, lang).await
    }

    async fn cancel(&mut self) {
        self.stop_task();
        let mut sh = self.shared.lock();
        sh.partials.clear();
        sh.core.reset();
    }
}

// ---------------------------------------------------------------- shared-engine fallback

/// Exclusive use of shared engines, by engine id.
#[derive(Default, Clone)]
pub struct EngineLeases(Arc<Mutex<HashSet<&'static str>>>);

/// Held while a session uses a shared engine; released on drop.
pub struct EngineLease {
    leases: EngineLeases,
    id: &'static str,
}

impl EngineLeases {
    pub fn try_acquire(&self, id: &'static str) -> Option<EngineLease> {
        if self.0.lock().insert(id) {
            Some(EngineLease { leases: self.clone(), id })
        } else {
            None
        }
    }

    pub fn is_leased(&self, id: &str) -> bool {
        self.0.lock().contains(id)
    }
}

impl Drop for EngineLease {
    fn drop(&mut self) {
        self.leases.0.lock().remove(self.id);
    }
}

/// Engines without a private session type: start/feed/end on the shared
/// engine, made safe by an exclusive lease.
pub struct SharedEngineSession {
    engine: Arc<dyn TranscriptionEngine>,
    _lease: EngineLease,
}

impl SharedEngineSession {
    pub fn new(engine: Arc<dyn TranscriptionEngine>, lease: EngineLease) -> Self {
        Self { engine, _lease: lease }
    }
}

#[async_trait]
impl StreamSession for SharedEngineSession {
    fn engine_id(&self) -> &'static str {
        self.engine.engine_id()
    }
    fn display_name(&self) -> String {
        self.engine.display_name()
    }
    fn streaming_type(&self) -> &'static str {
        self.engine.streaming_type()
    }
    fn is_cloud(&self) -> bool {
        self.engine.is_cloud()
    }

    async fn feed(&mut self, pcm: &[u8]) -> anyhow::Result<()> {
        self.engine.feed_audio(pcm).await
    }

    fn drain_partials(&mut self) -> Vec<PartialItem> {
        let (lc, lt) = self.engine.last_split();
        self.engine
            .drain_partials()
            .into_iter()
            .map(|p| match p {
                PartialItem::Text(text) => match (&lc, &lt) {
                    (Some(c), Some(t)) if join_words(&[c, t]) == text.trim() => {
                        PartialItem::Split { kind: None, text, confirmed: c.clone(), tentative: t.clone() }
                    }
                    _ => PartialItem::Split { kind: None, confirmed: String::new(), tentative: text.clone(), text },
                },
                split => split,
            })
            .collect()
    }

    async fn finish(&mut self, language: Option<&str>) -> anyhow::Result<String> {
        self.engine.end_session(language).await
    }

    async fn cancel(&mut self) {
        self.engine.cancel_session().await;
    }

    fn last_detected_language(&self) -> Option<String> {
        self.engine.last_detected_language()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job_text(core: &mut UtteranceCore, hyp: &str) -> Option<PartialItem> {
        let job = core.take_job().expect("job due");
        core.apply(&job, hyp)
    }

    #[test]
    fn confirmed_prefix_grows_over_redecodes_of_same_audio() {
        let mut core = UtteranceCore::new(RedecodeConfig::LOCAL);
        let script = ["the", "the quick", "the quick brown", "the quick brown fox", "the quick brown fox jumps"];
        let mut confirmed = Vec::new();
        for hyp in script {
            core.push(&vec![0u8; PCM_BYTES_PER_SEC]);
            let p = job_text(&mut core, hyp).expect("new split");
            confirmed.push(p.confirmed().unwrap().to_string());
        }
        assert_eq!(confirmed, ["", "the", "the quick", "the quick brown", "the quick brown fox"]);
        for w in confirmed.windows(2) {
            assert!(w[1].starts_with(&w[0]));
        }
    }

    #[test]
    fn no_job_until_a_step_of_new_audio() {
        let mut core = UtteranceCore::new(RedecodeConfig::LOCAL);
        core.push(&vec![0u8; PCM_BYTES_PER_SEC - 2]);
        assert!(core.take_job().is_none());
        core.push(&[0u8; 2]);
        let job = core.take_job().unwrap();
        assert_eq!(job.pcm.len(), PCM_BYTES_PER_SEC);
        assert!(core.take_job().is_none(), "nothing new");
    }

    #[test]
    fn decoded_span_is_capped_and_segment_committed() {
        let cfg = RedecodeConfig { step_bytes: 100, max_span_bytes: 300 };
        let mut core = UtteranceCore::new(cfg);
        for hyp in ["a", "a b", "a b c"] {
            core.push(&[0u8; 100]);
            job_text(&mut core, hyp);
        }
        core.push(&[0u8; 100]);
        let job = core.take_job().unwrap();
        assert!(job.pcm.len() <= 300);
        assert_eq!(core.committed_text(), "a b c");
        let p = core.apply(&job, "d").unwrap();
        assert_eq!(p.text(), "a b c d");
        assert!(p.confirmed().unwrap().starts_with("a b c"));
    }

    #[test]
    fn unchanged_split_is_not_reemitted() {
        let mut core = UtteranceCore::new(RedecodeConfig { step_bytes: 10, max_span_bytes: 1000 });
        core.push(&[0u8; 10]);
        assert!(job_text(&mut core, "hello world").is_some());
        core.push(&[0u8; 10]);
        assert!(job_text(&mut core, "hello world").is_some());
        core.push(&[0u8; 10]);
        assert!(job_text(&mut core, "hello world").is_none());
    }

    #[test]
    fn stale_job_ignored_after_segment_roll() {
        let mut core = UtteranceCore::new(RedecodeConfig { step_bytes: 10, max_span_bytes: 20 });
        core.push(&[0u8; 10]);
        let old = core.take_job().unwrap();
        core.push(&[0u8; 20]);
        let _new = core.take_job().unwrap();
        assert!(core.apply(&old, "late").is_none());
    }

    #[test]
    fn energy_gate() {
        assert!(!has_voice_energy(&vec![0u8; 3200]));
        let loud: Vec<u8> = (0..1600).flat_map(|i| (((i % 40) as i16 - 20) * 800).to_le_bytes()).collect();
        assert!(has_voice_energy(&loud));
    }

    #[test]
    fn leases_are_exclusive() {
        let l = EngineLeases::default();
        let a = l.try_acquire("sarvam").unwrap();
        assert!(l.try_acquire("sarvam").is_none());
        assert!(l.try_acquire("macos_native").is_some());
        drop(a);
        assert!(l.try_acquire("sarvam").is_some());
    }
}
