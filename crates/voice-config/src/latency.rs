//! Port of `src/latency.py` (P1-8): per-stage latency spans and budget targets.
//!
//! Budgets are documented targets for local engines. Nothing is ever gated on them.

use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, VecDeque};
use std::time::Instant;

pub const FIRST_PARTIAL_MS_LOCAL: f64 = 500.0;
pub const TRANSCRIBE_MS_LOCAL: f64 = 2000.0;
pub const CORRECT_MS_LOCAL: f64 = 50.0;
pub const TOTAL_MS_LOCAL: f64 = 2500.0;

pub const LATENCY_BUDGETS: [(&str, f64); 4] = [
    ("first_partial_ms_local", FIRST_PARTIAL_MS_LOCAL),
    ("transcribe_ms_local", TRANSCRIBE_MS_LOCAL),
    ("correct_ms_local", CORRECT_MS_LOCAL),
    ("total_ms_local", TOTAL_MS_LOCAL),
];

pub const STAGES: [&str; 6] = [
    "capture_ms",
    "vad_ms",
    "transcribe_ms",
    "correct_ms",
    "total_ms",
    "first_partial_ms",
];

pub const MAX_SAMPLES: usize = 100;
pub const LAST_N: usize = 20;
const MAX_SESSIONS: usize = 1000;

pub fn budgets_json() -> Value {
    let mut m = Map::new();
    for (k, v) in LATENCY_BUDGETS {
        m.insert(k.to_string(), json!(v));
    }
    Value::Object(m)
}

/// Elapsed ms since `t0`, rounded to 0.1, never negative.
pub fn ms_since(t0: Instant) -> f64 {
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    (ms.max(0.0) * 10.0).round() / 10.0
}

/// Span recorder for one request's stages.
#[derive(Debug, Default)]
pub struct StageTimer {
    starts: HashMap<String, Instant>,
    pub spans: Map<String, Value>,
}

impl StageTimer {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn start(&mut self, stage: &str) -> Instant {
        let t = Instant::now();
        self.starts.insert(stage.to_string(), t);
        t
    }
    pub fn stop(&mut self, stage: &str) -> f64 {
        match self.starts.remove(stage) {
            Some(t0) => {
                let e = ms_since(t0);
                self.spans.insert(stage.to_string(), json!(e));
                e
            }
            None => 0.0,
        }
    }
    pub fn set(&mut self, stage: &str, ms: f64) {
        self.spans.insert(stage.to_string(), json!(ms));
    }
}

#[derive(Default)]
struct Inner {
    samples: HashMap<&'static str, VecDeque<f64>>,
    count: u64,
    session_start: indexmap_lite::OrderedMap<Instant>,
    session_first_partial: HashMap<String, f64>,
}

/// Process-wide store of per-stage durations and first-partial bookkeeping.
#[derive(Default)]
pub struct LatencyTracker {
    inner: Mutex<Inner>,
}

fn p50(buf: &VecDeque<f64>) -> Option<f64> {
    if buf.is_empty() {
        return None;
    }
    let mut v: Vec<f64> = buf.iter().copied().collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(v[v.len() / 2])
}

impl LatencyTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Store one request's timings (non-numeric, boolean and negative values are ignored).
    pub fn record(&self, timings: &Map<String, Value>) {
        let mut g = self.inner.lock();
        g.count += 1;
        for stage in STAGES {
            if let Some(v) = timings.get(stage) {
                if v.is_boolean() {
                    continue;
                }
                if let Some(f) = v.as_f64() {
                    if f >= 0.0 {
                        let buf = g.samples.entry(stage).or_default();
                        buf.push_back(f);
                        while buf.len() > MAX_SAMPLES {
                            buf.pop_front();
                        }
                    }
                }
            }
        }
    }

    pub fn snapshot(&self) -> Value {
        let g = self.inner.lock();
        let mut last = Map::new();
        let mut med = Map::new();
        let mut last_n = Map::new();
        for stage in STAGES {
            if let Some(buf) = g.samples.get(stage) {
                if buf.is_empty() {
                    continue;
                }
                last.insert(stage.into(), json!(buf.back().copied().unwrap_or(0.0)));
                if let Some(m) = p50(buf) {
                    med.insert(stage.into(), json!(m));
                }
                let skip = buf.len().saturating_sub(LAST_N);
                let tail: Vec<f64> = buf.iter().skip(skip).copied().collect();
                last_n.insert(stage.into(), json!(tail));
            }
        }
        json!({"count": g.count, "last": last, "p50": med, "last_n": last_n})
    }

    pub fn reset(&self) {
        *self.inner.lock() = Inner::default();
    }

    /// Stamp a session's first-chunk arrival (idempotent).
    pub fn session_chunk(&self, session_id: &str) {
        if session_id.is_empty() {
            return;
        }
        let mut g = self.inner.lock();
        if g.session_start.len() >= MAX_SESSIONS && !g.session_start.contains(session_id) {
            g.session_start.pop_first();
        }
        if !g.session_start.contains(session_id) {
            g.session_start.insert(session_id.to_string(), Instant::now());
        }
    }

    /// Latch first-chunk to first-partial latency once per session.
    pub fn note_partial(&self, session_id: &str) -> Option<f64> {
        if session_id.is_empty() {
            return None;
        }
        let mut g = self.inner.lock();
        if let Some(v) = g.session_first_partial.get(session_id) {
            return Some(*v);
        }
        let t0 = *g.session_start.get(session_id)?;
        let e = ms_since(t0);
        g.session_first_partial.insert(session_id.to_string(), e);
        Some(e)
    }

    pub fn get_first_partial(&self, session_id: &str) -> Option<f64> {
        self.inner.lock().session_first_partial.get(session_id).copied()
    }

    pub fn reset_session(&self, session_id: &str) {
        let mut g = self.inner.lock();
        g.session_start.remove(session_id);
        g.session_first_partial.remove(session_id);
    }
}

/// Tiny insertion-ordered map so the oldest session is evicted first,
/// matching Python dict order semantics.
mod indexmap_lite {
    use std::collections::{HashMap, VecDeque};

    #[derive(Debug)]
    pub struct OrderedMap<V> {
        map: HashMap<String, V>,
        order: VecDeque<String>,
    }
    impl<V> Default for OrderedMap<V> {
        fn default() -> Self {
            Self { map: HashMap::new(), order: VecDeque::new() }
        }
    }
    impl<V> OrderedMap<V> {
        pub fn len(&self) -> usize {
            self.map.len()
        }
        pub fn contains(&self, k: &str) -> bool {
            self.map.contains_key(k)
        }
        pub fn get(&self, k: &str) -> Option<&V> {
            self.map.get(k)
        }
        pub fn insert(&mut self, k: String, v: V) {
            if self.map.insert(k.clone(), v).is_none() {
                self.order.push_back(k);
            }
        }
        pub fn remove(&mut self, k: &str) {
            if self.map.remove(k).is_some() {
                self.order.retain(|x| x != k);
            }
        }
        pub fn pop_first(&mut self) {
            while let Some(k) = self.order.pop_front() {
                if self.map.remove(&k).is_some() {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_and_snapshot() {
        let t = LatencyTracker::new();
        let mut m = Map::new();
        m.insert("transcribe_ms".into(), json!(10.0));
        m.insert("correct_ms".into(), json!(true));
        m.insert("total_ms".into(), json!(-1.0));
        t.record(&m);
        let mut m2 = Map::new();
        m2.insert("transcribe_ms".into(), json!(30.0));
        t.record(&m2);
        let s = t.snapshot();
        assert_eq!(s["count"], 2);
        assert_eq!(s["last"]["transcribe_ms"], 30.0);
        assert_eq!(s["p50"]["transcribe_ms"], 30.0);
        assert!(s["last"].get("correct_ms").is_none());
        assert!(s["last"].get("total_ms").is_none());
    }

    #[test]
    fn first_partial_latches_once() {
        let t = LatencyTracker::new();
        assert!(t.note_partial("s1").is_none());
        t.session_chunk("s1");
        let a = t.note_partial("s1").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let b = t.note_partial("s1").unwrap();
        assert_eq!(a, b);
        t.reset_session("s1");
        assert!(t.get_first_partial("s1").is_none());
    }

    #[test]
    fn ring_is_bounded() {
        let t = LatencyTracker::new();
        for i in 0..250 {
            let mut m = Map::new();
            m.insert("total_ms".into(), json!(i as f64));
            t.record(&m);
        }
        let s = t.snapshot();
        assert_eq!(s["last_n"]["total_ms"].as_array().unwrap().len(), LAST_N);
        assert_eq!(s["last"]["total_ms"], 249.0);
    }
}
