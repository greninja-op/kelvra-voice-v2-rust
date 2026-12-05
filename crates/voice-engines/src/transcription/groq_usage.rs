//! Port of `src/transcription/groq_usage.py`: persistent daily Groq usage and
//! live rate-limit quota parsed from Groq response headers.
//! Stored at `<data_dir>/groq_usage.json` (same shape as Python).
use crate::util::{round1, round2};
use chrono::{Duration as ChronoDuration, Local, NaiveDate};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DayUsage {
    #[serde(default)]
    pub requests: i64,
    #[serde(default)]
    pub audio_seconds: f64,
    #[serde(default)]
    pub words: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LiveQuota {
    pub limit_audio_seconds: i64,
    pub remaining_audio_seconds: i64,
    pub limit_requests: i64,
    pub remaining_requests: i64,
    pub reset_audio: String,
    pub reset_requests: String,
    pub last_updated: f64,
}

impl Default for LiveQuota {
    fn default() -> Self {
        Self {
            limit_audio_seconds: 7200,
            remaining_audio_seconds: 7200,
            limit_requests: 1440,
            remaining_requests: 1440,
            reset_audio: "1h0m".into(),
            reset_requests: "1m".into(),
            last_updated: 0.0,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UsageData {
    pub daily: BTreeMap<String, DayUsage>,
    pub live_quota: LiveQuota,
}

pub struct GroqUsageTracker {
    data_file: PathBuf,
    data: Mutex<UsageData>,
}

fn now_epoch() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

impl GroqUsageTracker {
    pub fn new(data_file: &Path) -> Self {
        let data = Self::load(data_file);
        Self { data_file: data_file.to_path_buf(), data: Mutex::new(data) }
    }

    /// `<data_dir>/groq_usage.json`
    pub fn in_data_dir(data_dir: &Path) -> Self {
        let _ = std::fs::create_dir_all(data_dir);
        Self::new(&data_dir.join("groq_usage.json"))
    }

    fn load(path: &Path) -> UsageData {
        let Ok(text) = std::fs::read_to_string(path) else { return UsageData::default() };
        match serde_json::from_str::<UsageData>(&text) {
            Ok(d) => d,
            Err(e) => {
                tracing::warn!("Could not load Groq usage file, resetting: {e}");
                UsageData::default()
            }
        }
    }

    fn save(&self, data: &UsageData) {
        match serde_json::to_string_pretty(data) {
            Ok(s) => {
                if let Err(e) = std::fs::write(&self.data_file, s) {
                    tracing::error!("Could not save Groq usage: {e}");
                }
            }
            Err(e) => tracing::error!("Could not save Groq usage: {e}"),
        }
    }

    fn today() -> NaiveDate {
        Local::now().date_naive()
    }

    /// Record one completed request. Header names are matched case-insensitively.
    pub fn record_request(&self, audio_seconds: f64, word_count: i64, headers: Option<&HashMap<String, String>>) {
        self.record_request_on(Self::today(), audio_seconds, word_count, headers)
    }

    pub fn record_request_on(&self, day: NaiveDate, audio_seconds: f64, word_count: i64, headers: Option<&HashMap<String, String>>) {
        let mut d = self.data.lock();
        let entry = d.daily.entry(day.format("%Y-%m-%d").to_string()).or_default();
        entry.requests += 1;
        entry.audio_seconds = round2(entry.audio_seconds + audio_seconds.max(0.1));
        entry.words += word_count.max(1);
        if let Some(h) = headers {
            let h: HashMap<String, String> = h.iter().map(|(k, v)| (k.to_lowercase(), v.clone())).collect();
            let q = &mut d.live_quota;
            let as_float_int = |v: &String| v.trim().parse::<f64>().ok().map(|f| f.trunc() as i64);
            let as_int = |v: &String| v.trim().parse::<i64>().ok();
            if let Some(v) = h.get("x-ratelimit-limit-audio-seconds").and_then(as_float_int) {
                q.limit_audio_seconds = v;
            }
            if let Some(v) = h.get("x-ratelimit-remaining-audio-seconds").and_then(as_float_int) {
                q.remaining_audio_seconds = v;
            }
            if let Some(v) = h.get("x-ratelimit-limit-requests").and_then(as_int) {
                q.limit_requests = v;
            }
            if let Some(v) = h.get("x-ratelimit-remaining-requests").and_then(as_int) {
                q.remaining_requests = v;
            }
            if let Some(v) = h.get("x-ratelimit-reset-audio-seconds") {
                q.reset_audio = v.clone();
            }
            if let Some(v) = h.get("x-ratelimit-reset-requests") {
                q.reset_requests = v.clone();
            }
            q.last_updated = now_epoch();
        }
        let snapshot = d.clone();
        drop(d);
        self.save(&snapshot);
    }

    /// `GET /api/transcription/groq/usage?days=N` body.
    pub fn get_summary(&self, days: i64) -> Value {
        self.get_summary_on(Self::today(), days)
    }

    pub fn get_summary_on(&self, today: NaiveDate, days: i64) -> Value {
        let d = self.data.lock();
        let today_str = today.format("%Y-%m-%d").to_string();
        let td = d.daily.get(&today_str).cloned().unwrap_or_default();
        let mut history = Vec::new();
        let mut i = days - 1;
        while i >= 0 {
            let day = today - ChronoDuration::days(i);
            let ds = day.format("%Y-%m-%d").to_string();
            let e = d.daily.get(&ds).cloned().unwrap_or_default();
            history.push(json!({
                "date": ds,
                "label": day.format("%a %d").to_string(),
                "requests": e.requests,
                "audio_seconds": round1(e.audio_seconds),
                "audio_minutes": round1(e.audio_seconds / 60.0),
                "words": e.words,
                "is_today": ds == today_str,
            }));
            i -= 1;
        }
        let q = &d.live_quota;
        let limit_sec = q.limit_audio_seconds.max(1);
        let rem_sec = limit_sec.min(q.remaining_audio_seconds.max(0));
        let used_sec = limit_sec - rem_sec;
        let pct_rem = round1(rem_sec as f64 / limit_sec as f64 * 100.0);
        json!({
            "today": {
                "requests": td.requests,
                "audio_seconds": round1(td.audio_seconds),
                "audio_minutes": round2(td.audio_seconds / 60.0),
                "words": td.words,
            },
            "quota": {
                "limit_audio_seconds": limit_sec,
                "remaining_audio_seconds": rem_sec,
                "used_audio_seconds": used_sec,
                "quota_percent_remaining": pct_rem,
                "limit_requests": q.limit_requests,
                "remaining_requests": q.remaining_requests,
                "reset_audio": q.reset_audio,
                "last_updated": q.last_updated,
            },
            "daily_history": history,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_usage_and_quota_headers_and_persists() {
        let dir = tempfile::tempdir().unwrap();
        let t = GroqUsageTracker::in_data_dir(dir.path());
        let mut h = HashMap::new();
        h.insert("X-RateLimit-Limit-Audio-Seconds".to_string(), "7200.0".to_string());
        h.insert("x-ratelimit-remaining-audio-seconds".to_string(), "3600.9".to_string());
        h.insert("x-ratelimit-remaining-requests".to_string(), "not-a-number".to_string());
        h.insert("x-ratelimit-reset-requests".to_string(), "30s".to_string());
        let day = NaiveDate::from_ymd_opt(2026, 3, 10).unwrap();
        t.record_request_on(day, 2.5, 4, Some(&h));
        t.record_request_on(day, 0.0, 0, None);
        let s = t.get_summary_on(day, 3);
        assert_eq!(s["today"]["requests"], 2);
        assert_eq!(s["today"]["audio_seconds"], 2.6);
        assert_eq!(s["today"]["words"], 5);
        assert_eq!(s["quota"]["remaining_audio_seconds"], 3600);
        assert_eq!(s["quota"]["used_audio_seconds"], 3600);
        assert_eq!(s["quota"]["quota_percent_remaining"], 50.0);
        assert_eq!(s["quota"]["remaining_requests"], 1440);
        let hist = s["daily_history"].as_array().unwrap();
        assert_eq!(hist.len(), 3);
        assert_eq!(hist[2]["is_today"], true);
        assert_eq!(hist[2]["date"], "2026-03-10");
        assert_eq!(hist[2]["label"], "Tue 10");
        let reloaded = GroqUsageTracker::in_data_dir(dir.path());
        assert_eq!(reloaded.get_summary_on(day, 1)["today"]["requests"], 2);
    }
}
