//! Small shared helpers.
use std::time::Instant;

/// Python `round(x, 1)` on elapsed milliseconds.
pub(crate) fn ms_since_1dp(t0: Instant) -> f64 {
    round1(t0.elapsed().as_secs_f64() * 1000.0)
}

pub(crate) fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub(crate) fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// First non-empty, trimmed value.
pub(crate) fn non_empty(v: Option<&str>) -> Option<String> {
    v.map(str::trim).filter(|s| !s.is_empty()).map(str::to_string)
}

/// Read an env var, trimmed; empty means unset.
pub(crate) fn env_non_empty(name: &str) -> Option<String> {
    std::env::var(name).ok().and_then(|v| non_empty(Some(&v)))
}

/// First `n` chars of a string (char-boundary safe), like Python `s[:n]`.
pub(crate) fn prefix_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Shared HTTP client (rustls). Per-request timeouts are set by callers.
pub(crate) fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}
