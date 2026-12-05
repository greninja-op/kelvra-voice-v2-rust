//! Port of `src/mobile_relay.py`: best-effort POST of one transcript event to
//! the bench MobileBridge at `{cli_workflow_url}/api/mobile/transcript`.
//!
//! Gated by `config.mobile_relay` (`KELVRA_MOBILE_RELAY`, default off). Never
//! returns an error: a dead bench must not disturb streaming.

use std::time::Duration;

use serde_json::{json, Value};
use voice_config::Config;

use crate::partials_stream::StreamEvent;

pub const DEFAULT_TIMEOUT: Duration = Duration::from_millis(500);
pub const TRANSCRIPT_PATH: &str = "/api/mobile/transcript";

/// Python `build_payload`: the shared ST-1 event shape.
pub fn build_payload(event: &Value) -> Value {
    let get = |k: &str, default: Value| event.get(k).cloned().unwrap_or(default);
    json!({
        "type": get("type", json!("partial")),
        "session": get("session", Value::Null),
        "text": get("text", json!("")),
        "confirmed": get("confirmed", json!("")),
        "tentative": get("tentative", json!("")),
        "seq": get("seq", Value::Null),
        "engine": get("engine", json!("")),
    })
}

#[derive(Clone)]
pub struct MobileRelay {
    enabled: bool,
    bench_url: String,
    timeout: Duration,
    http: reqwest::Client,
}

impl MobileRelay {
    pub fn new(enabled: bool, bench_url: impl Into<String>) -> Self {
        Self { enabled, bench_url: bench_url.into(), timeout: DEFAULT_TIMEOUT, http: reqwest::Client::new() }
    }

    /// `enabled = config.mobile_relay`, bench = `config.cli_workflow_url`.
    pub fn from_config(config: &Config) -> Self {
        Self::new(config.mobile_relay, config.cli_workflow_url.clone())
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Python `enabled()`.
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Full target URL (trailing slashes on the base are dropped).
    pub fn target_url(&self) -> String {
        format!("{}{}", self.bench_url.trim_end_matches('/'), TRANSCRIPT_PATH)
    }

    /// Python `relay_transcript_event`: true only when the bench answered
    /// with a status below 400. Disabled relay or a non-object event gives
    /// false with no request made.
    pub async fn relay_transcript_event(&self, event: &Value) -> bool {
        if !self.enabled || !event.is_object() {
            return false;
        }
        let payload = build_payload(event);
        match self.http.post(self.target_url()).json(&payload).timeout(self.timeout).send().await {
            Ok(resp) => resp.status().as_u16() < 400,
            Err(e) => {
                tracing::debug!("mobile relay skipped: {}", e.without_url());
                false
            }
        }
    }

    pub async fn relay_event(&self, event: &StreamEvent) -> bool {
        self.relay_transcript_event(&event.to_value()).await
    }

    /// Fire and forget (Python `asyncio.create_task(_relay_transcript(event))`).
    /// Does nothing when disabled. Must be called inside a tokio runtime.
    pub fn spawn_relay(&self, event: &StreamEvent) {
        if !self.enabled {
            return;
        }
        let me = self.clone();
        let value = event.to_value();
        tokio::spawn(async move {
            me.relay_transcript_event(&value).await;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_http::{dead_url, StubResponse, StubServer};

    #[tokio::test]
    async fn test_disabled_by_default() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::for_dirs(tmp.path(), &tmp.path().join("data"));
        cfg.mobile_relay = false;
        let stub = StubServer::start(vec![StubResponse::json(200, "{}")]).await;
        cfg.cli_workflow_url = stub.base();
        let relay = MobileRelay::from_config(&cfg);
        assert!(!relay.enabled());
        assert!(!relay.relay_transcript_event(&json!({"type": "partial", "text": "x"})).await);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(stub.requests().is_empty());
    }

    #[tokio::test]
    async fn test_enabled_posts_and_succeeds() {
        let stub = StubServer::start(vec![StubResponse::json(200, "{}")]).await;
        let relay = MobileRelay::new(true, format!("{}/", stub.base()));
        let event = json!({"type": "final", "session": "s", "text": "hi", "confirmed": "hi", "tentative": "",
                           "seq": 9, "engine": "Windows Local"});
        assert!(relay.relay_transcript_event(&event).await);
        assert_eq!(relay.target_url(), format!("{}/api/mobile/transcript", stub.base()));
        let reqs = stub.requests();
        assert_eq!(reqs.len(), 1);
        assert!(reqs[0].head.starts_with("POST /api/mobile/transcript "));
        let payload: Value = serde_json::from_str(&reqs[0].body).unwrap();
        assert_eq!(payload["type"], "final");
        assert_eq!(payload["confirmed"], "hi");
        assert_eq!(payload["seq"], 9);
    }

    #[tokio::test]
    async fn test_server_error_returns_false() {
        let stub = StubServer::start(vec![StubResponse::json(500, "{}")]).await;
        let relay = MobileRelay::new(true, stub.base());
        assert!(!relay.relay_transcript_event(&json!({"type": "partial", "text": "x"})).await);
    }

    #[tokio::test]
    async fn test_exception_is_swallowed() {
        let relay = MobileRelay::new(true, dead_url());
        assert!(!relay.relay_transcript_event(&json!({"type": "partial", "text": "x"})).await);
        assert!(!relay.relay_transcript_event(&json!("not a dict")).await);
    }

    #[tokio::test]
    async fn timeout_is_half_a_second() {
        let stub = StubServer::start(vec![StubResponse::hang(Duration::from_secs(3))]).await;
        let relay = MobileRelay::new(true, stub.base());
        let t0 = std::time::Instant::now();
        assert!(!relay.relay_transcript_event(&json!({"type": "partial", "text": "x"})).await);
        assert!(t0.elapsed() < Duration::from_millis(2500));
    }

    #[tokio::test]
    async fn spawn_relay_posts_stream_event() {
        let stub = StubServer::start(vec![StubResponse::json(200, "{}")]).await;
        let relay = MobileRelay::new(true, stub.base());
        let ev = crate::partials_stream::make_event("s", 1, "partial", "a b", "e", Some("a"), Some("b"));
        relay.spawn_relay(&ev);
        for _ in 0..100 {
            if !stub.requests().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let payload: Value = serde_json::from_str(&stub.requests()[0].body).unwrap();
        assert_eq!(
            payload,
            json!({"type": "partial", "session": "s", "text": "a b", "confirmed": "a", "tentative": "b", "seq": 1, "engine": "e"})
        );
    }

    #[test]
    fn test_build_payload_shape() {
        let p = build_payload(&json!({"type": "partial", "session": "s", "text": "a b", "confirmed": "a",
                                      "tentative": "b", "seq": 2, "engine": "e", "timestamp": 1.0}));
        assert_eq!(
            p,
            json!({"type": "partial", "session": "s", "text": "a b", "confirmed": "a", "tentative": "b", "seq": 2, "engine": "e"})
        );
        assert_eq!(
            build_payload(&json!({})),
            json!({"type": "partial", "session": null, "text": "", "confirmed": "", "tentative": "", "seq": null, "engine": ""})
        );
    }
}
