//! Port of `src/sarvam_realtime.py` (ST-2): Sarvam realtime streaming STT client.
//!
//! The batch endpoint (`saaras:v3`) cannot stream. Sarvam's realtime endpoint
//! (`saaras:v3-realtime`) returns partials as the user speaks. Wire field names
//! are parsed defensively ([`parse_realtime_message`]) because they still have
//! to be confirmed against Sarvam's current realtime docs before the live path
//! is enabled (`SARVAM_REALTIME=1`, default off). The transport is a trait so
//! tests run against an in-memory fake or a local websocket server.
use crate::util::env_non_empty;
use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt};
use serde::Serialize;
use serde_json::{json, Value};
use std::time::Duration;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message;

pub const SARVAM_REALTIME_URL_DEFAULT: &str = "wss://api.sarvam.ai/speech-to-text/ws";
pub const SARVAM_REALTIME_MODEL_DEFAULT: &str = "saaras:v3-realtime";

/// `SARVAM_REALTIME` in (1, true, on, yes). Default off.
pub fn realtime_enabled() -> bool {
    std::env::var("SARVAM_REALTIME")
        .map(|v| matches!(v.trim().to_lowercase().as_str(), "1" | "true" | "on" | "yes"))
        .unwrap_or(false)
}

pub fn realtime_url() -> String {
    env_non_empty("SARVAM_REALTIME_URL").unwrap_or_else(|| SARVAM_REALTIME_URL_DEFAULT.to_string())
}

pub fn realtime_model() -> String {
    env_non_empty("SARVAM_REALTIME_MODEL").unwrap_or_else(|| SARVAM_REALTIME_MODEL_DEFAULT.to_string())
}

/// Normalised realtime event: `{type, text, confirmed, tentative}`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RealtimeEvent {
    #[serde(rename = "type")]
    pub kind: String,
    pub text: String,
    pub confirmed: String,
    pub tentative: String,
}

impl RealtimeEvent {
    pub fn is_final(&self) -> bool {
        self.kind == "final"
    }
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// Python `str(a or b or "")`.
fn py_or_str(a: Option<&Value>, b: Option<&Value>) -> String {
    let pick = if truthy(a) { a } else if truthy(b) { b } else { None };
    match pick {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(true)) => "True".into(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

fn first_text(msg: &serde_json::Map<String, Value>) -> String {
    for key in ["text", "transcript", "transcription", "partial"] {
        if let Some(Value::String(s)) = msg.get(key) {
            if !s.trim().is_empty() {
                return s.clone();
            }
        }
    }
    if let Some(Value::Object(data)) = msg.get("data") {
        for key in ["text", "transcript", "partial"] {
            if let Some(Value::String(s)) = data.get(key) {
                if !s.trim().is_empty() {
                    return s.clone();
                }
            }
        }
    }
    String::new()
}

/// Normalise one realtime message (JSON object, or a JSON string) or `None`.
pub fn parse_realtime_message(msg: &Value) -> Option<RealtimeEvent> {
    let owned;
    let obj = match msg {
        Value::Object(o) => o,
        Value::String(s) => {
            owned = serde_json::from_str::<Value>(s).ok()?;
            owned.as_object()?
        }
        _ => return None,
    };
    // Control events (vad.speech_start / vad.speech_end) carry no text.
    let event_name = py_or_str(obj.get("event"), obj.get("type")).to_lowercase();
    if event_name.starts_with("vad.") {
        return None;
    }
    let text = first_text(obj);
    if text.is_empty() {
        return None;
    }
    let kind_field = py_or_str(obj.get("type"), obj.get("event")).to_lowercase();
    let is_final = truthy(obj.get("is_final")) || kind_field.contains("final") || kind_field.contains("end");
    let confirmed = match obj.get("confirmed") {
        Some(Value::String(s)) => s.clone(),
        _ => if is_final { text.clone() } else { String::new() },
    };
    let tentative = match obj.get("tentative") {
        Some(Value::String(s)) => s.clone(),
        _ => if is_final { String::new() } else { text.clone() },
    };
    Some(RealtimeEvent {
        kind: if is_final { "final".into() } else { "partial".into() },
        text,
        confirmed,
        tentative,
    })
}

/// Outgoing frame.
#[derive(Debug, Clone, PartialEq)]
pub enum WsFrame {
    Text(String),
    Binary(Vec<u8>),
}

/// Transport contract (mirrors the Python duck type):
/// `send(frame)`, `recv() -> Some(message) | None (no message yet)`, `close()`.
/// Non-JSON or binary incoming frames come back as `Some(Value::Null)` (skipped).
#[async_trait]
pub trait RealtimeTransport: Send {
    async fn send(&mut self, frame: WsFrame) -> anyhow::Result<()>;
    async fn recv(&mut self) -> anyhow::Result<Option<Value>>;
    async fn close(&mut self) -> anyhow::Result<()>;
}

type WsStream = tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

/// Real websocket transport (tokio-tungstenite, rustls). Connects lazily on first use,
/// sends the key only in the `api-subscription-key` header.
pub struct WsTransport {
    url: String,
    api_key: String,
    recv_timeout: Duration,
    ws: Option<WsStream>,
}

impl WsTransport {
    pub fn new(url: &str, api_key: &str) -> Self {
        Self { url: url.to_string(), api_key: api_key.to_string(), recv_timeout: Duration::from_millis(50), ws: None }
    }

    async fn ensure(&mut self) -> anyhow::Result<&mut WsStream> {
        if self.ws.is_none() {
            let mut req = self.url.as_str().into_client_request()?;
            let hv = HeaderValue::from_str(&self.api_key).map_err(|_| anyhow::anyhow!("invalid characters in Sarvam API key"))?;
            req.headers_mut().insert("api-subscription-key", hv);
            let (ws, _resp) = tokio_tungstenite::connect_async(req)
                .await
                .map_err(|e| anyhow::anyhow!("Sarvam realtime connect failed: {e}"))?;
            self.ws = Some(ws);
        }
        Ok(self.ws.as_mut().expect("websocket set above"))
    }
}

#[async_trait]
impl RealtimeTransport for WsTransport {
    async fn send(&mut self, frame: WsFrame) -> anyhow::Result<()> {
        let ws = self.ensure().await?;
        let msg = match frame {
            WsFrame::Text(t) => Message::Text(t),
            WsFrame::Binary(b) => Message::Binary(b),
        };
        ws.send(msg).await?;
        Ok(())
    }

    async fn recv(&mut self) -> anyhow::Result<Option<Value>> {
        let timeout = self.recv_timeout;
        let ws = self.ensure().await?;
        match tokio::time::timeout(timeout, ws.next()).await {
            Err(_) => Ok(None),
            Ok(None) => Ok(None),
            Ok(Some(Err(_))) => Ok(None),
            Ok(Some(Ok(Message::Text(t)))) => Ok(Some(serde_json::from_str(&t).unwrap_or(Value::Null))),
            Ok(Some(Ok(Message::Close(_)))) => Ok(None),
            Ok(Some(Ok(_))) => Ok(Some(Value::Null)),
        }
    }

    async fn close(&mut self) -> anyhow::Result<()> {
        if let Some(mut ws) = self.ws.take() {
            let _ = ws.close(None).await;
        }
        Ok(())
    }
}

/// One realtime STT session over a transport.
pub struct SarvamRealtimeSession {
    api_key: String,
    pub url: String,
    pub model: String,
    pub language: String,
    pub vad_silence_ms: Option<u32>,
    transport: Option<Box<dyn RealtimeTransport>>,
    started: bool,
    final_text: String,
}

impl SarvamRealtimeSession {
    pub fn new(
        api_key: &str,
        url: Option<&str>,
        model: Option<&str>,
        language: &str,
        transport: Option<Box<dyn RealtimeTransport>>,
        vad_silence_ms: Option<u32>,
    ) -> Self {
        Self {
            api_key: api_key.to_string(),
            url: url.map(str::to_string).filter(|s| !s.is_empty()).unwrap_or_else(realtime_url),
            model: model.map(str::to_string).filter(|s| !s.is_empty()).unwrap_or_else(realtime_model),
            language: if language.is_empty() { "hi-IN".into() } else { language.to_string() },
            vad_silence_ms,
            transport,
            started: false,
            final_text: String::new(),
        }
    }

    pub fn started(&self) -> bool {
        self.started
    }

    pub async fn start(&mut self) -> anyhow::Result<()> {
        if self.transport.is_none() {
            self.transport = Some(Box::new(WsTransport::new(&self.url, &self.api_key)));
        }
        let mut config = json!({
            "type": "config",
            "model": self.model,
            "language_code": self.language,
            "sample_rate": 16000,
        });
        if let Some(ms) = self.vad_silence_ms {
            config["vad_silence_ms"] = json!(ms);
        }
        if let Some(t) = self.transport.as_mut() {
            // Best-effort handshake frame; the transport may ignore it.
            let _ = t.send(WsFrame::Text(config.to_string())).await;
        }
        self.started = true;
        Ok(())
    }

    pub async fn send_pcm(&mut self, chunk: &[u8]) -> anyhow::Result<()> {
        if !self.started || chunk.is_empty() {
            return Ok(());
        }
        if let Some(t) = self.transport.as_mut() {
            t.send(WsFrame::Binary(chunk.to_vec())).await?;
        }
        Ok(())
    }

    /// Drain all currently available messages into normalised events.
    pub async fn poll(&mut self) -> Vec<RealtimeEvent> {
        let mut out = Vec::new();
        if !self.started {
            return out;
        }
        let Some(t) = self.transport.as_mut() else { return out };
        loop {
            let raw = match t.recv().await {
                Ok(Some(v)) => v,
                Ok(None) | Err(_) => break,
            };
            let Some(ev) = parse_realtime_message(&raw) else { continue };
            if ev.is_final() {
                self.final_text = ev.text.clone();
            }
            out.push(ev);
        }
        out
    }

    /// Signal end of audio, drain remaining events, return the final text.
    pub async fn finish(&mut self) -> String {
        if !self.started {
            return self.final_text.clone();
        }
        if let Some(t) = self.transport.as_mut() {
            let _ = t.send(WsFrame::Text(json!({"type": "flush"}).to_string())).await;
        }
        for ev in self.poll().await {
            if ev.is_final() {
                self.final_text = ev.text;
            }
        }
        if let Some(t) = self.transport.as_mut() {
            let _ = t.close().await;
        }
        self.started = false;
        self.final_text.clone()
    }
}
