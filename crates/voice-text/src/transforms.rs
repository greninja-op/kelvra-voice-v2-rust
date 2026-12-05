//! Port of `src/transforms.py` (`POST /api/transforms/apply`).
//!
//! Uses Groq when a key is available, otherwise (or on any Groq failure) the
//! deterministic heuristics. Like the Python service, this engine does not
//! check local-only mode: Python's `TransformsEngine` has no such check, and
//! the route does not add one. See the crate report for that finding.

use std::sync::Arc;
use std::time::Duration;

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::llm::{message_content, ApiKeySource, GroqChat, GROQ_MODEL};
use crate::pytext::{capitalize, ends_with_any, py_round, split_ws, word_count};

pub const TRANSFORM_TIMEOUT: Duration = Duration::from_secs(8);

/// Body of `POST /api/transforms/apply`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TransformApplyRequest {
    pub text: String,
    #[serde(default = "default_transform")]
    pub transform: String,
}

fn default_transform() -> String {
    "concise".to_string()
}

static FILLER: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)\b(um+|uh+|like,\s*|you know,\s*|basically,\s*|literally,\s*|actually,\s*)\b").unwrap()
});
static SENT: Lazy<Regex> = Lazy::new(|| Regex::new(r"[.!?]+").unwrap());
static SENT_NL: Lazy<Regex> = Lazy::new(|| Regex::new(r"[.!?\n]+").unwrap());
static TASK_LEAD: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)^(we need to|i will|let's|need to|please)\s*").unwrap());

fn prompt_for(transform_type: &str) -> &'static str {
    match transform_type {
        "action_items" => "Extract all actionable tasks, deliverables, and assignments from the text into a clean Markdown checklist using '- [ ] Task'. Output ONLY the checklist.",
        "summary" => "Create a clear, high-level executive summary (2-3 sentences max) capturing the core intent. Output ONLY the summary.",
        "grammar" => "Fix all grammar, punctuation, sentence fragments, and awkward phrasing to make it flow smoothly and professionally. Output ONLY the corrected text.",
        "slack" => "Rephrase this into a friendly, clear, and modern Slack / team message with clean structure and natural warmth. Output ONLY the message.",
        "email" => "Format this into a professional email with a clear Subject line, formal greeting, structured body paragraphs, and a professional sign-off. Output ONLY the email.",
        "code" => "Transform this into a clean Markdown technical specification or code docstring with bulleted requirements. Output ONLY the technical format.",
        _ => "Condense the following text to be concise, direct, and punchy while preserving all key information. Output ONLY the concise text, no preamble or quotes.",
    }
}

fn sentences(pat: &Regex, text: &str) -> Vec<String> {
    pat.split(text).map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()
}

fn result(original: &str, transformed: &str, transform_type: &str) -> Value {
    let ow = word_count(original);
    let tw = word_count(transformed);
    let reduction = if ow > 0 { py_round(((ow as f64 - tw as f64) / ow as f64) * 100.0, 1) } else { 0.0 };
    json!({
        "original": original,
        "transformed": transformed,
        "transform_type": transform_type,
        "stats": {"original_words": ow, "transformed_words": tw, "reduction_pct": reduction},
    })
}

pub struct TransformsEngine {
    keys: Arc<dyn ApiKeySource>,
    llm: GroqChat,
}

impl TransformsEngine {
    pub fn new(keys: Arc<dyn ApiKeySource>, llm: GroqChat) -> Self {
        Self { keys, llm }
    }

    /// Python `transform(text, transform_type)`.
    pub async fn transform(&self, text: &str, transform_type: &str) -> Value {
        let text = text.trim();
        if text.is_empty() {
            return json!({
                "original": "",
                "transformed": "",
                "transform_type": transform_type,
                "stats": {"original_words": 0, "transformed_words": 0, "reduction_pct": 0},
            });
        }
        if let Some(key) = self.keys.groq_key() {
            match self.transform_with_groq(text, transform_type, &key).await {
                Ok(Some(res)) => return res,
                Ok(None) => {}
                Err(e) => tracing::warn!("Groq transform failed, falling back to heuristics: {e}"),
            }
        }
        Self::transform_heuristically(text, transform_type)
    }

    async fn transform_with_groq(&self, text: &str, transform_type: &str, key: &str) -> Result<Option<Value>, String> {
        let body = json!({
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": prompt_for(transform_type)},
                {"role": "user", "content": text},
            ],
            "temperature": 0.2,
        });
        let Some(data) = self.llm.post(key, &body, TRANSFORM_TIMEOUT).await? else {
            return Ok(None);
        };
        let content = message_content(&data).ok_or("malformed Groq response")?;
        Ok(Some(result(text, content.trim(), transform_type)))
    }

    /// Python `_transform_heuristically` (offline rules).
    pub fn transform_heuristically(text: &str, transform_type: &str) -> Value {
        let transformed = match transform_type {
            "concise" => {
                let cleaned = FILLER.replace_all(text, "").into_owned();
                let s = sentences(&SENT, &cleaned);
                if s.is_empty() {
                    cleaned
                } else {
                    format!("{}.", s[..s.len().min(2)].join(". "))
                }
            }
            "action_items" => {
                let tasks: Vec<String> = sentences(&SENT_NL, text)
                    .iter()
                    .map(|s| format!("- [ ] {}", capitalize(&TASK_LEAD.replace(s, ""))))
                    .collect();
                if tasks.is_empty() {
                    format!("- [ ] {text}")
                } else {
                    tasks.join("\n")
                }
            }
            "summary" => {
                let s = sentences(&SENT, text);
                if s.is_empty() {
                    text.to_string()
                } else {
                    format!("{}.", s[..s.len().min(2)].join(" "))
                }
            }
            "grammar" => {
                let cleaned = FILLER.replace_all(text, "");
                let mut words: Vec<String> = split_ws(&cleaned).into_iter().map(String::from).collect();
                if words.is_empty() {
                    text.to_string()
                } else {
                    words[0] = capitalize(&words[0]);
                    let mut t = words.join(" ");
                    if !ends_with_any(&t, &[".", "!", "?"]) {
                        t.push('.');
                    }
                    t
                }
            }
            "slack" => {
                let cleaned = FILLER.replace_all(text, "");
                format!("Hey team, quick update:\n{cleaned}\nLet me know if anyone has thoughts!")
            }
            "email" => {
                let s = sentences(&SENT, text);
                let subject = match s.first() {
                    Some(first) => split_ws(first).into_iter().take(5).collect::<Vec<_>>().join(" "),
                    None => "Update".to_string(),
                };
                let body = if s.is_empty() { text.to_string() } else { s.join(" ") };
                format!("Subject: {subject}\n\nHi,\n\n{body}\n\nBest regards,\nAthul")
            }
            "code" => format!("/**\n * Technical Spec:\n * {text}\n */"),
            _ => text.to_string(),
        };
        result(text, &transformed, transform_type)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::StaticKeySource;
    use crate::test_http::{StubResponse, StubServer};

    const TXT: &str = "um so basically, we need to ship the build. I will fix the tests! please review it? like, the docs are done";

    fn h(t: &str) -> Value {
        TransformsEngine::transform_heuristically(TXT, t)
    }

    /// Expected values come from running the Python `_transform_heuristically`.
    #[test]
    fn heuristics_match_python() {
        let c = h("concise");
        assert_eq!(c["transformed"], "so we need to ship the build. I will fix the tests.");
        assert_eq!(c["stats"], json!({"original_words": 22, "transformed_words": 12, "reduction_pct": 45.5}));
        assert_eq!(
            h("action_items")["transformed"],
            "- [ ] Um so basically, we need to ship the build\n- [ ] Fix the tests\n- [ ] Review it\n- [ ] Like, the docs are done"
        );
        assert_eq!(h("action_items")["stats"]["reduction_pct"], -40.9);
        assert_eq!(h("summary")["transformed"], "um so basically, we need to ship the build I will fix the tests.");
        assert_eq!(h("grammar")["transformed"], "So we need to ship the build. I will fix the tests! please review it? the docs are done.");
        assert_eq!(
            h("slack")["transformed"],
            "Hey team, quick update:\n so we need to ship the build. I will fix the tests! please review it? the docs are done\nLet me know if anyone has thoughts!"
        );
        assert_eq!(
            h("email")["transformed"],
            "Subject: um so basically, we need\n\nHi,\n\num so basically, we need to ship the build I will fix the tests please review it like, the docs are done\n\nBest regards,\nAthul"
        );
        assert_eq!(h("code")["transformed"], format!("/**\n * Technical Spec:\n * {TXT}\n */"));
        let u = h("unknown");
        assert_eq!(u["transformed"], TXT);
        assert_eq!(u["stats"]["reduction_pct"], 0.0);
        let e = TransformsEngine::transform_heuristically("hello", "email");
        assert_eq!(e["transformed"], "Subject: hello\n\nHi,\n\nhello\n\nBest regards,\nAthul");
        assert_eq!(e["stats"]["reduction_pct"], -600.0);
    }

    #[tokio::test]
    async fn empty_text_shape() {
        let eng = TransformsEngine::new(Arc::new(StaticKeySource(None)), GroqChat::new("http://127.0.0.1:9/none"));
        let v = eng.transform("   ", "summary").await;
        assert_eq!(
            v,
            json!({"original": "", "transformed": "", "transform_type": "summary",
                   "stats": {"original_words": 0, "transformed_words": 0, "reduction_pct": 0}})
        );
    }

    #[tokio::test]
    async fn no_key_uses_heuristics_without_network() {
        let stub = StubServer::start(vec![StubResponse::json(200, "{}")]).await;
        let eng = TransformsEngine::new(Arc::new(StaticKeySource(None)), GroqChat::new(stub.url("/chat")));
        let v = eng.transform(TXT, "concise").await;
        assert_eq!(v["transformed"], "so we need to ship the build. I will fix the tests.");
        assert_eq!(stub.requests().len(), 0);
    }

    #[tokio::test]
    async fn groq_success_is_used() {
        let body = r#"{"choices":[{"message":{"content":"  Ship the build.  "}}]}"#;
        let stub = StubServer::start(vec![StubResponse::json(200, body)]).await;
        let eng = TransformsEngine::new(
            Arc::new(StaticKeySource(Some("test-key".into()))),
            GroqChat::new(stub.url("/openai/v1/chat/completions")),
        );
        let v = eng.transform("we need to ship the build now please", "concise").await;
        assert_eq!(v["transformed"], "Ship the build.");
        assert_eq!(v["stats"], json!({"original_words": 8, "transformed_words": 3, "reduction_pct": 62.5}));
        let reqs = stub.requests();
        assert_eq!(reqs.len(), 1);
        assert!(reqs[0].head.to_lowercase().contains("authorization: bearer test-key"));
        let sent: Value = serde_json::from_str(&reqs[0].body).unwrap();
        assert_eq!(sent["model"], GROQ_MODEL);
        assert_eq!(sent["temperature"], 0.2);
        assert_eq!(sent["messages"][1]["content"], "we need to ship the build now please");
        assert!(sent["messages"][0]["content"].as_str().unwrap().starts_with("Condense"));
    }

    #[tokio::test]
    async fn groq_error_or_bad_body_falls_back() {
        let stub = StubServer::start(vec![
            StubResponse::json(500, r#"{"error":"x"}"#),
            StubResponse::json(200, r#"{"choices":[]}"#),
        ])
        .await;
        let eng = TransformsEngine::new(
            Arc::new(StaticKeySource(Some("test-key".into()))),
            GroqChat::new(stub.url("/chat")),
        );
        let a = eng.transform("hello", "code").await;
        assert_eq!(a["transformed"], "/**\n * Technical Spec:\n * hello\n */");
        let b = eng.transform("hello", "code").await;
        assert_eq!(b["transformed"], "/**\n * Technical Spec:\n * hello\n */");
        assert_eq!(stub.requests().len(), 2);

        let dead = TransformsEngine::new(
            Arc::new(StaticKeySource(Some("test-key".into()))),
            GroqChat::new(crate::test_http::dead_url()),
        );
        assert_eq!(dead.transform("hello", "code").await["transform_type"], "code");
    }
}
