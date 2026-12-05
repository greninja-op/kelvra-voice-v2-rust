//! Port of `src/notetaker.py` (`/api/notetaker/*`).
//!
//! Notes are kept in memory and saved to `notetaker_notes.json` in the data
//! directory. Summaries use Groq when a key is available, otherwise the
//! deterministic heuristics. Like Python, there is no local-only check here.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::llm::{message_content, ApiKeySource, GroqChat, GROQ_MODEL};
use crate::pytext::{capitalize, now_secs, split_ws, title, truthy, word_count, write_json_pretty};

pub const NOTES_FILE_NAME: &str = "notetaker_notes.json";
pub const SUMMARIZE_TIMEOUT: Duration = Duration::from_secs(10);

static SENT: Lazy<Regex> = Lazy::new(|| Regex::new(r"[.!?\n]+").unwrap());
static ACTION_LEAD: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)^(i\s+think\s+we\s+need\s+to|we\s+need\s+to|i\s+will|let's)\s*").unwrap()
});
const ACTION_KEYWORDS: [&str; 10] =
    ["will", "todo", "need to", "action", "assign", "must", "follow up", "schedule", "implement", "deploy"];

const SUMMARY_SYSTEM_PROMPT: &str = "You are an expert meeting notetaker and executive assistant. \
Analyze the meeting audio transcript and produce a JSON object with:\n\
- \"title\": A concise, professional title for the meeting\n\
- \"summary\": A clear executive summary (2-3 sentences)\n\
- \"points\": An array of 3-5 key discussion points / decisions\n\
- \"action_items\": An array of objects each with \"text\" (string) and \"done\" (boolean false)\n\
Return valid JSON ONLY without code fences or extra text.";

/// Body of `POST /api/notetaker/summarize`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NoteSummarizeRequest {
    pub transcript: String,
    #[serde(default)]
    pub title: Option<String>,
}

/// Body of `POST /api/notetaker/notes` (pydantic `NoteSaveRequest`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NoteSaveRequest {
    #[serde(default)]
    pub id: Option<String>,
    pub title: String,
    pub summary: String,
    #[serde(default)]
    pub points: Vec<String>,
    #[serde(default)]
    pub action_items: Vec<Map<String, Value>>,
    #[serde(default = "empty_string_opt")]
    pub transcript: Option<String>,
    #[serde(default = "zero_opt")]
    pub duration_sec: Option<i64>,
}

fn empty_string_opt() -> Option<String> {
    Some(String::new())
}
fn zero_opt() -> Option<i64> {
    Some(0)
}

impl NoteSaveRequest {
    /// Python `req.dict()`: every model field, nulls included.
    pub fn to_map(&self) -> Map<String, Value> {
        match serde_json::to_value(self) {
            Ok(Value::Object(m)) => m,
            _ => Map::new(),
        }
    }
}

pub struct NotetakerEngine {
    notes_path: PathBuf,
    notes: Mutex<Vec<Value>>,
    keys: Arc<dyn ApiKeySource>,
    llm: GroqChat,
}

impl NotetakerEngine {
    /// `notes_path` is normally `data_dir/notetaker_notes.json`
    /// (see [`NotetakerEngine::notes_path_in`]).
    pub fn new(notes_path: impl AsRef<Path>, keys: Arc<dyn ApiKeySource>, llm: GroqChat) -> Self {
        let eng = Self { notes_path: notes_path.as_ref().to_path_buf(), notes: Mutex::new(Vec::new()), keys, llm };
        eng.load_notes();
        eng
    }

    pub fn notes_path_in(data_dir: &Path) -> PathBuf {
        data_dir.join(NOTES_FILE_NAME)
    }

    /// Loads the notes file. A missing or unreadable file is replaced by the
    /// sample note, exactly as in Python.
    pub fn load_notes(&self) {
        if self.notes_path.exists() {
            let parsed = std::fs::read_to_string(&self.notes_path)
                .map_err(|e| e.to_string())
                .and_then(|t| serde_json::from_str::<Value>(&t).map_err(|e| e.to_string()));
            match parsed {
                Ok(Value::Array(list)) => {
                    *self.notes.lock() = list;
                    return;
                }
                Ok(_) => tracing::warn!("Failed to load notes: not a JSON list"),
                Err(e) => tracing::warn!("Failed to load notes: {e}"),
            }
        }
        *self.notes.lock() = sample_notes();
        self.save_notes();
    }

    pub fn save_notes(&self) -> bool {
        let snapshot = Value::Array(self.notes.lock().clone());
        match write_json_pretty(&self.notes_path, &snapshot) {
            Ok(()) => true,
            Err(e) => {
                tracing::error!("Failed to save notes: {e}");
                false
            }
        }
    }

    /// `GET /api/notetaker/notes` returns `{"notes": list_notes()}`.
    pub fn list_notes(&self) -> Vec<Value> {
        self.notes.lock().clone()
    }

    pub fn get_note(&self, note_id: &str) -> Option<Value> {
        self.notes.lock().iter().find(|n| n.get("id").and_then(Value::as_str) == Some(note_id)).cloned()
    }

    /// `POST /api/notetaker/notes` returns `{"success": true, "note": saved}`.
    pub fn save_note_entry(&self, mut note: Map<String, Value>) -> Value {
        let id = match note.get("id") {
            Some(v) if truthy(v) => v.clone(),
            _ => Value::String(format!("note_{}", (now_secs() * 1000.0) as i64)),
        };
        note.insert("id".into(), id.clone());
        if !note.contains_key("updated_at") {
            note.insert("updated_at".into(), json!(now_secs() as i64));
        }
        let saved = Value::Object(note);
        {
            let mut notes = self.notes.lock();
            match notes.iter().position(|n| n.get("id") == Some(&id)) {
                Some(i) => notes[i] = saved.clone(),
                None => notes.insert(0, saved.clone()),
            }
        }
        self.save_notes();
        saved
    }

    /// `DELETE /api/notetaker/notes/{id}`: false maps to 404 "Note not found".
    pub fn delete_note_entry(&self, note_id: &str) -> bool {
        let removed = {
            let mut notes = self.notes.lock();
            let before = notes.len();
            notes.retain(|n| n.get("id").and_then(Value::as_str) != Some(note_id));
            notes.len() != before
        };
        if removed {
            self.save_notes();
        }
        removed
    }

    /// `POST /api/notetaker/summarize`.
    pub async fn summarize_transcript(&self, transcript: &str, title_hint: Option<&str>) -> Value {
        let transcript = transcript.trim();
        if transcript.is_empty() {
            return json!({
                "title": title_hint.filter(|t| !t.is_empty()).unwrap_or("Untitled Note"),
                "summary": "No transcript content provided.",
                "points": [],
                "action_items": [],
            });
        }
        if let Some(key) = self.keys.groq_key() {
            match self.summarize_with_groq(transcript, &key, title_hint).await {
                Ok(Some(v)) => return v,
                Ok(None) => {}
                Err(e) => tracing::warn!("Groq summarization failed, falling back to heuristics: {e}"),
            }
        }
        Self::summarize_heuristically(transcript, title_hint)
    }

    async fn summarize_with_groq(&self, transcript: &str, key: &str, title_hint: Option<&str>) -> Result<Option<Value>, String> {
        let user_content = format!("Title hint: {}\n\nTranscript:\n{}", title_hint.filter(|t| !t.is_empty()).unwrap_or("None"), transcript);
        let body = json!({
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        });
        let Some(data) = self.llm.post(key, &body, SUMMARIZE_TIMEOUT).await? else {
            return Ok(None);
        };
        let content = message_content(&data).ok_or("malformed Groq response")?;
        let parsed: Value = serde_json::from_str(content).map_err(|e| e.to_string())?;
        let obj = parsed.as_object().ok_or("Groq summary is not a JSON object")?;
        let pick = |k: &str| obj.get(k).filter(|v| truthy(v)).cloned();
        let hint = title_hint.filter(|t| !t.is_empty()).map(|t| Value::String(t.to_string()));
        Ok(Some(json!({
            "title": pick("title").or(hint).unwrap_or_else(|| json!("Meeting Notes")),
            "summary": pick("summary").unwrap_or_else(|| json!("Meeting completed.")),
            "points": pick("points").unwrap_or_else(|| json!([])),
            "action_items": pick("action_items").unwrap_or_else(|| json!([])),
        })))
    }

    /// Python `_summarize_heuristically`.
    pub fn summarize_heuristically(transcript: &str, title_hint: Option<&str>) -> Value {
        let sentences: Vec<&str> = SENT.split(transcript).map(str::trim).filter(|s| !s.is_empty()).collect();
        let derived_title = match title_hint.filter(|t| !t.is_empty()) {
            Some(t) => t.to_string(),
            None => match sentences.first() {
                Some(first) => title(&split_ws(first).into_iter().take(6).collect::<Vec<_>>().join(" ")),
                None => "Meeting Recording".to_string(),
            },
        };

        let mut action_items: Vec<Value> = Vec::new();
        let mut points: Vec<String> = Vec::new();
        for s in &sentences {
            let lower = s.to_lowercase();
            if ACTION_KEYWORDS.iter().any(|k| lower.contains(k)) {
                let clean = ACTION_LEAD.replace(s, "");
                action_items.push(json!({"text": capitalize(&clean), "done": false}));
            } else if word_count(s) >= 4 {
                points.push(capitalize(s));
            }
        }
        if action_items.is_empty() {
            action_items.push(json!({"text": "Review discussion transcript and confirm next steps", "done": false}));
        }
        let mut summary = if sentences.is_empty() {
            transcript.to_string()
        } else {
            sentences[..sentences.len().min(3)].join(" ")
        };
        if !summary.ends_with('.') {
            summary.push('.');
        }
        let points: Vec<String> = if points.is_empty() {
            vec!["Meeting discussion recorded and transcribed.".to_string()]
        } else {
            points.into_iter().take(5).collect()
        };
        action_items.truncate(6);
        json!({
            "title": derived_title,
            "summary": summary,
            "points": points,
            "action_items": action_items,
        })
    }
}

fn sample_notes() -> Vec<Value> {
    vec![json!({
        "id": "note_sample_1",
        "title": "Voice Architecture & Engine Sync",
        "created_at": now_secs() as i64 - 3600,
        "duration_sec": 420,
        "summary": "Reviewed Groq Cloud LPU latency optimizations and Wispr Flow sidebar parity. Confirmed sub-300ms turnaround on whisper-large-v3-turbo.",
        "points": [
            "Groq Whisper turbo engine yields 657ms live turnaround on local audio buffers",
            "Wispr Flow UI parity requires 8 core views: Dictation, Notetaker, Insights, Dictionary, Snippets, Style, Transforms, Scratchpad",
            "Air-gap privacy mode safely restricts audio egress when cloud credentials are unconfigured",
        ],
        "action_items": [
            {"text": "Integrate rate-limit headers in HUD status badge", "done": true},
            {"text": "Add 7-day activity bar chart to Insights view", "done": true},
            {"text": "Deploy Notetaker and Transforms endpoints", "done": false},
        ],
        "transcript": "Okay, let's review the voice architecture. We've verified Groq Whisper is achieving sub-second speech recognition. Next step is building out the Wispr Flow UI options so the left menu bar has all 8 intended capabilities.",
    })]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::StaticKeySource;
    use crate::test_http::{dead_url, StubResponse, StubServer};

    fn engine(dir: &Path, key: Option<&str>, url: String) -> NotetakerEngine {
        NotetakerEngine::new(
            NotetakerEngine::notes_path_in(dir),
            Arc::new(StaticKeySource(key.map(String::from))),
            GroqChat::new(url),
        )
    }

    /// Expected values come from running the Python `_summarize_heuristically`.
    #[test]
    fn heuristic_summary_matches_python() {
        let v = NotetakerEngine::summarize_heuristically(
            "let's review the voice architecture. We need to deploy the new build tomorrow. The latency numbers look really good overall! ok",
            None,
        );
        assert_eq!(
            v,
            json!({
                "title": "Let'S Review The Voice Architecture",
                "summary": "let's review the voice architecture We need to deploy the new build tomorrow The latency numbers look really good overall.",
                "points": ["Let's review the voice architecture", "The latency numbers look really good overall"],
                "action_items": [{"text": "Deploy the new build tomorrow", "done": false}],
            })
        );
        let v2 = NotetakerEngine::summarize_heuristically("short one", Some("Given"));
        assert_eq!(
            v2,
            json!({
                "title": "Given",
                "summary": "short one.",
                "points": ["Meeting discussion recorded and transcribed."],
                "action_items": [{"text": "Review discussion transcript and confirm next steps", "done": false}],
            })
        );
    }

    #[test]
    fn notes_persist_in_data_dir() {
        let dir = tempfile::tempdir().unwrap();
        let eng = engine(dir.path(), None, dead_url());
        let path = dir.path().join(NOTES_FILE_NAME);
        assert!(path.exists());
        let notes = eng.list_notes();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0]["id"], "note_sample_1");

        let req: NoteSaveRequest = serde_json::from_value(json!({"title": "T", "summary": "S"})).unwrap();
        let m = req.to_map();
        assert_eq!(m["transcript"], "");
        assert_eq!(m["duration_sec"], 0);
        assert!(m["id"].is_null());
        let saved = eng.save_note_entry(m);
        let id = saved["id"].as_str().unwrap().to_string();
        assert!(id.starts_with("note_"));
        assert!(saved["updated_at"].is_i64());
        assert_eq!(eng.list_notes()[0]["id"], id.as_str());

        let mut upd = saved.as_object().unwrap().clone();
        upd.insert("title".into(), json!("T2"));
        eng.save_note_entry(upd);
        assert_eq!(eng.list_notes().len(), 2);
        assert_eq!(eng.get_note(&id).unwrap()["title"], "T2");

        let reloaded = engine(dir.path(), None, dead_url());
        assert_eq!(reloaded.list_notes().len(), 2);
        assert!(reloaded.delete_note_entry(&id));
        assert!(!reloaded.delete_note_entry(&id));
        assert_eq!(engine(dir.path(), None, dead_url()).list_notes().len(), 1);
    }

    #[tokio::test]
    async fn summarize_empty_and_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let eng = engine(dir.path(), Some("test-key"), dead_url());
        let e = eng.summarize_transcript("  ", None).await;
        assert_eq!(e["title"], "Untitled Note");
        assert_eq!(e["summary"], "No transcript content provided.");
        let f = eng.summarize_transcript("short one", Some("Given")).await;
        assert_eq!(f["summary"], "short one.");
    }

    #[tokio::test]
    async fn summarize_with_groq_stub() {
        let dir = tempfile::tempdir().unwrap();
        let content = r#"{\"title\":\"\",\"summary\":\"All good.\",\"points\":[\"a\"],\"action_items\":[{\"text\":\"x\",\"done\":false}]}"#;
        let body = format!(r#"{{"choices":[{{"message":{{"content":"{content}"}}}}]}}"#);
        let stub = StubServer::start(vec![StubResponse::json(200, &body), StubResponse::json(200, r#"{"choices":[{"message":{"content":"not json"}}]}"#)]).await;
        let eng = engine(dir.path(), Some("test-key"), stub.url("/chat"));
        let v = eng.summarize_transcript("we talked", Some("Hint")).await;
        assert_eq!(v["title"], "Hint");
        assert_eq!(v["summary"], "All good.");
        assert_eq!(v["points"], json!(["a"]));
        assert_eq!(v["action_items"][0]["text"], "x");
        let sent: Value = serde_json::from_str(&stub.requests()[0].body).unwrap();
        assert_eq!(sent["response_format"]["type"], "json_object");
        assert_eq!(sent["messages"][1]["content"], "Title hint: Hint\n\nTranscript:\nwe talked");

        let fb = eng.summarize_transcript("short one", None).await;
        assert_eq!(fb["title"], "Short One");
    }
}
