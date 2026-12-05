//! Request bodies: the pydantic models of `server.py`, same field names and
//! defaults. `REQUIRED` lists the fields without a default.

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::http::Model;

macro_rules! model {
    ($name:ty, [$($req:literal),*]) => {
        impl Model for $name {
            const REQUIRED: &'static [&'static str] = &[$($req),*];
        }
    };
}

fn d_code() -> String {
    "code".into()
}
fn d_default() -> String {
    "default".into()
}
fn d_clean() -> String {
    "clean".into()
}
fn d_true() -> bool {
    true
}
fn d_auto() -> String {
    "auto".into()
}
fn d_10050() -> i64 {
    10050
}
fn d_concise() -> String {
    "concise".into()
}

#[derive(Deserialize)]
pub struct WordRequest {
    pub phrase: String,
    pub replacement: String,
    #[serde(default = "d_code")]
    pub category: String,
    #[serde(default = "d_default")]
    pub language: String,
    #[serde(default)]
    pub speaker_id: String,
}
model!(WordRequest, ["phrase", "replacement"]);

#[derive(Deserialize)]
pub struct SnippetRequest {
    pub trigger: String,
    pub expansion: String,
}
model!(SnippetRequest, ["trigger", "expansion"]);

#[derive(Deserialize)]
pub struct TextProcessRequest {
    pub text: String,
    #[serde(default = "d_clean")]
    pub tone: String,
    #[serde(default = "d_true")]
    pub apply_snippets: bool,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub speaker_id: Option<String>,
}
model!(TextProcessRequest, ["text"]);

#[derive(Deserialize)]
pub struct SimulateWordsRequest {
    #[serde(default = "d_10050")]
    pub total_words: i64,
}
model!(SimulateWordsRequest, []);
impl Default for SimulateWordsRequest {
    fn default() -> Self {
        Self { total_words: d_10050() }
    }
}

#[derive(Deserialize)]
pub struct LocalOnlyRequest {
    #[serde(default = "d_true")]
    pub enabled: bool,
}
model!(LocalOnlyRequest, []);

#[derive(Deserialize)]
pub struct SuggestionActionRequest {
    pub phrase: String,
    #[serde(default)]
    pub replacement: Option<String>,
}
model!(SuggestionActionRequest, ["phrase"]);

#[derive(Deserialize, Default)]
pub struct PackInstallRequest {
    #[serde(default)]
    pub review: bool,
}
model!(PackInstallRequest, []);

#[derive(Deserialize)]
pub struct BridgeDispatchRequest {
    pub transcript: String,
    #[serde(default = "d_auto")]
    pub cli_preference: String,
    #[serde(default = "d_auto")]
    pub difficulty: String,
}
model!(BridgeDispatchRequest, ["transcript"]);

model!(voice_text::CommandApplyRequest, ["selected_text", "instruction"]);
model!(voice_text::FlowCorrectRequest, ["text"]);
model!(voice_text::AutoAddWatcherRequest, ["original_inserted", "current_field_text"]);

#[derive(Deserialize)]
pub struct EngineSelectRequest {
    pub engine_id: String,
}
model!(EngineSelectRequest, ["engine_id"]);

/// Body of `POST /api/learning/candidates/{accept,dismiss}`.
#[derive(Deserialize)]
pub struct LearningCandidateRequest {
    pub wrong: String,
    #[serde(default)]
    pub right: Option<String>,
}
model!(LearningCandidateRequest, ["wrong"]);

/// Body of `POST /api/learning/reset` (fail-closed).
#[derive(Deserialize, Default)]
pub struct LearningResetRequest {
    #[serde(default)]
    pub confirm: bool,
}
model!(LearningResetRequest, []);

/// Shared by Groq, Deepgram and Sarvam key routes.
#[derive(Deserialize)]
pub struct KeyRequest {
    pub api_key: String,
    #[serde(default = "d_true")]
    pub do_validate: bool,
}
model!(KeyRequest, ["api_key"]);

#[derive(Deserialize)]
pub struct WakeWordToggleRequest {
    pub enabled: bool,
    #[serde(default)]
    pub wake_word: Option<String>,
    #[serde(default)]
    pub threshold: Option<f64>,
}
model!(WakeWordToggleRequest, ["enabled"]);

#[derive(Deserialize)]
pub struct VadToggleRequest {
    pub enabled: bool,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub silence_ms_to_end: Option<i64>,
    #[serde(default)]
    pub min_utterance_ms: Option<i64>,
    #[serde(default)]
    pub pre_roll_ms: Option<i64>,
}
model!(VadToggleRequest, ["enabled"]);

#[derive(Deserialize)]
pub struct TtsSpeakRequest {
    pub text: String,
    #[serde(default)]
    pub engine: Option<String>,
    #[serde(default)]
    pub voice_id: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
}
model!(TtsSpeakRequest, ["text"]);

#[derive(Deserialize)]
pub struct TtsEngineSelectRequest {
    pub engine: String,
}
model!(TtsEngineSelectRequest, ["engine"]);

#[derive(Deserialize)]
pub struct TtsVoiceSelectRequest {
    pub engine: String,
    pub voice_id: String,
}
model!(TtsVoiceSelectRequest, ["engine", "voice_id"]);

#[derive(Deserialize)]
pub struct TtsPiperDownloadRequest {
    pub voice_id: String,
}
model!(TtsPiperDownloadRequest, ["voice_id"]);

#[derive(Deserialize)]
pub struct AudioDeviceSelectRequest {
    pub kind: String,
    pub device_id: String,
}
model!(AudioDeviceSelectRequest, ["kind", "device_id"]);

#[derive(Deserialize)]
pub struct AudioGainRequest {
    pub gain: f64,
    #[serde(default)]
    pub device_id: Option<String>,
}
model!(AudioGainRequest, ["gain"]);

#[derive(Deserialize)]
pub struct TranscriptCorrectRequest {
    pub text: String,
    #[serde(default)]
    pub conversation_id: String,
    #[serde(default)]
    pub prior_session_id: String,
}
model!(TranscriptCorrectRequest, ["text"]);

#[derive(Deserialize)]
pub struct TranscriptRedactRequest {
    pub session_id: String,
}
model!(TranscriptRedactRequest, ["session_id"]);

#[derive(Deserialize)]
pub struct TranscriptPurgeRequest {
    #[serde(default)]
    pub conversation_id: String,
    #[serde(default)]
    pub older_than: Option<f64>,
    #[serde(default)]
    pub purge_all: bool,
    #[serde(default)]
    pub retention_days: Option<f64>,
}
model!(TranscriptPurgeRequest, []);

model!(voice_text::NoteSummarizeRequest, ["transcript"]);
model!(voice_text::NoteSaveRequest, ["title", "summary"]);

#[derive(Deserialize)]
pub struct TransformApplyRequest {
    pub text: String,
    #[serde(default = "d_concise")]
    pub transform: String,
}
model!(TransformApplyRequest, ["text"]);

/// Only the five pydantic fields; `exclude_unset` keeps the keys the client sent.
#[derive(Deserialize)]
#[allow(dead_code)] // validated only; the raw keys are forwarded
pub struct StyleSettingsRequest {
    #[serde(default)]
    pub active_tone: Option<String>,
    #[serde(default)]
    pub filler_filter: Option<String>,
    #[serde(default)]
    pub preserve_jargon: Option<bool>,
    #[serde(default)]
    pub auto_punctuate: Option<bool>,
    #[serde(default)]
    pub app_profiles: Option<std::collections::HashMap<String, String>>,
}
model!(StyleSettingsRequest, []);

pub const STYLE_FIELDS: [&str; 5] = ["active_tone", "filler_filter", "preserve_jargon", "auto_punctuate", "app_profiles"];

/// `req.dict(exclude_unset=True)` for the style model.
pub fn style_updates(raw: &Map<String, Value>) -> Map<String, Value> {
    raw.iter()
        .filter(|(k, _)| STYLE_FIELDS.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}
