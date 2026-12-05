//! Kelvra Voice text layer.
//!
//! Port of these Python modules:
//! - `src/flow_intelligence.py` -> [`flow_intelligence`]
//! - `src/transforms.py` -> [`transforms`]
//! - `src/notetaker.py` -> [`notetaker`]
//! - `src/style_manager.py` -> [`style_manager`]
//! - `src/partials_stream.py` -> [`partials_stream`]
//! - `src/mobile_relay.py` -> [`mobile_relay`]
//!
//! Nothing here is a global singleton. The server builds one of each and keeps
//! it in an `Arc`. Every type is `Send + Sync`.

pub mod flow_intelligence;
pub mod llm;
pub mod mobile_relay;
pub mod notetaker;
pub mod partials_stream;
pub mod pytext;
pub mod style_manager;
pub mod transforms;

#[cfg(test)]
pub(crate) mod test_http;

pub use flow_intelligence::{
    app_profiles_response, auto_add_response, detect_post_paste_correction, detect_post_paste_diff, AutoAddSink,
    AutoAddWatcherRequest, CommandApplyRequest, FlowCorrectRequest, FlowIntelligence,
    PostPasteCorrection,
};
pub use llm::{ApiKeySource, GroqChat, StaticKeySource, VaultKeySource, GROQ_CHAT_URL, GROQ_MODEL};
pub use mobile_relay::MobileRelay;
pub use notetaker::{NoteSaveRequest, NoteSummarizeRequest, NotetakerEngine};
pub use partials_stream::{
    apply_stream_event, empty_state, make_event, reconcile_events, reconcile_values,
    AllMetrics, PartialsHub, ReconcileState, SessionMetrics, SseOptions, StreamEvent,
};
pub use style_manager::StyleManager;
pub use transforms::{TransformApplyRequest, TransformsEngine};
