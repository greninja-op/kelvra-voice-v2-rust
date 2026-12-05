//! Kelvra Voice HTTP server: the Axum port of the Python FastAPI service
//! (`src/server.py`).
//!
//! Stable surface for hosts (the `kelvra-voice` binary, a future Tauri shell):
//! [`AppState`], [`build_state`] / [`build_state_with`], [`router`] and [`serve`].
//!
//! Intentional differences from the Python service:
//! - Local-only mode is enforced for the Groq calls made by
//!   `/api/transforms/apply` and `/api/notetaker/summarize` (they use their
//!   offline heuristic path), and for the streaming paths (`/api/transcribe/chunk`,
//!   `/api/transcribe/finalize`, `/ws/transcribe`), which never start, feed or
//!   end a cloud engine session while local-only is on. Python sent audio/text
//!   out in both cases while `/api/status` claimed zero outbound bytes.
//! - `/api/dictate/start` with an unknown `mode` answers 400 (Python: 500).
//! - `/docs` and `/openapi.json` are a small route index, not Swagger UI.

pub mod http;
pub mod models;
pub mod routes_audio;
pub mod routes_dict;
pub mod routes_engines;
pub mod routes_learning;
pub mod routes_misc;
pub mod routes_stream;
pub mod routes_transcribe;
pub mod state;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::Router;
use serde_json::json;
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;
use voice_config::Config;

pub use state::{build_state, build_state_with, AppState, StateOptions};

use routes_audio as au;
use routes_dict as di;
use routes_engines as en;
use routes_learning as le;
use routes_misc as mi;
use routes_stream as sm;
use routes_transcribe as tr;

/// Every ported route as `(method, path)`, in server.py order. `/docs` and
/// `/openapi.json` list these.
pub const ROUTES: &[(&str, &str)] = &[
    ("GET", "/api/health"),
    ("GET", "/api/status"),
    ("POST", "/api/config/local-only"),
    ("POST", "/api/transcribe"),
    ("POST", "/api/dictate/start"),
    ("POST", "/api/dictate/stop"),
    ("WS", "/ws/transcribe"),
    ("POST", "/api/transcribe/chunk"),
    ("POST", "/api/transcribe/finalize"),
    ("GET", "/api/transcribe/partials"),
    ("GET", "/api/transcribe/metrics"),
    ("GET", "/api/transcribe/final"),
    ("POST", "/api/transcribe/submit"),
    ("GET", "/api/transcribe/stream"),
    ("POST", "/api/dictionary/apply"),
    ("GET", "/api/dictionary"),
    ("GET", "/api/dictionary/entries"),
    ("POST", "/api/dictionary"),
    ("DELETE", "/api/dictionary/{phrase}"),
    ("GET", "/api/speakers"),
    ("POST", "/api/speakers/enroll"),
    ("POST", "/api/speakers/identify"),
    ("DELETE", "/api/speakers/{profile_id}"),
    ("POST", "/api/speakers/purge"),
    ("GET", "/api/dictionary/suggestions"),
    ("POST", "/api/dictionary/suggestions/accept"),
    ("POST", "/api/dictionary/suggestions/dismiss"),
    ("GET", "/api/dictionary/packs"),
    ("GET", "/api/dictionary/packs/{pack_name}"),
    ("POST", "/api/dictionary/packs/{pack_name}/install"),
    ("POST", "/api/dictionary/packs/{pack_name}/enable"),
    ("POST", "/api/dictionary/packs/{pack_name}/disable"),
    ("POST", "/api/dictionary/packs/{pack_name}/uninstall"),
    ("GET", "/api/snippets"),
    ("POST", "/api/snippets"),
    ("DELETE", "/api/snippets/{trigger}"),
    ("GET", "/api/stats"),
    ("GET", "/api/milestones"),
    ("POST", "/api/milestones/simulate-10k"),
    ("GET", "/api/history"),
    ("POST", "/api/bridge/dispatch"),
    ("POST", "/api/flow/correct"),
    ("POST", "/api/command/apply"),
    ("POST", "/api/dictionary/auto-add"),
    ("GET", "/api/learning/rules"),
    ("GET", "/api/learning/candidates"),
    ("POST", "/api/learning/candidates/accept"),
    ("POST", "/api/learning/candidates/dismiss"),
    ("DELETE", "/api/learning/rules/{phrase}"),
    ("POST", "/api/learning/reset"),
    ("GET", "/api/learning/metrics"),
    ("GET", "/api/app-profiles"),
    ("GET", "/api/transcription/engines"),
    ("POST", "/api/transcription/engine/select"),
    ("POST", "/api/transcription/groq/key"),
    ("DELETE", "/api/transcription/groq/key"),
    ("GET", "/api/transcription/groq/status"),
    ("GET", "/api/transcription/groq/usage"),
    ("GET", "/api/wake-word/status"),
    ("POST", "/api/wake-word/enable"),
    ("POST", "/api/wake-word/acknowledge"),
    ("GET", "/api/vad/status"),
    ("POST", "/api/vad/enable"),
    ("POST", "/api/vad/acknowledge"),
    ("GET", "/api/audio/devices"),
    ("POST", "/api/audio/device/select"),
    ("POST", "/api/audio/device/gain"),
    ("GET", "/api/audio/status"),
    ("POST", "/api/audio/noise-floor"),
    ("GET", "/api/transcription/ollama/status"),
    ("GET", "/api/history/search"),
    ("POST", "/api/tts/speak"),
    ("POST", "/api/tts/stop"),
    ("GET", "/api/tts/status"),
    ("POST", "/api/tts/engine/select"),
    ("POST", "/api/tts/voice/select"),
    ("GET", "/api/tts/voices"),
    ("POST", "/api/tts/piper/download"),
    ("GET", "/api/tts/piper/download/status"),
    ("POST", "/api/tts/deepgram/key"),
    ("DELETE", "/api/tts/deepgram/key"),
    ("POST", "/api/tts/deepgram/validate"),
    ("POST", "/api/tts/sarvam/key"),
    ("DELETE", "/api/tts/sarvam/key"),
    ("POST", "/api/tts/sarvam/validate"),
    ("GET", "/api/transcription/sarvam/languages"),
    ("POST", "/api/transcription/sarvam/key"),
    ("DELETE", "/api/transcription/sarvam/key"),
    ("POST", "/api/transcription/sarvam/validate"),
    ("POST", "/api/tts/preview"),
    ("POST", "/api/history/correct"),
    ("GET", "/api/history/conversation"),
    ("POST", "/api/history/redact"),
    ("DELETE", "/api/history/session/{session_id}"),
    ("GET", "/api/history/retention"),
    ("POST", "/api/history/purge"),
    ("POST", "/api/notetaker/summarize"),
    ("GET", "/api/notetaker/notes"),
    ("POST", "/api/notetaker/notes"),
    ("DELETE", "/api/notetaker/notes/{note_id}"),
    ("DELETE", "/api/snippets/{cue:path}"),
    ("POST", "/api/transforms/apply"),
    ("GET", "/api/style/settings"),
    ("POST", "/api/style/settings"),
    ("GET", "/static/{path}"),
    ("GET", "/"),
];

/// Upload ceiling. FastAPI has none; 64 MiB keeps one request bounded while
/// leaving room above the 5 MiB chunk limit so its 413 answer is reachable.
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

/// The full application router (API, WebSocket, SSE, static HUD, CORS).
pub fn router(state: Arc<AppState>) -> Router {
    let api = Router::new()
        .route("/api/health", get(en::status))
        .route("/api/status", get(en::status))
        .route("/api/config/local-only", post(en::local_only))
        .route("/api/transcribe", post(tr::transcribe))
        .route("/api/dictate/start", post(tr::dictate_start))
        .route("/api/dictate/stop", post(tr::dictate_stop))
        .route("/ws/transcribe", get(sm::ws_transcribe))
        .route("/api/transcribe/chunk", post(sm::chunk))
        .route("/api/transcribe/finalize", post(sm::finalize))
        .route("/api/transcribe/partials", get(sm::partials))
        .route("/api/transcribe/metrics", get(sm::metrics))
        .route("/api/transcribe/final", get(sm::final_text))
        .route("/api/transcribe/submit", post(sm::submit))
        .route("/api/transcribe/stream", get(sm::stream))
        .route("/api/dictionary/apply", post(di::apply))
        .route("/api/dictionary", get(di::get_all).post(di::add_word))
        .route("/api/dictionary/entries", get(di::get_all))
        .route("/api/dictionary/:phrase", delete(di::delete_word))
        .route("/api/dictionary/suggestions", get(di::suggestions))
        .route("/api/dictionary/suggestions/accept", post(di::accept_suggestion))
        .route("/api/dictionary/suggestions/dismiss", post(di::dismiss_suggestion))
        .route("/api/dictionary/auto-add", post(di::auto_add))
        .route("/api/learning/rules", get(le::rules))
        .route("/api/learning/candidates", get(le::candidates))
        .route("/api/learning/candidates/accept", post(le::accept))
        .route("/api/learning/candidates/dismiss", post(le::dismiss))
        .route("/api/learning/rules/:phrase", delete(le::remove_rule))
        .route("/api/learning/reset", post(le::reset))
        .route("/api/learning/metrics", get(le::metrics))
        .route("/api/dictionary/packs", get(di::list_packs))
        .route("/api/dictionary/packs/:pack_name", get(di::get_pack))
        .route("/api/dictionary/packs/:pack_name/install", post(di::install_pack))
        .route("/api/dictionary/packs/:pack_name/enable", post(di::enable_pack))
        .route("/api/dictionary/packs/:pack_name/disable", post(di::disable_pack))
        .route("/api/dictionary/packs/:pack_name/uninstall", post(di::uninstall_pack))
        .route("/api/speakers", get(au::list_speakers))
        .route("/api/speakers/enroll", post(au::enroll))
        .route("/api/speakers/identify", post(au::identify))
        .route("/api/speakers/purge", post(au::purge_speakers))
        .route("/api/speakers/:profile_id", delete(au::remove_speaker))
        .route("/api/snippets", get(di::get_snippets).post(di::add_snippet))
        .route("/api/snippets/*cue", delete(di::delete_snippet))
        .route("/api/stats", get(mi::stats))
        .route("/api/milestones", get(mi::stats))
        .route("/api/milestones/simulate-10k", post(mi::simulate_10k))
        .route("/api/history", get(mi::history))
        .route("/api/history/search", get(mi::history_search))
        .route("/api/history/correct", post(mi::history_correct))
        .route("/api/history/conversation", get(mi::history_conversation))
        .route("/api/history/redact", post(mi::history_redact))
        .route("/api/history/session/:session_id", delete(mi::history_delete))
        .route("/api/history/retention", get(mi::history_retention))
        .route("/api/history/purge", post(mi::history_purge))
        .route("/api/bridge/dispatch", post(mi::bridge_dispatch))
        .route("/api/flow/correct", post(mi::flow_correct))
        .route("/api/command/apply", post(mi::command_apply))
        .route("/api/app-profiles", get(mi::app_profiles))
        .route("/api/transcription/engines", get(en::engines))
        .route("/api/transcription/engine/select", post(en::engine_select))
        .route("/api/transcription/groq/key", post(en::groq_key_save).delete(en::groq_key_delete))
        .route("/api/transcription/groq/status", get(en::groq_status))
        .route("/api/transcription/groq/usage", get(en::groq_usage))
        .route("/api/transcription/ollama/status", get(en::ollama_status))
        .route("/api/transcription/sarvam/languages", get(en::sarvam_languages))
        .route("/api/transcription/sarvam/key", post(en::sarvam_key_save).delete(en::sarvam_key_delete))
        .route("/api/transcription/sarvam/validate", post(en::sarvam_stt_validate))
        .route("/api/wake-word/status", get(au::wake_status))
        .route("/api/wake-word/enable", post(au::wake_enable))
        .route("/api/wake-word/acknowledge", post(au::wake_ack))
        .route("/api/vad/status", get(au::vad_status))
        .route("/api/vad/enable", post(au::vad_enable))
        .route("/api/vad/acknowledge", post(au::vad_ack))
        .route("/api/audio/devices", get(au::devices))
        .route("/api/audio/device/select", post(au::device_select))
        .route("/api/audio/device/gain", post(au::device_gain))
        .route("/api/audio/status", get(au::audio_status))
        .route("/api/audio/noise-floor", post(au::noise_floor))
        .route("/api/tts/speak", post(en::tts_speak))
        .route("/api/tts/preview", post(en::tts_preview))
        .route("/api/tts/stop", post(en::tts_stop))
        .route("/api/tts/status", get(en::tts_status))
        .route("/api/tts/engine/select", post(en::tts_engine_select))
        .route("/api/tts/voice/select", post(en::tts_voice_select))
        .route("/api/tts/voices", get(en::tts_voices))
        .route("/api/tts/piper/download", post(en::piper_download))
        .route("/api/tts/piper/download/status", get(en::piper_download_status))
        .route("/api/tts/deepgram/key", post(en::deepgram_key_save).delete(en::deepgram_key_delete))
        .route("/api/tts/deepgram/validate", post(en::deepgram_validate))
        .route("/api/tts/sarvam/key", post(en::sarvam_key_save).delete(en::sarvam_key_delete))
        .route("/api/tts/sarvam/validate", post(en::sarvam_tts_validate))
        .route("/api/notetaker/summarize", post(mi::notetaker_summarize))
        .route("/api/notetaker/notes", get(mi::notes_list).post(mi::notes_save))
        .route("/api/notetaker/notes/:note_id", delete(mi::notes_delete))
        .route("/api/transforms/apply", post(mi::transforms_apply))
        .route("/api/style/settings", get(mi::style_get).post(mi::style_update))
        .route("/docs", get(docs))
        .route("/openapi.json", get(openapi));

    let static_dir = state.config.paths.static_dir.clone();
    let mut app = api;
    if static_dir.is_dir() {
        app = app
            .route("/", get(index))
            .nest_service("/static", ServeDir::new(&static_dir))
            .nest_service("/css", ServeDir::new(static_dir.join("css")))
            .nest_service("/js", ServeDir::new(static_dir.join("js")));
    }
    app.fallback(not_found)
        .layer(axum::middleware::map_response(method_not_allowed_json))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(CorsLayer::very_permissive())
        .with_state(state)
}

/// `GET /`: `index.html`, else the Python JSON fallback.
async fn index(State(st): State<Arc<AppState>>) -> Response {
    let file: PathBuf = st.config.paths.static_dir.join("index.html");
    match tokio::fs::read(&file).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, "text/html; charset=utf-8")], bytes).into_response(),
        Err(_) => http::ok(json!({"service": "EchoScribe API", "status": "running"})),
    }
}

async fn not_found() -> Response {
    http::http_error(404, "Not Found")
}

/// FastAPI answers 405 with `{"detail": "Method Not Allowed"}`.
async fn method_not_allowed_json(resp: Response) -> Response {
    if resp.status() == StatusCode::METHOD_NOT_ALLOWED && !resp.headers().contains_key(header::CONTENT_TYPE) {
        let allow = resp.headers().get(header::ALLOW).cloned();
        let mut out = http::http_error(405, "Method Not Allowed");
        if let Some(a) = allow {
            out.headers_mut().insert(header::ALLOW, a);
        }
        return out;
    }
    resp
}

async fn openapi() -> Response {
    let mut paths = serde_json::Map::new();
    for (method, path) in ROUTES {
        let entry = paths.entry(path.to_string()).or_insert_with(|| json!({}));
        if let Some(m) = entry.as_object_mut() {
            m.insert(method.to_lowercase(), json!({}));
        }
    }
    http::ok(json!({
        "openapi": "3.1.0",
        "info": {"title": "EchoScribe API", "version": "2.1.0"},
        "paths": paths,
    }))
}

async fn docs() -> Response {
    let mut rows = String::new();
    for (method, path) in ROUTES {
        rows.push_str(&format!("<tr><td>{method}</td><td><code>{path}</code></td></tr>\n"));
    }
    Html(format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>EchoScribe API</title>\
<style>body{{background:#262624;color:#e8e4dc;font-family:Inter,system-ui,sans-serif;padding:24px}}\
table{{border-collapse:collapse}}td{{padding:4px 12px;border-bottom:1px solid #3a3936}}\
code{{color:#D97757}}</style></head><body><h1>EchoScribe API 2.1.0</h1>\
<p>Route index. Machine-readable list: <code>/openapi.json</code>.</p><table>{rows}</table></body></html>"
    ))
    .into_response()
}

/// The startup banner (same text as `main.py`).
pub fn banner(cfg: &Config) -> String {
    let line = "=".repeat(60);
    format!(
        "{line}\n  EchoScribe Speech-to-Text & Dictionary Service\n  Listening on: http://{}:{}\n  Swagger Docs: http://localhost:{}/docs\n{line}",
        cfg.host, cfg.port, cfg.port
    )
}

/// Serve an already bound listener until `shutdown` resolves.
/// Used by the desktop shell, which picks the port itself.
pub async fn serve_on<F>(listener: tokio::net::TcpListener, state: Arc<AppState>, shutdown: F) -> anyhow::Result<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    let app = router(state);
    axum::serve(listener, app).with_graceful_shutdown(shutdown).await?;
    Ok(())
}

/// Bind `host:port`, serve until Ctrl+C, then shut down gracefully.
pub async fn serve(cfg: Config) -> anyhow::Result<()> {
    let host = cfg.host.clone();
    let port = cfg.port;
    let state = build_state(cfg)?;
    let app = router(state);
    let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
    let addr: SocketAddr = listener.local_addr()?;
    tracing::info!("Kelvra Voice listening on http://{addr}");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("Shutdown signal received, stopping server.");
        })
        .await?;
    Ok(())
}
