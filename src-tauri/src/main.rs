//! Kelvra Voice desktop app.
//!
//! Starts the Rust voice server in-process (same API as the standalone
//! `kelvra-voice` binary, default port 8765) and opens the HUD in a native
//! window. If the port is already served by another Kelvra Voice instance,
//! the window attaches to that instance instead of starting a second server.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};
use tokio::sync::oneshot;

/// Host the window connects to. The server binds `cfg.host` (default
/// 0.0.0.0, as in the Python service, so the mobile app can reach it).
fn local_url(port: u16) -> String {
    format!("http://127.0.0.1:{port}/")
}

/// True when something on `port` answers `/api/health` like Kelvra Voice.
fn existing_voice_server(port: u16) -> bool {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_millis(400)) else {
        return false;
    };
    use std::io::{Read, Write};
    let _ = s.set_read_timeout(Some(Duration::from_millis(800)));
    let req = format!("GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if s.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = Vec::new();
    let _ = s.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);
    text.starts_with("HTTP/1.1 200") && text.contains("engine")
}

struct ServerHandle {
    shutdown: Option<oneshot::Sender<()>>,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cfg = voice_config::Config::from_env();
    let runtime = tokio::runtime::Runtime::new()?;

    let mut port = cfg.port;
    let mut shutdown_tx = None;

    if existing_voice_server(port) {
        tracing::info!("Kelvra Voice already running on port {port}; attaching the window to it.");
    } else {
        let host = cfg.host.clone();
        let listener = runtime.block_on(async {
            match tokio::net::TcpListener::bind((host.as_str(), port)).await {
                Ok(l) => Ok(l),
                Err(e) => {
                    tracing::warn!("Port {port} is busy ({e}); using a free local port instead.");
                    tokio::net::TcpListener::bind(("127.0.0.1", 0)).await
                }
            }
        })?;
        port = listener.local_addr()?.port();
        let state = voice_server::build_state(cfg)?;
        let (tx, rx) = oneshot::channel::<()>();
        shutdown_tx = Some(tx);
        runtime.spawn(async move {
            let stop = async move {
                let _ = rx.await;
            };
            if let Err(e) = voice_server::serve_on(listener, state, stop).await {
                tracing::error!("Voice server stopped with an error: {e}");
            }
        });
        tracing::info!("Kelvra Voice server started on port {port}.");
    }

    let url = local_url(port);
    tauri::Builder::default()
        .manage(std::sync::Mutex::new(ServerHandle { shutdown: shutdown_tx }))
        .setup(move |app| {
            WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url.parse()?))
                .title("Kelvra Voice")
                .inner_size(1280.0, 840.0)
                .min_inner_size(900.0, 620.0)
                .resizable(true)
                .build()?;
            Ok(())
        })
        .build(tauri::generate_context!())?
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                if let Some(h) = app.try_state::<std::sync::Mutex<ServerHandle>>() {
                    if let Ok(mut g) = h.lock() {
                        if let Some(tx) = g.shutdown.take() {
                            let _ = tx.send(());
                        }
                    }
                }
            }
        });

    // Give the server a moment to finish in-flight requests.
    runtime.shutdown_timeout(Duration::from_secs(2));
    Ok(())
}
