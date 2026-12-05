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

mod ptt;

/// Set once the tray icon exists; closing the window only hides it when the tray can bring
/// it back.
static TRAY_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn show_main(app: &tauri::AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.show();
        let _ = w.unminimize();
        let _ = w.set_focus();
    }
}

/// Tray icon with Show window / Quit, so the app can keep listening with the window hidden.
fn build_tray(app: &tauri::App) -> tauri::Result<()> {
    use tauri::menu::{Menu, MenuItem};
    use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
    let show = MenuItem::with_id(app, "show", "Show window", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit Kelvra Voice", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show, &quit])?;
    let mut tray = TrayIconBuilder::with_id("kelvra-voice")
        .tooltip("Kelvra Voice")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| match event.id().as_ref() {
            "show" => show_main(app),
            "quit" => app.exit(0),
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = event {
                show_main(tray.app_handle());
            }
        });
    if let Some(icon) = app.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.build(app)?;
    Ok(())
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

/// Paint the Windows 11 title bar with the app canvas colour so it reads as part of the
/// app. Keeps the native min/max/close buttons. Older Windows ignores these attributes.
#[cfg(windows)]
fn style_titlebar(window: &tauri::WebviewWindow) {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::Graphics::Dwm::{
        DwmSetWindowAttribute, DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR, DWMWA_TEXT_COLOR,
    };
    // COLORREF is 0x00BBGGRR.
    let canvas: u32 = 0x0024_2626; // #262624
    let cream: u32 = 0x00EA_F1F5; // #F5F1EA
    let Ok(raw) = window.hwnd() else { return };
    let hwnd = HWND(raw.0);
    for (attr, value) in [
        (DWMWA_CAPTION_COLOR, canvas),
        (DWMWA_BORDER_COLOR, canvas),
        (DWMWA_TEXT_COLOR, cream),
    ] {
        let result = unsafe {
            DwmSetWindowAttribute(
                hwnd,
                attr,
                &value as *const u32 as *const std::ffi::c_void,
                std::mem::size_of::<u32>() as u32,
            )
        };
        match result {
            Ok(()) => tracing::info!("titlebar attribute {:?} set to {:#08x}", attr, value),
            Err(e) => tracing::warn!("titlebar attribute {:?} not applied: {e}", attr),
        }
    }
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cfg = voice_config::Config::from_env();
    let data_dir = cfg.paths.data_dir.clone();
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

    // The HUD is bundled into the app (frontendDist = ui/), as in KELVRA Bench. It reaches the
    // in-process server through window.KELVRA_BASE, which the page reads before any script runs.
    let base_init = format!("window.KELVRA_BASE = 'http://127.0.0.1:{port}';");
    let ptt = ptt::Ptt::new(data_dir, runtime.handle().clone(), format!("http://127.0.0.1:{port}"));
    tauri::Builder::default()
        .manage(std::sync::Mutex::new(ServerHandle { shutdown: shutdown_tx }))
        .manage(ptt.clone())
        .invoke_handler(tauri::generate_handler![
            ptt::ptt_get_config,
            ptt::ptt_set_config,
            ptt::ptt_capture_pause
        ])
        .on_window_event(|window, event| {
            // With push to talk on, closing the HUD hides it to the tray so the shortcut keeps
            // working; Quit in the tray menu exits. Without a tray, close quits as before.
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if window.label() != "main" || !TRAY_READY.load(std::sync::atomic::Ordering::SeqCst) {
                    return;
                }
                let enabled = window.app_handle().try_state::<ptt::Ptt>().map(|p| p.enabled()).unwrap_or(false);
                if enabled {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .setup(move |app| {
            let window = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .initialization_script(&base_init)
                .title("Kelvra Voice")
                .inner_size(1280.0, 800.0)
                .min_inner_size(900.0, 620.0)
                .maximized(true)
                .resizable(true)
                .background_color(tauri::window::Color(0x26, 0x26, 0x24, 0xFF))
                .build()?;
            #[cfg(windows)]
            style_titlebar(&window);
            match build_tray(app) {
                Ok(()) => TRAY_READY.store(true, std::sync::atomic::Ordering::SeqCst),
                Err(e) => tracing::warn!("tray icon unavailable, closing the window will quit: {e}"),
            }
            ptt.attach(app.handle());
            Ok(())
        })
        .build(tauri::generate_context!())?
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                if let Some(p) = app.try_state::<ptt::Ptt>() {
                    p.shutdown();
                }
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
