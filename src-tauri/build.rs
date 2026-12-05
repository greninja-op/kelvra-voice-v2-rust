fn main() {
    // Declaring the app commands makes Tauri generate `allow-<command>` permissions, so the
    // capability files decide which window may call them (default would be every window).
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(
        tauri_build::AppManifest::new().commands(&["ptt_get_config", "ptt_set_config", "ptt_capture_pause"]),
    ))
    .expect("tauri build step failed");
}
