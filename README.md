# Kelvra Voice v2 (Rust)

Rust port of Kelvra Voice (formerly EchoScribe), the Python/FastAPI speech service in
`kelvra-voice/`. Same HTTP API on port 8765, same HUD, same data files, plus a Tauri v2
desktop app.

## Layout

| Path | What it is | Ported from |
|---|---|---|
| `crates/voice-config` | Settings from env, latency tracker, credential vault | `config.py`, `latency.py`, `auth/credential_vault.py` |
| `crates/voice-store` | SQLite store (FTS5 search), correction dictionary, dictation packs, transcript memory | `db.py`, `dictionary.py`, `dictation_packs.py`, `transcript_memory.py` |
| `crates/voice-text` | Flow intelligence, transforms, notetaker, style settings, live partials hub (SSE), mobile relay | `flow_intelligence.py`, `transforms.py`, `notetaker.py`, `style_manager.py`, `partials_stream.py`, `mobile_relay.py` |
| `crates/voice-audio` | VAD, wake word, speaker profiles, audio devices and capture (cpal), WAV helpers | `vad.py`, `wake_word.py`, `speakers.py`, `audio_devices.py`, `audio_capture.py` |
| `crates/voice-engines` | Speech-to-text engines (Groq, Sarvam incl. realtime, model API, macOS, Windows local), text-to-speech (Deepgram, Sarvam, Piper), audio decoding | `transcription/*`, `tts/*`, `sarvam_realtime.py`, `streaming_commit.py`, `transcriber.py` |
| `crates/voice-server` | Axum server: every route of `server.py`, `/ws/transcribe`, SSE, static HUD. Binary `kelvra-voice` | `server.py`, `main.py` |
| `src-tauri` | Desktop app `kelvra-voice-app`: starts the server in-process and opens the HUD in a window | new |
| `ui/` | The HUD (copy of `kelvra-voice/static/`) | `static/` |
| `packs/` | Dictation packs (code, legal, medical) | `src/packs/` |
| `data/` | Seed files. Runtime files (`echoscribe.db`, `audio_devices.json`, `.vault.enc`, history, stats) are git-ignored | `data/` |

## Run

```powershell
cargo run --release -p voice-server          # server only, http://localhost:8765
cargo run --release -p kelvra-voice-app      # desktop app (server + window)
```

Run from the repo root, or set `KELVRA_VOICE_HOME` to the folder that holds `ui/`, `data/`
and `packs/`. The environment variables are the same as the Python service
(`ECHOSCRIBE_PORT`, `ECHOSCRIBE_HOST`, `ECHOSCRIBE_LOCAL_ONLY`, `KELVRA_VAD_*`,
`KELVRA_WAKE_*`, `SARVAM_*`, `KELVRA_PIPER_DIR`, `KELVRA_MOBILE_RELAY`, ...). Extra:
`KELVRA_NATIVE_MIC=0` turns off the native microphone on `/api/dictate/start`,
`KELVRA_PIPER_BIN` points at a `piper` executable, `KELVRA_VOICE_NO_KEYRING=1` keeps keys
in `data/.vault.enc` instead of the OS credential store.

If port 8765 already serves Kelvra Voice, the desktop app attaches its window to it. If the
port is taken by something else, the app uses a free local port.

The desktop app bundles `ui/` at build time (same layout as KELVRA Bench), so UI changes need
`cargo build --release -p kelvra-voice-app` before they show in the app. Dropdowns, checkboxes and
tooltips use `ui/js/kelvra_controls.js`, copied from Bench. For a headless UI screenshot (no window),
run `powershell -File scripts\ui-snap.ps1 -Out shot.png`.

## Test

```powershell
cargo test --workspace --exclude kelvra-voice-app
```

Tests use temp data folders, local mock HTTP servers and a scripted speech backend. They need
no microphone, no internet and no API keys.

## Differences from the Python service

- **Local-only mode is enforced in more places.** With local-only on, transforms and the
  notetaker use their offline rules (Python still called Groq), and the chunk/WebSocket
  streaming routes never open a cloud engine session.
- **No fake transcripts.** Python returned canned "simulation" text when no local model was
  installed. The Rust engines report `available: false` with a reason, and transcription
  returns an error.
- **Local speech-to-text needs a model and an optional build feature.** The default build has
  no on-device STT backend (whisper.cpp bindings need cmake and clang). WebM/Opus from the
  browser can be sent to cloud engines unchanged, but cannot be decoded for local engines.
- **Piper runs as the `piper` executable**, not the Python package.
- **Native microphone.** `/api/dictate/start` opens the microphone through cpal.
- **OS keyring entries are not shared with Python** (different crate, different entry names).
  The `data/.vault.enc` fallback file format is the same.
- `/docs` is a route index, not Swagger UI. Request bodies are capped at 64 MiB.

## Repos

- Standalone: https://github.com/greninja-op/kelvra-voice-v2-rust
- Mirrored in the KELVRA monorepo under `kelvra-voice-v2-rust/`.
