//! End-to-end plumbing check for the `kelvra-voice-eval` CLI.
//!
//! No real speech is used: a synthetic (silent) WAV plus a fake reference, and
//! the scripted backend that returns a fixed hypothesis. This verifies the
//! folder scan, engine wiring, dictionary post-processing and JSON output, not
//! transcription quality. Real evaluation needs the user's own recordings.

use std::process::Command;

/// Minimal 16 kHz mono PCM16 WAV of `n` silent samples.
fn silent_wav(path: &std::path::Path, samples: usize) {
    let data_len = (samples * 2) as u32;
    let mut wav: Vec<u8> = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&16_000u32.to_le_bytes());
    wav.extend_from_slice(&32_000u32.to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend(std::iter::repeat(0u8).take(samples * 2));
    std::fs::write(path, wav).unwrap();
}

fn eval_bin() -> std::path::PathBuf {
    // target/<profile>/kelvra-voice-eval, resolved from this test binary's dir.
    let mut dir = std::env::current_exe().unwrap();
    dir.pop(); // test exe
    if dir.ends_with("deps") {
        dir.pop();
    }
    let mut p = dir.join("kelvra-voice-eval");
    if cfg!(windows) {
        p.set_extension("exe");
    }
    p
}

#[test]
fn cli_scores_scripted_backend_against_a_fake_reference() {
    let bin = eval_bin();
    if !bin.exists() {
        eprintln!("skipping: {} not built yet", bin.display());
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    silent_wav(&dir.path().join("clip1.wav"), 1600);
    std::fs::write(dir.path().join("clip1.txt"), "hello world").unwrap();

    // Scripted backend returns "hello world" -> perfect WER against the fake ref.
    let out = Command::new(&bin)
        .arg(dir.path())
        .args(["--scripted", "hello world", "--engine", "windows_local", "--json"])
        .output()
        .expect("run eval");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim()).expect("JSON output");
    assert_eq!(parsed["totals"]["scored"], 1);
    assert_eq!(parsed["totals"]["raw"]["wer"], 0.0);
    assert_eq!(parsed["per_file"][0]["name"], "clip1");
}
