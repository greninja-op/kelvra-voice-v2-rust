//! Stand-in for the `piper` executable, used only by the voice-engines tests.
//!
//! Accepts `--model <onnx> --config <json> --output_raw`, reads text on stdin
//! and writes raw 16-bit PCM to stdout:
//! - text containing `FAIL`: prints an error on stderr and exits 1
//! - text containing `SLOW`: 20 chunks of 3200 bytes, 100 ms apart (barge-in tests)
//! - otherwise: 2205 samples (0.1 s at 22050 Hz)
use std::io::{Read, Write};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = args.iter().position(|a| a == "--model").and_then(|i| args.get(i + 1)).cloned();
    if !args.iter().any(|a| a == "--output_raw") {
        eprintln!("fake piper: --output_raw is required");
        std::process::exit(2);
    }
    match model {
        Some(m) if std::path::Path::new(&m).is_file() => {}
        _ => {
            eprintln!("fake piper: model file missing");
            std::process::exit(2);
        }
    }
    let mut text = String::new();
    let _ = std::io::stdin().read_to_string(&mut text);
    if text.contains("FAIL") {
        eprintln!("fake piper: synthetic failure requested");
        std::process::exit(1);
    }
    let mut out = std::io::stdout().lock();
    if text.contains("SLOW") {
        for _ in 0..20 {
            let chunk = [1u8, 2u8].repeat(1600);
            if out.write_all(&chunk).is_err() || out.flush().is_err() {
                std::process::exit(0);
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        return;
    }
    let pcm = [1u8, 2u8].repeat(2205);
    let _ = out.write_all(&pcm);
    let _ = out.flush();
}
