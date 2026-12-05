//! `kelvra-voice-eval`: score a transcription engine against reference
//! transcripts in a folder (`name.wav` + `name.txt`), with and without
//! dictionary post-processing. Prints a table and a JSON summary.
//!
//! Usage:
//!   kelvra-voice-eval <folder> [--engine <id>] [--allow-cloud] [--json]
//!                     [--dictionary <dictionary.json>] [--scripted <text>]
//!
//! - Default engine is the local on-device one. A cloud engine runs only with
//!   `--allow-cloud` (which also turns local-only off); otherwise cloud is
//!   blocked and reported, never silently skipped.
//! - `--scripted <text>` injects a deterministic local backend that returns
//!   `<text>` for every clip. It exists to test the harness end to end without
//!   real recordings; it is not a real transcriber.
//!
//! There are no bundled recordings. Real evaluation needs your own audio.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Value};
use voice_config::{Config, CredentialVault};
use voice_engines::transcription::local_backends::{LocalAsrBackend, LocalBackendKind};
use voice_engines::transcription::{EngineRegistry, RegistryParts, WindowsLocalEngine};
use voice_engines::{Endpoints, TranscriberEngine};
use voice_eval::{error_rates, round4};
use voice_store::{CorrectionDictionary, EchoScribeDb};

struct ScriptedBackend(String);

impl LocalAsrBackend for ScriptedBackend {
    fn name(&self) -> String {
        "scripted-eval-backend".into()
    }
    fn kind(&self) -> LocalBackendKind {
        LocalBackendKind::Other
    }
    fn transcribe(&self, _samples_16k: &[f32]) -> anyhow::Result<String> {
        Ok(self.0.clone())
    }
}

struct Args {
    folder: PathBuf,
    engine: String,
    allow_cloud: bool,
    json_only: bool,
    dictionary: Option<PathBuf>,
    scripted: Option<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut folder: Option<PathBuf> = None;
    let mut engine = "auto".to_string();
    let mut allow_cloud = false;
    let mut json_only = false;
    let mut dictionary: Option<PathBuf> = None;
    let mut scripted: Option<String> = None;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--engine" => engine = it.next().ok_or("--engine needs a value")?,
            "--allow-cloud" => allow_cloud = true,
            "--json" => json_only = true,
            "--dictionary" => dictionary = Some(PathBuf::from(it.next().ok_or("--dictionary needs a path")?)),
            "--scripted" => scripted = Some(it.next().ok_or("--scripted needs text")?),
            "-h" | "--help" => return Err("help".into()),
            other if other.starts_with("--") => return Err(format!("unknown flag {other}")),
            other => folder = Some(PathBuf::from(other)),
        }
    }
    Ok(Args {
        folder: folder.ok_or("missing <folder> argument")?,
        engine,
        allow_cloud,
        json_only,
        dictionary,
        scripted,
    })
}

/// WAV files paired with a same-stem `.txt` reference, sorted by name.
fn collect_pairs(folder: &Path) -> anyhow::Result<Vec<(String, PathBuf, PathBuf)>> {
    let mut pairs = Vec::new();
    for entry in std::fs::read_dir(folder)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("wav")) != Some(true) {
            continue;
        }
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
        let txt = path.with_extension("txt");
        if txt.is_file() {
            pairs.push((stem, path, txt));
        }
    }
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(pairs)
}

#[tokio::main]
async fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            if e == "help" {
                eprintln!("usage: kelvra-voice-eval <folder> [--engine <id>] [--allow-cloud] [--json] [--dictionary <path>] [--scripted <text>]");
                std::process::exit(0);
            }
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(args).await {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

async fn run(args: Args) -> anyhow::Result<()> {
    let base = voice_config::discover_base_dir();
    let mut cfg = Config::from_env_with_base(&base);
    // Cloud runs only when explicitly allowed; that also disables local-only.
    if args.allow_cloud {
        cfg.local_only_mode = false;
    } else {
        cfg.local_only_mode = true;
    }
    let cfg = Arc::new(cfg);

    let vault = Arc::new(CredentialVault::new(&cfg.paths.data_dir));
    let db = Arc::new(EchoScribeDb::open(&cfg.paths.db_path)?);

    let endpoints = Endpoints::default();
    let mut parts = RegistryParts::from_config(cfg.clone(), vault.clone(), &endpoints);
    if let Some(text) = &args.scripted {
        parts.windows_local = Arc::new(WindowsLocalEngine::with_backend(Arc::new(ScriptedBackend(text.clone()))));
    }
    let registry = Arc::new(EngineRegistry::from_parts(parts, &args.engine));
    let transcriber = TranscriberEngine::new(&cfg, registry.clone()).with_local_only(cfg.local_only_mode);

    let dict_file = args.dictionary.clone().unwrap_or_else(|| cfg.paths.dictionary_file.clone());
    let mut dictionary =
        CorrectionDictionary::new(db.clone(), &dict_file, &cfg.paths.snippets_file, &cfg.paths.suggestions_file);

    let pairs = collect_pairs(&args.folder)?;
    if pairs.is_empty() {
        anyhow::bail!(
            "No `name.wav` + `name.txt` pairs found in {}. Real evaluation needs your own recordings.",
            args.folder.display()
        );
    }

    let mut rows: Vec<Value> = Vec::new();
    let (mut sum_wer_raw, mut sum_cer_raw, mut sum_wer_dict, mut sum_cer_dict, mut sum_lat, mut ok_count) =
        (0.0, 0.0, 0.0, 0.0, 0.0f64, 0usize);

    for (name, wav_path, txt_path) in &pairs {
        let audio = std::fs::read(wav_path)?;
        let reference = std::fs::read_to_string(txt_path)?;
        let t0 = Instant::now();
        let res = transcriber.transcribe_audio_bytes(&audio, "clip.wav", None).await;
        let latency_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
        let success = res.get("success").and_then(Value::as_bool) == Some(true);
        if !success {
            let err = res.get("error").and_then(Value::as_str).unwrap_or("unknown").to_string();
            rows.push(json!({"name": name, "error": err}));
            continue;
        }
        let raw = res.get("transcript").and_then(Value::as_str).unwrap_or("").to_string();
        let applied = dictionary.apply(&raw, "clean", false, None, None);
        let dicted = applied.get("corrected").and_then(Value::as_str).unwrap_or("").to_string();

        let er_raw = error_rates(&reference, &raw);
        let er_dict = error_rates(&reference, &dicted);
        sum_wer_raw += er_raw.wer;
        sum_cer_raw += er_raw.cer;
        sum_wer_dict += er_dict.wer;
        sum_cer_dict += er_dict.cer;
        sum_lat += latency_ms;
        ok_count += 1;

        rows.push(json!({
            "name": name,
            "latency_ms": latency_ms,
            "raw": {"wer": round4(er_raw.wer), "cer": round4(er_raw.cer)},
            "with_dictionary": {"wer": round4(er_dict.wer), "cer": round4(er_dict.cer)},
            "hypothesis_raw": raw,
            "hypothesis_dict": dicted,
        }));
    }

    let n = ok_count.max(1) as f64;
    let totals = json!({
        "files": pairs.len(),
        "scored": ok_count,
        "engine": transcriber.active_engine_name(),
        "local_only": cfg.local_only_mode,
        "avg_latency_ms": round4(sum_lat / n),
        "raw": {"wer": round4(sum_wer_raw / n), "cer": round4(sum_cer_raw / n)},
        "with_dictionary": {"wer": round4(sum_wer_dict / n), "cer": round4(sum_cer_dict / n)},
    });
    let out = json!({"per_file": rows, "totals": totals});

    if args.json_only {
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!("Kelvra Voice evaluation ({} files, engine: {})", pairs.len(), transcriber.active_engine_name());
    println!("{:<20} {:>10} {:>10} {:>10} {:>10} {:>10}", "file", "WER", "CER", "WER+dict", "CER+dict", "latency");
    for row in &rows {
        let name = row.get("name").and_then(Value::as_str).unwrap_or("?");
        if let Some(err) = row.get("error").and_then(Value::as_str) {
            println!("{name:<20} {:>10} ERROR: {err}", "-");
            continue;
        }
        println!(
            "{:<20} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>9.1}ms",
            name,
            row["raw"]["wer"].as_f64().unwrap_or(0.0),
            row["raw"]["cer"].as_f64().unwrap_or(0.0),
            row["with_dictionary"]["wer"].as_f64().unwrap_or(0.0),
            row["with_dictionary"]["cer"].as_f64().unwrap_or(0.0),
            row["latency_ms"].as_f64().unwrap_or(0.0),
        );
    }
    println!(
        "{:<20} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>9.1}ms",
        "TOTAL",
        totals["raw"]["wer"].as_f64().unwrap_or(0.0),
        totals["raw"]["cer"].as_f64().unwrap_or(0.0),
        totals["with_dictionary"]["wer"].as_f64().unwrap_or(0.0),
        totals["with_dictionary"]["cer"].as_f64().unwrap_or(0.0),
        totals["avg_latency_ms"].as_f64().unwrap_or(0.0),
    );
    println!("\nJSON:\n{}", serde_json::to_string(&out)?);
    Ok(())
}
