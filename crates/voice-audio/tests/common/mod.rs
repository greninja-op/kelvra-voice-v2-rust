//! Synthetic-signal helpers shared by the ported Python test suites.
//! No microphone, no network: every clip is generated here.

pub const SR: u32 = 16000;

/// `amplitude * sin(2 pi f t + phase)`, `t = arange(n) / SR`.
pub fn sine(seconds: f64, freq: f64, amplitude: f64) -> Vec<f64> {
    sine_phase(seconds, freq, amplitude, 0.0)
}

pub fn sine_phase(seconds: f64, freq: f64, amplitude: f64, phase: f64) -> Vec<f64> {
    let n = (SR as f64 * seconds) as usize;
    (0..n)
        .map(|i| amplitude * (2.0 * std::f64::consts::PI * freq * i as f64 / SR as f64 + phase).sin())
        .collect()
}

pub fn silence(seconds: f64) -> Vec<f64> {
    vec![0.0; (SR as f64 * seconds) as usize]
}

/// Deterministic Gaussian noise (splitmix64 + Box-Muller). Stands in for
/// `numpy.random.default_rng(seed).standard_normal`; the exact samples
/// differ from numpy, the statistics (zero mean, unit variance) do not.
pub fn noise(seconds: f64, amplitude: f64, seed: u64) -> Vec<f64> {
    let n = (SR as f64 * seconds) as usize;
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // (0, 1]
        ((z >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let u1 = next();
            let u2 = next();
            amplitude * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        })
        .collect()
}

pub fn cat(parts: &[Vec<f64>]) -> Vec<f64> {
    parts.iter().flat_map(|p| p.iter().copied()).collect()
}

/// Same as the Python test helper `floats_to_pcm_bytes`.
pub fn pcm(samples: &[f64]) -> Vec<u8> {
    voice_audio::pcm::floats_to_pcm_bytes(samples)
}

pub fn to_floats(pcm: &[u8]) -> Vec<f64> {
    voice_audio::pcm::pcm_bytes_to_floats(pcm).into_iter().map(|v| v as f64).collect()
}

pub fn rms(samples: &[f64]) -> f64 {
    voice_audio::pcm::rms_normalized(samples)
}

pub fn max_abs(samples: &[f64]) -> f64 {
    samples.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

/// Feed PCM in fixed-size chunks; return one fire flag per chunk.
pub fn feed_chunks(mut f: impl FnMut(&[u8]) -> bool, pcm: &[u8], chunk_ms: u32) -> Vec<bool> {
    let chunk_n = (SR * chunk_ms / 1000) as usize * 2;
    let mut fires = Vec::new();
    let mut i = 0;
    while i < pcm.len() {
        let end = (i + chunk_n).min(pcm.len());
        let chunk = &pcm[i..end];
        if chunk.len() < chunk_n / 2 {
            break;
        }
        fires.push(f(chunk));
        i += chunk_n;
    }
    fires
}

pub fn count(fires: &[bool]) -> usize {
    fires.iter().filter(|f| **f).count()
}

/// Rust stand-in for the Python "module has no network imports" checks:
/// the source must not reach for any socket or HTTP API.
pub fn assert_no_network(name: &str, src: &str) {
    for token in [
        "std::net",
        "TcpStream",
        "TcpListener",
        "UdpSocket",
        "reqwest",
        "hyper",
        "ureq",
        "tokio::net",
        "rustls",
        "native_tls",
    ] {
        assert!(!src.contains(token), "{name} must not contain '{token}'");
    }
}

/// The VAD path must not use browser voice APIs for endpointing.
pub fn assert_no_browser_api(name: &str, src: &str) {
    for token in ["getUserMedia", "webkitSpeech", "SpeechRecognition(", "AudioContext", "navigator.mediaDevices"] {
        assert!(!src.contains(token), "{name} must not use browser API '{token}'");
    }
}

/// Test config with every path in a temp dir.
pub fn test_config(dir: &std::path::Path) -> voice_config::Config {
    voice_config::Config::for_dirs(dir, &dir.join("data"))
}
