//! PCM helpers shared by the VAD, wake-word, speaker and device modules.
//!
//! These mirror the per-module helpers in the Python service
//! (`pcm_bytes_to_floats`, `floats_to_pcm_bytes`, `strip_wav_header`,
//! `_rms_normalized`), with the same numbers.

use std::time::{SystemTime, UNIX_EPOCH};

/// 16-bit little-endian mono PCM bytes to floats in [-1, 1] (`s / 32768`).
/// An odd trailing byte is dropped.
pub fn pcm_bytes_to_floats(pcm: &[u8]) -> Vec<f32> {
    pcm.chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect()
}

/// 16-bit little-endian mono PCM bytes to i16 samples.
pub fn pcm_bytes_to_i16(pcm: &[u8]) -> Vec<i16> {
    pcm.chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

/// i16 samples to 16-bit little-endian PCM bytes.
pub fn i16_to_pcm_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Floats to 16-bit PCM bytes: clamp to [-1, 1], then `int(s * 32767)`
/// (truncation toward zero, as Python `int()`).
pub fn floats_to_pcm_bytes<T: Copy + Into<f64>>(samples: &[T]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let v: f64 = s.into();
        let c = v.clamp(-1.0, 1.0);
        let i = (c * 32767.0) as i16;
        out.extend_from_slice(&i.to_le_bytes());
    }
    out
}

/// Strip a 44-byte WAV header if present; otherwise return as-is.
/// Same naive rule as the Python helper (the header is assumed canonical).
pub fn strip_wav_header(data: &[u8]) -> &[u8] {
    if data.len() > 44 && data.starts_with(b"RIFF") {
        &data[44..]
    } else {
        data
    }
}

/// Normalized RMS in [0, 1] for float samples in [-1, 1] (computed in f64).
pub fn rms_normalized<T: Copy + Into<f64>>(samples: &[T]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let total: f64 = samples
        .iter()
        .map(|&s| {
            let v: f64 = s.into();
            v * v
        })
        .sum();
    (total / samples.len() as f64).sqrt()
}

/// Python `round(x, ndigits)` approximation with ties-to-even.
pub fn round_to(x: f64, ndigits: i32) -> f64 {
    let f = 10f64.powi(ndigits);
    let r = (x * f).round_ties_even() / f;
    if r.is_finite() {
        r
    } else {
        x
    }
}

/// Seconds since the Unix epoch as f64 (Python `time.time()`).
pub fn unix_time() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_truncation() {
        let pcm = floats_to_pcm_bytes(&[0.5f32, -0.5, 1.5, -1.5]);
        let ints = pcm_bytes_to_i16(&pcm);
        assert_eq!(ints, vec![16383, -16383, 32767, -32767]);
        let f = pcm_bytes_to_floats(&pcm);
        assert!((f[0] - 16383.0 / 32768.0).abs() < 1e-7);
        assert_eq!(pcm_bytes_to_floats(&[1, 2, 3]).len(), 1);
    }

    #[test]
    fn strip_header_rule() {
        let mut d = b"RIFF".to_vec();
        d.extend(vec![0u8; 44]);
        assert_eq!(strip_wav_header(&d).len(), 4);
        assert_eq!(strip_wav_header(b"RIFF").len(), 4);
        assert_eq!(strip_wav_header(&[1, 2, 3]).len(), 3);
    }

    #[test]
    fn python_round() {
        assert_eq!(round_to(0.123456789, 4), 0.1235);
        assert_eq!(round_to(0.0, 6), 0.0);
    }
}
