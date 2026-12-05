//! WAV encode/decode.
//!
//! - `encode_pcm16`: PCM16 bytes to a canonical 44-byte-header WAV, the same
//!   bytes Python's `wave` module writes (`AudioCapture.stop_recording`).
//! - `decode`: any common WAV (PCM 8/16/24/32-bit, IEEE float 32/64-bit,
//!   WAVE_FORMAT_EXTENSIBLE wrapping either) to mono f32, optionally resampled.
//! - `to_mono_16k_*`: the shapes the engines want.

use crate::error::{AudioError, AudioResult};
use crate::resample::{downmix_to_mono, resample};

pub const TARGET_SAMPLE_RATE: u32 = 16000;

/// Wrap 16-bit little-endian PCM bytes in a canonical 44-byte WAV header.
/// An odd trailing byte is dropped (frame alignment).
pub fn encode_pcm16(pcm: &[u8], sample_rate: u32, channels: u16) -> Vec<u8> {
    let channels = channels.max(1);
    let frame = 2usize * channels as usize;
    let data_len = pcm.len() - pcm.len() % frame;
    let byte_rate = sample_rate * frame as u32;
    let mut out = Vec::with_capacity(44 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&(frame as u16).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    out.extend_from_slice(&pcm[..data_len]);
    out
}

/// i16 mono samples to WAV bytes.
pub fn encode_i16_mono(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    encode_pcm16(&crate::pcm::i16_to_pcm_bytes(samples), sample_rate, 1)
}

/// f32 mono samples in [-1, 1] to 16-bit WAV bytes.
pub fn encode_f32_mono(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    encode_pcm16(&crate::pcm::floats_to_pcm_bytes(samples), sample_rate, 1)
}

/// Parsed `fmt ` chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WavFormat {
    /// 1 = PCM, 3 = IEEE float (after resolving EXTENSIBLE).
    pub format_tag: u16,
    pub channels: u16,
    pub sample_rate: u32,
    pub bits_per_sample: u16,
}

/// Decoded clip: mono samples at `sample_rate`.
#[derive(Debug, Clone)]
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// Format of the source file before downmix/resample.
    pub source: WavFormat,
}

impl DecodedAudio {
    pub fn duration_seconds(&self) -> f64 {
        self.samples.len() as f64 / self.sample_rate.max(1) as f64
    }
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// True when the bytes start with a RIFF/WAVE header.
pub fn is_wav(data: &[u8]) -> bool {
    data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE"
}

/// Parse the header and return the format plus the `data` chunk payload.
pub fn parse(data: &[u8]) -> AudioResult<(WavFormat, &[u8])> {
    if !is_wav(data) {
        return Err(AudioError::invalid("Not a RIFF/WAVE file."));
    }
    let mut fmt: Option<WavFormat> = None;
    let mut payload: Option<&[u8]> = None;
    let mut i = 12usize;
    while i + 8 <= data.len() {
        let id = &data[i..i + 4];
        let size = u32_at(data, i + 4) as usize;
        let body_start = i + 8;
        // Streams written before the length is known put 0 or 0xFFFFFFFF here.
        let body_end = if size == 0 || size == u32::MAX as usize || body_start + size > data.len() {
            if id == b"data" {
                data.len()
            } else {
                body_start.saturating_add(size).min(data.len())
            }
        } else {
            body_start + size
        };
        let body = &data[body_start..body_end];
        if id == b"fmt " {
            if body.len() < 16 {
                return Err(AudioError::invalid("WAV fmt chunk is too short."));
            }
            let mut tag = u16_at(body, 0);
            let bits = u16_at(body, 14);
            if tag == 0xFFFE && body.len() >= 26 {
                // WAVE_FORMAT_EXTENSIBLE: the sub-format GUID starts with the real tag.
                tag = u16_at(body, 24);
            }
            fmt = Some(WavFormat {
                format_tag: tag,
                channels: u16_at(body, 2),
                sample_rate: u32_at(body, 4),
                bits_per_sample: bits,
            });
        } else if id == b"data" {
            payload = Some(body);
            if fmt.is_some() {
                break;
            }
        }
        // Chunks are word-aligned.
        i = body_end + (body_end - body_start) % 2;
        if body_end >= data.len() {
            break;
        }
    }
    let fmt = fmt.ok_or_else(|| AudioError::invalid("WAV file has no fmt chunk."))?;
    let payload = payload.ok_or_else(|| AudioError::invalid("WAV file has no data chunk."))?;
    if fmt.channels == 0 || fmt.sample_rate == 0 {
        return Err(AudioError::invalid("WAV header has zero channels or sample rate."));
    }
    Ok((fmt, payload))
}

fn samples_from(fmt: &WavFormat, payload: &[u8]) -> AudioResult<Vec<f32>> {
    let out: Vec<f32> = match (fmt.format_tag, fmt.bits_per_sample) {
        (1, 8) => payload.iter().map(|&b| (b as f32 - 128.0) / 128.0).collect(),
        (1, 16) => payload
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect(),
        (1, 24) => payload
            .chunks_exact(3)
            .map(|c| {
                let v = i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8;
                v as f32 / 8_388_608.0
            })
            .collect(),
        (1, 32) => payload
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0)
            .collect(),
        (3, 32) => payload
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(-1.0, 1.0))
            .collect(),
        (3, 64) => payload
            .chunks_exact(8)
            .map(|c| {
                let mut a = [0u8; 8];
                a.copy_from_slice(c);
                f64::from_le_bytes(a).clamp(-1.0, 1.0) as f32
            })
            .collect(),
        (tag, bits) => {
            return Err(AudioError::invalid(format!(
                "Unsupported WAV encoding (format tag {tag}, {bits}-bit). Use PCM or IEEE float."
            )))
        }
    };
    Ok(out)
}

/// Decode WAV bytes to mono f32. `target_rate = None` keeps the source rate.
pub fn decode(data: &[u8], target_rate: Option<u32>) -> AudioResult<DecodedAudio> {
    let (fmt, payload) = parse(data)?;
    let interleaved = samples_from(&fmt, payload)?;
    let mono = downmix_to_mono(&interleaved, fmt.channels as usize);
    let (samples, rate) = match target_rate {
        Some(r) if r != fmt.sample_rate => (resample(&mono, fmt.sample_rate, r), r),
        _ => (mono, fmt.sample_rate),
    };
    Ok(DecodedAudio { samples, sample_rate: rate, source: fmt })
}

/// Decode WAV bytes to 16 kHz mono f32 in [-1, 1].
pub fn to_mono_16k_f32(data: &[u8]) -> AudioResult<Vec<f32>> {
    Ok(decode(data, Some(TARGET_SAMPLE_RATE))?.samples)
}

/// Decode WAV bytes to 16 kHz mono i16 (rounded, clamped).
pub fn to_mono_16k_i16(data: &[u8]) -> AudioResult<Vec<i16>> {
    Ok(to_mono_16k_f32(data)?
        .into_iter()
        .map(|s| (s as f64 * 32767.0).round().clamp(-32768.0, 32767.0) as i16)
        .collect())
}

/// Normalize any upload to a 16 kHz mono 16-bit WAV. Non-WAV input is
/// assumed to already be raw 16 kHz mono PCM16 (the Python contract) and is
/// wrapped as-is.
pub fn normalize_to_16k_wav(data: &[u8]) -> AudioResult<Vec<u8>> {
    if is_wav(data) {
        let (fmt, payload) = parse(data)?;
        if fmt.format_tag == 1 && fmt.bits_per_sample == 16 && fmt.channels == 1 && fmt.sample_rate == TARGET_SAMPLE_RATE {
            return Ok(encode_pcm16(payload, TARGET_SAMPLE_RATE, 1));
        }
        return Ok(encode_i16_mono(&to_mono_16k_i16(data)?, TARGET_SAMPLE_RATE));
    }
    Ok(encode_pcm16(data, TARGET_SAMPLE_RATE, 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(sr: u32, secs: f64, freq: f64, amp: f64) -> Vec<f32> {
        let n = (sr as f64 * secs) as usize;
        (0..n)
            .map(|i| (amp * (2.0 * std::f64::consts::PI * freq * i as f64 / sr as f64).sin()) as f32)
            .collect()
    }

    fn wav_with(tag: u16, channels: u16, rate: u32, bits: u16, payload: &[u8], extensible: bool) -> Vec<u8> {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&(if extensible { 0xFFFEu16 } else { tag }).to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&rate.to_le_bytes());
        let block = channels as u32 * bits as u32 / 8;
        fmt.extend_from_slice(&(rate * block).to_le_bytes());
        fmt.extend_from_slice(&(block as u16).to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        if extensible {
            fmt.extend_from_slice(&22u16.to_le_bytes());
            fmt.extend_from_slice(&bits.to_le_bytes());
            fmt.extend_from_slice(&0u32.to_le_bytes());
            fmt.extend_from_slice(&tag.to_le_bytes());
            fmt.extend_from_slice(&[0u8; 14]);
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        out.extend_from_slice(&fmt);
        out.extend_from_slice(b"LIST");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&[1, 2, 3, 0]);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        let riff = (out.len() - 8) as u32;
        out[4..8].copy_from_slice(&riff.to_le_bytes());
        out
    }

    #[test]
    fn encode_is_canonical_44_byte_header() {
        let pcm = crate::pcm::floats_to_pcm_bytes(&sine(16000, 0.1, 440.0, 0.5));
        let wav = encode_pcm16(&pcm, 16000, 1);
        assert!(wav.starts_with(b"RIFF"));
        assert_eq!(wav.len(), 44 + pcm.len());
        assert_eq!(&wav[44..], &pcm[..]);
        let d = decode(&wav, None).unwrap();
        assert_eq!(d.sample_rate, 16000);
        assert_eq!(d.samples.len(), 1600);
        assert_eq!(d.source.bits_per_sample, 16);
    }

    #[test]
    fn decodes_stereo_float_48k_to_16k_mono() {
        let mono = sine(48000, 0.5, 300.0, 0.5);
        let mut payload = Vec::new();
        for s in &mono {
            payload.extend_from_slice(&s.to_le_bytes());
            payload.extend_from_slice(&s.to_le_bytes());
        }
        let wav = wav_with(3, 2, 48000, 32, &payload, false);
        let d = decode(&wav, Some(16000)).unwrap();
        assert_eq!(d.sample_rate, 16000);
        assert_eq!(d.samples.len(), 8000);
        assert_eq!(d.source.channels, 2);
        let r = crate::pcm::rms_normalized(&d.samples[800..]);
        assert!((r - 0.3536).abs() < 0.02, "rms {r}");
    }

    #[test]
    fn decodes_pcm24_extensible_and_pcm8() {
        let mono = sine(16000, 0.2, 440.0, 0.5);
        let mut p24 = Vec::new();
        for s in &mono {
            let v = (*s as f64 * 8_388_607.0) as i32;
            let b = v.to_le_bytes();
            p24.extend_from_slice(&b[0..3]);
        }
        let d = decode(&wav_with(1, 1, 16000, 24, &p24, true), None).unwrap();
        assert_eq!(d.samples.len(), mono.len());
        for (a, b) in d.samples.iter().zip(mono.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
        let p8: Vec<u8> = mono.iter().map(|s| ((s * 127.0) + 128.0) as u8).collect();
        let d8 = decode(&wav_with(1, 1, 16000, 8, &p8, false), None).unwrap();
        assert_eq!(d8.samples.len(), mono.len());
    }

    #[test]
    fn rejects_garbage_and_unsupported() {
        assert!(decode(b"hello", None).unwrap_err().is_invalid());
        let wav = wav_with(2, 1, 16000, 4, &[0u8; 10], false);
        assert!(decode(&wav, None).is_err());
    }

    #[test]
    fn normalize_wraps_raw_pcm_and_converts_wav() {
        let raw = vec![0u8; 3200];
        let w = normalize_to_16k_wav(&raw).unwrap();
        assert_eq!(w.len(), 44 + 3200);
        let mono = sine(8000, 0.5, 300.0, 0.5);
        let wav8k = encode_f32_mono(&mono, 8000);
        let w2 = normalize_to_16k_wav(&wav8k).unwrap();
        let d = decode(&w2, None).unwrap();
        assert_eq!(d.sample_rate, 16000);
        assert_eq!(d.samples.len(), 8000);
    }
}
