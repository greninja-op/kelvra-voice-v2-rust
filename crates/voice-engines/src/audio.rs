//! Audio input decoding for local engines.
//!
//! Cloud engines (Groq, Sarvam, OpenAI) receive the original upload bytes
//! unchanged. Local engines need 16 kHz mono f32 PCM, which
//! [`decode_to_pcm16k_mono`] produces from:
//! - WAV (PCM / float / extensible), FLAC, Ogg/Vorbis, MP3, MP4/AAC-LC: decoded
//!   in pure Rust by symphonia.
//! - Raw 16-bit little-endian mono 16 kHz PCM (what `/api/transcribe/chunk` and
//!   `/ws/transcribe` carry) when no container is recognised and the MIME type is
//!   absent or PCM-like.
//!
//! WebM/Opus (the browser HUD default, `audio/webm;codecs=opus`) is NOT
//! decodable here: symphonia can demux the WebM (Matroska) container but has no
//! Opus decoder, and every Opus decoder crate needs the C libopus. That case
//! returns [`DecodeError::OpusUnsupported`] with a clear message.
use std::io::Cursor;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL, CODEC_TYPE_OPUS};
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Message used whenever WebM/Opus reaches a local engine.
pub const OPUS_UNSUPPORTED_MESSAGE: &str = "WebM/Opus audio cannot be decoded for local engines in this build \
(no pure-Rust Opus decoder). Send WAV/FLAC/Ogg-Vorbis/MP3 or raw 16 kHz PCM, or use a cloud engine \
(Groq, Sarvam), which accepts the original bytes.";

#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    #[error("{OPUS_UNSUPPORTED_MESSAGE}")]
    OpusUnsupported,
    #[error("unsupported or unrecognised audio format: {0}")]
    Unsupported(String),
    #[error("audio decode failed: {0}")]
    Failed(String),
}

/// Container detected from magic bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioContainer {
    Wav,
    Ogg,
    Flac,
    Mp3,
    /// EBML header: WebM or Matroska.
    WebM,
    Mp4,
    Unknown,
}

pub fn sniff_container(bytes: &[u8]) -> AudioContainer {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return AudioContainer::Wav;
    }
    if bytes.starts_with(b"RIFF") {
        return AudioContainer::Wav;
    }
    if bytes.starts_with(b"OggS") {
        return AudioContainer::Ogg;
    }
    if bytes.starts_with(b"fLaC") {
        return AudioContainer::Flac;
    }
    if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        return AudioContainer::WebM;
    }
    if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
        return AudioContainer::Mp4;
    }
    if bytes.starts_with(b"ID3") || (bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0) {
        return AudioContainer::Mp3;
    }
    AudioContainer::Unknown
}

fn mime_is_pcm(mime: Option<&str>) -> bool {
    match mime.map(|m| m.trim().to_ascii_lowercase()) {
        None => true,
        Some(m) => {
            m.is_empty()
                || m.starts_with("audio/pcm")
                || m.starts_with("audio/l16")
                || m.starts_with("audio/raw")
                || m.starts_with("audio/x-raw")
                || m.starts_with("application/octet-stream")
        }
    }
}

fn mime_is_opus(mime: Option<&str>) -> bool {
    mime.map(|m| {
        let m = m.to_ascii_lowercase();
        m.contains("opus") || m.starts_with("audio/webm") || m.starts_with("video/webm")
    })
    .unwrap_or(false)
}

/// Raw signed 16-bit little-endian PCM to f32 in [-1, 1). A trailing odd byte is dropped.
pub fn pcm16le_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect()
}

/// Wrap 16-bit PCM in a canonical 44-byte WAV header.
pub fn wav_from_pcm16(pcm: &[u8], sample_rate: u32, channels: u16) -> Vec<u8> {
    let data_len = pcm.len() as u32;
    let block_align = channels * 2;
    let byte_rate = sample_rate * block_align as u32;
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

/// Linear-interpolation resample of mono samples.
fn resample_linear(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate || input.is_empty() || from_rate == 0 {
        return input.to_vec();
    }
    let ratio = from_rate as f64 / to_rate as f64;
    let out_len = ((input.len() as f64) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let a = input[idx.min(input.len() - 1)];
        let b = input[(idx + 1).min(input.len() - 1)];
        out.push(a + (b - a) * frac);
    }
    out
}

fn extension_for(container: AudioContainer) -> Option<&'static str> {
    match container {
        AudioContainer::Wav => Some("wav"),
        AudioContainer::Ogg => Some("ogg"),
        AudioContainer::Flac => Some("flac"),
        AudioContainer::Mp3 => Some("mp3"),
        AudioContainer::WebM => Some("webm"),
        AudioContainer::Mp4 => Some("m4a"),
        AudioContainer::Unknown => None,
    }
}

fn decode_with_symphonia(bytes: &[u8], container: AudioContainer, mime: Option<&str>) -> Result<Vec<f32>, DecodeError> {
    let mss = MediaSourceStream::new(Box::new(Cursor::new(bytes.to_vec())), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = extension_for(container) {
        hint.with_extension(ext);
    }
    if let Some(m) = mime {
        let base = m.split(';').next().unwrap_or("").trim();
        if !base.is_empty() {
            hint.mime_type(base);
        }
    }
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| {
            if container == AudioContainer::WebM || mime_is_opus(mime) {
                DecodeError::OpusUnsupported
            } else {
                DecodeError::Unsupported(e.to_string())
            }
        })?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| DecodeError::Unsupported("no audio track".into()))?;
    if track.codec_params.codec == CODEC_TYPE_OPUS {
        return Err(DecodeError::OpusUnsupported);
    }
    let track_id = track.id;
    let mut rate = track.codec_params.sample_rate.unwrap_or(TARGET_SAMPLE_RATE);
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| DecodeError::Unsupported(e.to_string()))?;
    let mut mono: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymError::ResetRequired) => break,
            Err(e) => return Err(DecodeError::Failed(e.to_string())),
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                rate = spec.rate;
                let channels = spec.channels.count().max(1);
                let mut sb = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
                sb.copy_interleaved_ref(decoded);
                for frame in sb.samples().chunks(channels) {
                    mono.push(frame.iter().sum::<f32>() / channels as f32);
                }
            }
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(DecodeError::Failed(e.to_string())),
        }
    }
    Ok(resample_linear(&mono, rate, TARGET_SAMPLE_RATE))
}

/// Decode any supported input to 16 kHz mono f32 samples.
///
/// `mime` is the upload's content type when known (for example
/// `audio/webm;codecs=opus`). Empty input yields an empty vector.
pub fn decode_to_pcm16k_mono(bytes: &[u8], mime: Option<&str>) -> anyhow::Result<Vec<f32>> {
    Ok(decode_to_pcm16k_mono_typed(bytes, mime)?)
}

/// Same as [`decode_to_pcm16k_mono`] with a typed error.
pub fn decode_to_pcm16k_mono_typed(bytes: &[u8], mime: Option<&str>) -> Result<Vec<f32>, DecodeError> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let container = sniff_container(bytes);
    if container == AudioContainer::Unknown {
        if mime_is_opus(mime) {
            return Err(DecodeError::OpusUnsupported);
        }
        if mime_is_pcm(mime) {
            return Ok(pcm16le_to_f32(bytes));
        }
    }
    match decode_with_symphonia(bytes, container, mime) {
        Err(e) if container == AudioContainer::WebM && mime_is_opus(mime) && !matches!(e, DecodeError::OpusUnsupported) => {
            Err(DecodeError::OpusUnsupported)
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_pcm(rate: u32, secs: f32) -> Vec<u8> {
        let n = (rate as f32 * secs) as usize;
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = ((i as f32 / rate as f32) * 440.0 * std::f32::consts::TAU).sin() * 0.5;
            out.extend_from_slice(&((v * 32767.0) as i16).to_le_bytes());
        }
        out
    }

    #[test]
    fn wav_16k_round_trip() {
        let pcm = sine_pcm(16000, 0.5);
        let wav = wav_from_pcm16(&pcm, 16000, 1);
        assert_eq!(sniff_container(&wav), AudioContainer::Wav);
        let s = decode_to_pcm16k_mono(&wav, Some("audio/wav")).unwrap();
        assert_eq!(s.len(), 8000);
        let direct = pcm16le_to_f32(&pcm);
        assert!((s[100] - direct[100]).abs() < 1e-3);
    }

    #[test]
    fn wav_22k_stereo_resampled_and_downmixed() {
        let mono = sine_pcm(22050, 1.0);
        let mut stereo = Vec::new();
        for c in mono.chunks_exact(2) {
            stereo.extend_from_slice(c);
            stereo.extend_from_slice(c);
        }
        let wav = wav_from_pcm16(&stereo, 22050, 2);
        let s = decode_to_pcm16k_mono(&wav, None).unwrap();
        assert!((s.len() as i64 - 16000).abs() <= 2, "len {}", s.len());
    }

    #[test]
    fn empty_wav_header_decodes_to_nothing() {
        let wav = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00";
        let s = decode_to_pcm16k_mono(wav, Some("audio/wav")).unwrap();
        assert!(s.is_empty());
    }

    #[test]
    fn raw_pcm_without_container() {
        let pcm = vec![0u8; 3200];
        let s = decode_to_pcm16k_mono(&pcm, None).unwrap();
        assert_eq!(s.len(), 1600);
        let s2 = decode_to_pcm16k_mono(&pcm, Some("application/octet-stream")).unwrap();
        assert_eq!(s2.len(), 1600);
    }

    #[test]
    fn webm_opus_reports_unsupported_clearly() {
        let fake_webm = [0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42, 0x86, 0x81, 0x01, 0x00, 0x00, 0x00];
        let err = decode_to_pcm16k_mono_typed(&fake_webm, Some("audio/webm;codecs=opus")).unwrap_err();
        assert!(matches!(err, DecodeError::OpusUnsupported));
        let err2 = decode_to_pcm16k_mono_typed(&[1, 2, 3, 4], Some("audio/webm;codecs=opus")).unwrap_err();
        assert!(matches!(err2, DecodeError::OpusUnsupported));
        assert!(err2.to_string().contains("Opus"));
    }

    #[test]
    fn unknown_non_pcm_mime_is_an_error() {
        let err = decode_to_pcm16k_mono_typed(b"hello world, not audio", Some("audio/flac")).unwrap_err();
        assert!(matches!(err, DecodeError::Unsupported(_) | DecodeError::Failed(_)));
    }
}
