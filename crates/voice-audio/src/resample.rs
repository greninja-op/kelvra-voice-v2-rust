//! Streaming sample-rate conversion to the 16 kHz capture rate.
//!
//! Linear interpolation, with two cascaded second-order Butterworth low-pass sections in front of
//! it when downsampling so content above the target Nyquist does not fold
//! back. This is speech-grade, not mastering-grade: it is meant for mic input
//! and uploaded clips headed to STT, VAD and the speaker embedder.

/// RBJ biquad low-pass, direct form I, run at the source rate.
#[derive(Debug, Clone)]
struct LowPass {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl LowPass {
    fn new(sample_rate: f64, cutoff: f64) -> Self {
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let w0 = 2.0 * std::f64::consts::PI * cutoff / sample_rate;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w0) / 2.0) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: ((1.0 - cos_w0) / 2.0) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// Stateful resampler: feed chunks of mono samples at `src_rate`, get
/// samples at `dst_rate`. Chunk boundaries do not introduce clicks.
#[derive(Debug, Clone)]
pub struct StreamResampler {
    src_rate: u32,
    dst_rate: u32,
    step: f64,
    pos: f64,
    prev: Option<f32>,
    lowpass: Option<[LowPass; 2]>,
}

impl StreamResampler {
    pub fn new(src_rate: u32, dst_rate: u32) -> Self {
        let src = src_rate.max(1);
        let dst = dst_rate.max(1);
        let lowpass = if src > dst {
            Some([LowPass::new(src as f64, dst as f64 * 0.45), LowPass::new(src as f64, dst as f64 * 0.45)])
        } else {
            None
        };
        Self {
            src_rate: src,
            dst_rate: dst,
            step: src as f64 / dst as f64,
            pos: 0.0,
            prev: None,
            lowpass,
        }
    }

    pub fn src_rate(&self) -> u32 {
        self.src_rate
    }

    pub fn dst_rate(&self) -> u32 {
        self.dst_rate
    }

    /// Convert one chunk. Pass-through when the rates are equal.
    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if self.src_rate == self.dst_rate {
            return input.to_vec();
        }
        if input.is_empty() {
            return Vec::new();
        }
        let mut buf: Vec<f32> = Vec::with_capacity(input.len() + 1);
        if let Some(p) = self.prev {
            buf.push(p);
        }
        match self.lowpass.as_mut() {
            Some([a, b]) => buf.extend(input.iter().map(|&s| b.process(a.process(s as f64)) as f32)),
            None => buf.extend_from_slice(input),
        }
        let mut out = Vec::with_capacity((input.len() as f64 / self.step) as usize + 2);
        let last_idx = buf.len() - 1;
        while self.pos < last_idx as f64 {
            let i = self.pos.floor() as usize;
            let frac = (self.pos - i as f64) as f32;
            out.push(buf[i] * (1.0 - frac) + buf[i + 1] * frac);
            self.pos += self.step;
        }
        self.pos -= last_idx as f64;
        self.prev = Some(buf[last_idx]);
        out
    }
}

/// One-shot conversion of a whole clip.
pub fn resample(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    let mut r = StreamResampler::new(src_rate, dst_rate);
    let mut out = r.process(input);
    // Flush the final sample so the output length tracks the duration.
    if src_rate != dst_rate && !input.is_empty() {
        let expected = (input.len() as f64 * dst_rate as f64 / src_rate as f64).round() as usize;
        let last = *out.last().unwrap_or(&input[input.len() - 1]);
        while out.len() < expected {
            out.push(last);
        }
        out.truncate(expected.max(1));
    }
    out
}

/// Average interleaved frames down to mono.
pub fn downmix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    interleaved
        .chunks_exact(channels)
        .map(|f| f.iter().sum::<f32>() / channels as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(sr: u32, secs: f64, freq: f64) -> Vec<f32> {
        let n = (sr as f64 * secs) as usize;
        (0..n)
            .map(|i| (0.5 * (2.0 * std::f64::consts::PI * freq * i as f64 / sr as f64).sin()) as f32)
            .collect()
    }

    #[test]
    fn length_tracks_duration() {
        let x = sine(48000, 1.0, 440.0);
        assert_eq!(resample(&x, 48000, 16000).len(), 16000);
        let y = sine(8000, 0.5, 440.0);
        assert_eq!(resample(&y, 8000, 16000).len(), 8000);
        let z = sine(44100, 1.0, 440.0);
        assert_eq!(resample(&z, 44100, 16000).len(), 16000);
    }

    #[test]
    fn chunked_matches_whole() {
        let x = sine(48000, 0.5, 300.0);
        let whole = StreamResampler::new(48000, 16000).process(&x);
        let mut r = StreamResampler::new(48000, 16000);
        let mut chunked = Vec::new();
        for c in x.chunks(480) {
            chunked.extend(r.process(c));
        }
        assert_eq!(whole.len(), chunked.len());
        for (a, b) in whole.iter().zip(chunked.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn keeps_in_band_tone_level() {
        let x = sine(48000, 1.0, 440.0);
        let y = resample(&x, 48000, 16000);
        let rms_in = crate::pcm::rms_normalized(&x[4800..]);
        let rms_out = crate::pcm::rms_normalized(&y[1600..]);
        assert!((rms_in - rms_out).abs() < 0.02, "{rms_in} vs {rms_out}");
    }

    #[test]
    fn attenuates_above_target_nyquist() {
        let x = sine(48000, 1.0, 12000.0);
        let y = resample(&x, 48000, 16000);
        assert!(crate::pcm::rms_normalized(&y[1600..]) < 0.05);
    }

    #[test]
    fn downmix_averages() {
        assert_eq!(downmix_to_mono(&[1.0, 0.0, 0.5, 0.5], 2), vec![0.5, 0.5]);
    }
}
