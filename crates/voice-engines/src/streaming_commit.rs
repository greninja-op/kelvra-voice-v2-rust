//! Port of `src/streaming_commit.py` (ST-3): local Whisper streaming primitives.
//!
//! - [`SlidingWindowBuffer`]: accumulates PCM, reports when a window is ready and
//!   hands back the window while keeping an overlap tail for context.
//! - [`LocalAgreementPolicy`]: LocalAgreement-2 commit policy. Confirms the
//!   word-aligned common prefix of successive hypotheses (minus the boundary
//!   token), monotonically; the rest stays tentative.

fn common_prefix_len(a: &[String], b: &[String]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[derive(Debug, Clone)]
pub struct LocalAgreementPolicy {
    confirmed: Vec<String>,
    prev: Option<Vec<String>>,
    min_common: usize,
}

impl Default for LocalAgreementPolicy {
    fn default() -> Self {
        Self::new(1)
    }
}

impl LocalAgreementPolicy {
    pub fn new(min_common_tokens: usize) -> Self {
        Self { confirmed: Vec::new(), prev: None, min_common: min_common_tokens.max(1) }
    }

    pub fn reset(&mut self) {
        self.confirmed.clear();
        self.prev = None;
    }

    pub fn confirmed(&self) -> String {
        self.confirmed.join(" ")
    }

    /// Returns `(confirmed, tentative)`.
    pub fn update(&mut self, hypothesis: &str) -> (String, String) {
        let tokens: Vec<String> = hypothesis.split_whitespace().map(str::to_string).collect();
        if let Some(prev) = &self.prev {
            let mut common = common_prefix_len(prev, &tokens);
            // Don't confirm the boundary token while it may still be growing.
            if common > 0 && common == tokens.len() {
                common -= 1;
            }
            if common >= self.min_common && common > self.confirmed.len() {
                self.confirmed = tokens[..common].to_vec();
            }
        }
        let confirmed = self.confirmed.clone();
        let tentative: &[String] = if tokens.len() >= confirmed.len() && tokens[..confirmed.len()] == confirmed[..] {
            &tokens[confirmed.len()..]
        } else {
            // Model revised the confirmed prefix: keep confirmed, show the new
            // hypothesis as tentative so nothing already shown is lost.
            &tokens[..]
        };
        let out = (confirmed.join(" "), tentative.join(" "));
        self.prev = Some(tokens);
        out
    }
}

/// PCM accumulator with a fixed window and a retained overlap tail.
#[derive(Debug, Clone)]
pub struct SlidingWindowBuffer {
    pub window_bytes: usize,
    pub overlap_bytes: usize,
    buf: Vec<u8>,
}

impl Default for SlidingWindowBuffer {
    fn default() -> Self {
        Self::new(48_000, 16_000)
    }
}

impl SlidingWindowBuffer {
    pub fn new(window_bytes: usize, overlap_bytes: usize) -> Self {
        let window_bytes = window_bytes.max(1);
        let overlap_bytes = overlap_bytes.min(window_bytes - 1);
        Self { window_bytes, overlap_bytes, buf: Vec::new() }
    }

    pub fn reset(&mut self) {
        self.buf.clear();
    }

    pub fn pending_bytes(&self) -> usize {
        self.buf.len()
    }

    /// Append a chunk; true when at least one full window is buffered.
    pub fn add(&mut self, chunk: &[u8]) -> bool {
        self.buf.extend_from_slice(chunk);
        self.buf.len() >= self.window_bytes
    }

    /// Current window bytes; keeps an overlap tail for context.
    pub fn take_window(&mut self) -> Vec<u8> {
        let window = self.buf.clone();
        if self.overlap_bytes > 0 && self.buf.len() > self.overlap_bytes {
            self.buf = self.buf[self.buf.len() - self.overlap_bytes..].to_vec();
        } else {
            self.buf.clear();
        }
        window
    }
}

#[cfg(test)]
mod tests {
    //! Port of `tests/test_streaming_st_part3_local.py` (policy + buffer parts).
    use super::*;

    #[test]
    fn first_hypothesis_confirms_nothing() {
        let mut p = LocalAgreementPolicy::default();
        assert_eq!(p.update("hello world"), ("".into(), "hello world".into()));
    }

    #[test]
    fn common_prefix_confirmed_excluding_boundary() {
        let mut p = LocalAgreementPolicy::default();
        p.update("hello wor");
        assert_eq!(p.update("hello world"), ("hello".into(), "world".into()));
    }

    #[test]
    fn multi_token_prefix_confirmed() {
        let mut p = LocalAgreementPolicy::default();
        p.update("hello world how");
        assert_eq!(p.update("hello world how are you"), ("hello world how".into(), "are you".into()));
    }

    #[test]
    fn confirmed_is_monotonic() {
        let mut p = LocalAgreementPolicy::default();
        p.update("alpha beta");
        let (c1, _) = p.update("alpha beta gamma");
        let (c2, _) = p.update("alpha beta gamma delta");
        assert_eq!(c1, "alpha beta");
        assert_eq!(c2, "alpha beta gamma");
        assert!(c2.starts_with(&c1));
    }

    #[test]
    fn divergence_keeps_confirmed() {
        let mut p = LocalAgreementPolicy::default();
        p.update("hello world");
        let (c1, _) = p.update("hello world how");
        let (c, t) = p.update("goodbye");
        assert_eq!(c, c1);
        assert_eq!(t, "goodbye");
    }

    #[test]
    fn policy_reset() {
        let mut p = LocalAgreementPolicy::default();
        p.update("a b");
        p.update("a b c");
        p.reset();
        assert_eq!(p.update("a b"), ("".into(), "a b".into()));
    }

    #[test]
    fn not_ready_until_window() {
        let mut b = SlidingWindowBuffer::new(100, 20);
        assert!(!b.add(&[b'x'; 60]));
        assert!(b.add(&[b'x'; 60]));
    }

    #[test]
    fn take_window_retains_overlap() {
        let mut b = SlidingWindowBuffer::new(100, 20);
        b.add(&[b'a'; 100]);
        assert_eq!(b.take_window().len(), 100);
        assert_eq!(b.pending_bytes(), 20);
        b.add(&[b'b'; 80]);
        assert!(b.add(&[b'b'; 20]));
        assert!(b.pending_bytes() >= 100);
    }

    #[test]
    fn overlap_bounded() {
        let b = SlidingWindowBuffer::new(100, 500);
        assert!(b.overlap_bytes < b.window_bytes);
    }

    #[test]
    fn buffer_reset() {
        let mut b = SlidingWindowBuffer::new(10, 2);
        b.add(&[b'x'; 20]);
        b.reset();
        assert_eq!(b.pending_bytes(), 0);
    }
}
