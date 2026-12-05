//! Kelvra Voice offline evaluation harness.
//!
//! Word Error Rate (WER) and Character Error Rate (CER) after a light
//! normalization (lowercase, strip punctuation, collapse whitespace; number
//! words and digits are left as written). Both rates are edit distance over
//! the reference length, the standard ASR definitions.
//!
//! This crate scores a transcription engine against known reference transcripts
//! (`name.wav` + `name.txt`). There are no bundled recordings: real evaluation
//! needs the user's own audio. The CLI's plumbing is exercised with a scripted
//! backend and a synthetic WAV (see tests), never fabricated speech.

use serde::Serialize;

const PUNCT: &str = ".,;:!?\"'`()[]{}<>/\\|@#$%^&*-_=+~";

/// Lowercase, drop punctuation, collapse runs of whitespace to single spaces.
/// Digits and number words are preserved as-is.
pub fn normalize(text: &str) -> String {
    let lowered = text.to_lowercase();
    let cleaned: String = lowered.chars().map(|c| if PUNCT.contains(c) { ' ' } else { c }).collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Generic Levenshtein edit distance over any comparable slice.
pub fn edit_distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// One reference/hypothesis comparison.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ErrorRates {
    pub wer: f64,
    pub cer: f64,
    pub ref_words: usize,
    pub hyp_words: usize,
    pub word_edits: usize,
    pub char_edits: usize,
}

/// Compute WER and CER between a reference and a hypothesis. An empty reference
/// yields `0.0` when the hypothesis is also empty, else `1.0` (all insertions).
pub fn error_rates(reference: &str, hypothesis: &str) -> ErrorRates {
    let r = normalize(reference);
    let h = normalize(hypothesis);
    let rw: Vec<&str> = r.split_whitespace().collect();
    let hw: Vec<&str> = h.split_whitespace().collect();
    let word_edits = edit_distance(&rw, &hw);
    let wer = if rw.is_empty() {
        if hw.is_empty() { 0.0 } else { 1.0 }
    } else {
        word_edits as f64 / rw.len() as f64
    };

    let rc: Vec<char> = r.chars().collect();
    let hc: Vec<char> = h.chars().collect();
    let char_edits = edit_distance(&rc, &hc);
    let cer = if rc.is_empty() {
        if hc.is_empty() { 0.0 } else { 1.0 }
    } else {
        char_edits as f64 / rc.len() as f64
    };

    ErrorRates { wer, cer, ref_words: rw.len(), hyp_words: hw.len(), word_edits, char_edits }
}

/// Round to 4 decimals for stable JSON/table output.
pub fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_strips_and_collapses() {
        assert_eq!(normalize("Hello,  World!"), "hello world");
        assert_eq!(normalize("API-v2  test"), "api v2 test");
        // Numbers and number words survive.
        assert_eq!(normalize("Call 911 or nine one one"), "call 911 or nine one one");
    }

    #[test]
    fn perfect_match_is_zero() {
        let r = error_rates("the quick brown fox", "the quick brown fox");
        assert_eq!(r.wer, 0.0);
        assert_eq!(r.cer, 0.0);
    }

    #[test]
    fn one_word_wrong_in_four() {
        let r = error_rates("the quick brown fox", "the quick green fox");
        assert_eq!(r.wer, 0.25);
        assert_eq!(r.ref_words, 4);
        assert_eq!(r.word_edits, 1);
    }

    #[test]
    fn punctuation_and_case_do_not_count() {
        let r = error_rates("Hello, world.", "hello world");
        assert_eq!(r.wer, 0.0);
        assert_eq!(r.cer, 0.0);
    }

    #[test]
    fn empty_reference_cases() {
        assert_eq!(error_rates("", "").wer, 0.0);
        assert_eq!(error_rates("", "extra words").wer, 1.0);
    }

    #[test]
    fn char_rate_counts_substitution() {
        // "cat" -> "cot": one char edit over three chars.
        let r = error_rates("cat", "cot");
        assert!((r.cer - 1.0 / 3.0).abs() < 1e-9);
        assert_eq!(r.wer, 1.0);
    }

    #[test]
    fn edit_distance_generic() {
        let a = ["one", "two", "three"];
        let b = ["one", "two", "four"];
        assert_eq!(edit_distance(&a, &b), 1);
    }
}
