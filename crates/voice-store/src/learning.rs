//! Phase B: correction classification and evidence-gated learning primitives.
//!
//! A user edit to a transcript becomes a *correction event*. Events are
//! classified so that only genuine vocabulary mishearings are ever learned:
//!
//! - [`CorrectionKind::Case`]      only letter-case changed (e.g. `api` -> `API`)
//! - [`CorrectionKind::Formatting`] only punctuation/whitespace changed
//! - [`CorrectionKind::Substitution`] one token swapped for a similar-sounding
//!   or small-edit-distance token (`colonel` -> `kernel`)
//! - [`CorrectionKind::Merge`]     two spoken tokens merged into one written
//!   token (`fast api` -> `FastAPI`)
//! - [`CorrectionKind::Rewrite`]   anything larger (multi-word or unrelated):
//!   never learned as vocabulary.
//!
//! Only `Substitution` and `Merge` are vocabulary-learnable. Promotion to an
//! active rule is gated by [`EvidenceGate`] (see [`crate::dictionary`]).

use sha2::{Digest, Sha256};

/// Default independent observations before a candidate is promoted.
pub const DEFAULT_MIN_OBSERVATIONS: i64 = 2;
/// Suppression window (days) after a learned rule is removed.
pub const SUPPRESSION_DAYS: f64 = 30.0;

/// How a correction changed the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorrectionKind {
    Case,
    Formatting,
    Substitution,
    Merge,
    Rewrite,
}

impl CorrectionKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            CorrectionKind::Case => "case",
            CorrectionKind::Formatting => "formatting",
            CorrectionKind::Substitution => "substitution",
            CorrectionKind::Merge => "merge",
            CorrectionKind::Rewrite => "rewrite",
        }
    }

    /// Only substitutions and merges are ever learned as dictionary rules.
    pub fn is_vocabulary(&self) -> bool {
        matches!(self, CorrectionKind::Substitution | CorrectionKind::Merge)
    }
}

const PUNCT: &str = ".,;:!?\"'`()[]{}<>/\\|@#$%^&*-_=+~";

fn strip_punct(s: &str) -> String {
    s.chars().filter(|c| !PUNCT.contains(*c)).collect()
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn tokens(s: &str) -> Vec<String> {
    s.split_whitespace().map(|t| t.trim_matches(|c| PUNCT.contains(c)).to_string()).filter(|t| !t.is_empty()).collect()
}

/// Classify a `wrong -> right` correction. Inputs are the changed text spans,
/// not whole transcripts.
pub fn classify(wrong: &str, right: &str) -> CorrectionKind {
    let w = wrong.trim();
    let r = right.trim();

    // Case-only: identical once lowercased.
    if w.to_lowercase() == r.to_lowercase() {
        return CorrectionKind::Case;
    }
    // Formatting-only: identical once punctuation and spacing are normalized.
    let wn = collapse_ws(&strip_punct(w)).to_lowercase();
    let rn = collapse_ws(&strip_punct(r)).to_lowercase();
    if wn == rn {
        return CorrectionKind::Formatting;
    }

    let wt = tokens(w);
    let rt = tokens(r);

    // Two spoken tokens merged into one written token.
    if wt.len() == 2 && rt.len() == 1 {
        return CorrectionKind::Merge;
    }

    // One token swapped for a plausibly mis-heard token.
    if wt.len() == 1 && rt.len() == 1 {
        if crate::phonetics::phonetically_similar(&wt[0], &rt[0]) {
            return CorrectionKind::Substitution;
        }
        return CorrectionKind::Rewrite;
    }

    CorrectionKind::Rewrite
}

/// Stable 16-hex-char fingerprint of a surrounding sentence. Full transcripts
/// are never stored; only this hash plus the changed spans are kept.
pub fn context_hash(sentence: &str) -> String {
    let norm = collapse_ws(&sentence.to_lowercase());
    let digest = Sha256::digest(norm.as_bytes());
    hex::encode(&digest[..8])
}

/// Read and clamp `KELVRA_LEARN_MIN_OBSERVATIONS` (default 2, range 1-10).
pub fn min_observations_from_env() -> i64 {
    std::env::var("KELVRA_LEARN_MIN_OBSERVATIONS")
        .ok()
        .and_then(|v| v.trim().parse::<i64>().ok())
        .unwrap_or(DEFAULT_MIN_OBSERVATIONS)
        .clamp(1, 10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_case_and_formatting() {
        assert_eq!(classify("api", "API"), CorrectionKind::Case);
        assert_eq!(classify("github", "GitHub"), CorrectionKind::Case);
        assert_eq!(classify("hello world", "hello, world"), CorrectionKind::Formatting);
        assert_eq!(classify("done", "done."), CorrectionKind::Formatting);
    }

    #[test]
    fn classify_substitution_merge_rewrite() {
        assert_eq!(classify("superbase", "Supabase"), CorrectionKind::Substitution);
        assert_eq!(classify("fast api", "FastAPI"), CorrectionKind::Merge);
        // Unrelated single-token swap is a rewrite, not vocabulary.
        assert_eq!(classify("cat", "elephant"), CorrectionKind::Rewrite);
        // Multi-word change is a rewrite.
        assert_eq!(classify("the quick brown fox", "a slow red dog"), CorrectionKind::Rewrite);
    }

    #[test]
    fn only_vocab_kinds_learn() {
        assert!(CorrectionKind::Substitution.is_vocabulary());
        assert!(CorrectionKind::Merge.is_vocabulary());
        assert!(!CorrectionKind::Case.is_vocabulary());
        assert!(!CorrectionKind::Formatting.is_vocabulary());
        assert!(!CorrectionKind::Rewrite.is_vocabulary());
    }

    #[test]
    fn context_hash_is_stable_and_normalized() {
        assert_eq!(context_hash("Hello  World"), context_hash("hello world"));
        assert_ne!(context_hash("one sentence"), context_hash("another sentence"));
        assert_eq!(context_hash("x").len(), 16);
    }

    #[test]
    fn min_obs_clamped() {
        // Default when unset.
        std::env::remove_var("KELVRA_LEARN_MIN_OBSERVATIONS");
        assert_eq!(min_observations_from_env(), 2);
    }
}
