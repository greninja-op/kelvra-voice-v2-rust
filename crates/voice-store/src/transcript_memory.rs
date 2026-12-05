//! Port of `src/transcript_memory.py` (Voice P2-13).
//!
//! Conversation-scoped transcript memory helpers. Pure functions, no I/O:
//! multi-turn correction parsing, local redaction of the stored copy,
//! conversation-id normalization, and a retention expiry check. Kept byte
//! compatible with the Python module so the DB layer and server behave the
//! same way.

use std::time::{SystemTime, UNIX_EPOCH};

use once_cell::sync::Lazy;
use regex::Regex;

/// Longest conversation handle the service accepts.
pub const MAX_CONVERSATION_ID_LEN: usize = 128;

// Multi-turn correction frames. Each pattern captures the REPLACEMENT text in
// group(1). Anchored at the start so a mid-sentence "no" never fires. Flags
// `(?is)`: case-insensitive, and `.` spans newlines (Python re.DOTALL).
static CORRECTION_PATTERNS: Lazy<Vec<Regex>> = Lazy::new(|| {
    [
        r"(?is)^\s*no\s*,?\s*i\s+meant\s+(.+?)\s*$",
        r"(?is)^\s*sorry\s*,?\s*i\s+meant?\s+(.+?)\s*$",
        r"(?is)^\s*actually\s*,?\s+(.+?)\s*$",
        r"(?is)^\s*correction\s*:\s*(.+?)\s*$",
        r"(?is)^\s*no\s*,?\s*it'?s\s+(.+?)\s*$",
        r"(?is)^\s*no\s*[\x{2014}\x{2013}\-:;]\s*(.+?)\s*$",
        r"(?is)^\s*scratch\s+that\s*,?\s+(.+?)\s*$",
    ]
    .iter()
    .map(|p| Regex::new(p).expect("valid correction pattern"))
    .collect()
});

// A bare "no" with nothing after it carries no replacement, never a correction.
static BARE_NO_RX: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)^\s*no\s*[.,!?\x{2026}]*\s*$").unwrap());

static EMAIL_RX: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}").unwrap());
// International-ish phone runs: optional +, 7..15 digits with separators.
static PHONE_RX: Lazy<Regex> = Lazy::new(|| Regex::new(r"\+?\d[\d\s().-]{6,}\d").unwrap());
static LONG_DIGITS_RX: Lazy<Regex> = Lazy::new(|| Regex::new(r"\b\d{6,}\b").unwrap());
static SECRET_RX: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)\b((?:sk|pk|rk|api)[-_ ]?(?:key|live|test)?[-_ ]?[A-Za-z0-9_-]{6,}|xox[bap]-?[A-Za-z0-9-]{6,}|gh[op]_[A-Za-z0-9]{8,})\b",
    )
    .unwrap()
});

const STRIP_CHARS: &[char] = &[' ', '\t', '\n', '\r', '.', ',', '!', '?', ';', ':'];

/// Return the replacement text when `text` is a multi-turn correction.
///
/// Returns `None` for plain dictation (including dictation that merely starts
/// with "no"). The replacement must be non-empty after stripping.
pub fn parse_correction(text: &str) -> Option<String> {
    let s = text.trim();
    if s.is_empty() || s.chars().count() > 4000 {
        return None;
    }
    if BARE_NO_RX.is_match(s) {
        return None;
    }
    for rx in CORRECTION_PATTERNS.iter() {
        if let Some(caps) = rx.captures(s) {
            let replacement = caps
                .get(1)
                .map(|m| m.as_str())
                .unwrap_or("")
                .trim_matches(STRIP_CHARS);
            if !replacement.is_empty() {
                return Some(replacement.to_string());
            }
            return None;
        }
    }
    None
}

/// True when [`parse_correction`] finds a replacement.
pub fn is_correction(text: &str) -> bool {
    parse_correction(text).is_some()
}

/// Redact PII/secret-like spans. Pure function, no I/O.
///
/// Already-bracketed "[redacted:*]" tokens are preserved, so redacting twice
/// changes nothing.
pub fn redact_text(text: &str) -> String {
    let mut out = EMAIL_RX.replace_all(text, "[redacted:email]").into_owned();
    out = SECRET_RX.replace_all(&out, "[redacted:secret]").into_owned();
    // Phones before bare digit runs so "+1 (555) 123-4567" becomes one token.
    out = PHONE_RX.replace_all(&out, "[redacted:phone]").into_owned();
    out = LONG_DIGITS_RX
        .replace_all(&out, "[redacted:number]")
        .into_owned();
    out
}

/// Normalize a conversation handle. "" = ungrouped legacy turn.
///
/// `Err` when the handle exceeds [`MAX_CONVERSATION_ID_LEN`]. Whitespace-only
/// maps to "".
pub fn normalize_conversation_id(value: Option<&str>) -> Result<String, String> {
    let s = match value {
        None => return Ok(String::new()),
        Some(v) => v.trim(),
    };
    if s.is_empty() {
        return Ok(String::new());
    }
    let len = s.chars().count();
    if len > MAX_CONVERSATION_ID_LEN {
        return Err(format!(
            "conversation_id too long ({} > {})",
            len, MAX_CONVERSATION_ID_LEN
        ));
    }
    Ok(s.to_string())
}

/// Current wall-clock time as epoch seconds (matches Python `time.time()`).
pub fn now_epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// True when `timestamp` (epoch seconds) is older than the retention window.
///
/// Non-positive `retention_days` means "keep nothing with a real timestamp":
/// any finite timestamp counts as expired. A non-positive timestamp is NOT
/// expired (fail-closed toward keeping).
pub fn is_expired(timestamp: f64, retention_days: f64, now: Option<f64>) -> bool {
    if timestamp <= 0.0 {
        return false;
    }
    let reference = now.unwrap_or_else(now_epoch);
    if retention_days <= 0.0 {
        return timestamp <= reference;
    }
    (reference - timestamp) > retention_days * 86400.0
}
