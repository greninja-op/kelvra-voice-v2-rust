//! Port of `src/flow_intelligence.py`, plus the small flow routes from
//! `src/server.py` (`/api/flow/correct`, `/api/command/apply`,
//! `/api/dictionary/auto-add`, `/api/app-profiles`).
//!
//! Self-correction, filler cleanup, structure detection, command mode, code
//! syntax dictation, app tone, and the word-count milestones persisted in
//! `stats.json`.

use std::path::{Path, PathBuf};

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::pytext::{
    ends_with_any, py_round, rstrip_chars, split_ws, strip_chars, upper_first, upper_first_if_lower,
    word_count, write_json_pretty,
};

fn re(p: &str) -> Regex {
    Regex::new(p).expect("valid regex")
}

fn fre(p: &str) -> fancy_regex::Regex {
    fancy_regex::Regex::new(p).expect("valid fancy regex")
}

/// `MILESTONE_TIERS` from the Python module.
pub static MILESTONE_TIERS: Lazy<Vec<Value>> = Lazy::new(|| {
    vec![
        json!({"id": "bronze", "name": "Bronze Wordsmith", "threshold": 1000, "badge": "Bronze",
               "perk": "Accurate phonetic speech recognition & custom dictionary"}),
        json!({"id": "silver", "name": "Silver Flow Master", "threshold": 5000, "badge": "Silver",
               "perk": "Personalized coding macro expansions & tone styling"}),
        json!({"id": "gold", "name": "Gold Flow Legend (10K+)", "threshold": 10000, "badge": "Gold",
               "perk": "UNLOCKED: Adaptive Intent Reasoning & Personal Voice Twin"}),
        json!({"id": "platinum", "name": "Platinum Dictation Deity", "threshold": 25000, "badge": "Platinum",
               "perk": "Zero-latency real-time voice-to-code compiler stream"}),
    ]
});

static SPOKEN_CODE_SYNTAX: Lazy<Vec<(Regex, &'static str)>> = Lazy::new(|| {
    vec![
        (re(r"(?i)\bopen\s+paren(?:thesis)?\b"), "("),
        (re(r"(?i)\bclose\s+paren(?:thesis)?\b"), ")"),
        (re(r"(?i)\bopen\s+brace\b"), "{"),
        (re(r"(?i)\bclose\s+brace\b"), "}"),
        (re(r"(?i)\bopen\s+bracket\b"), "["),
        (re(r"(?i)\bclose\s+bracket\b"), "]"),
        (re(r"(?i)\bfat\s+arrow\b"), "=>"),
        (re(r"(?i)\barrow\b"), "->"),
        (re(r"(?i)\bdouble\s+equals?\b"), "=="),
        (re(r"(?i)\bnot\s+equals?\b"), "!="),
        (re(r"(?i)\bequals?\b"), "="),
        (re(r"(?i)\bcomma\b"), ","),
        (re(r"(?i)\bsemicolon\b"), ";"),
        (re(r"(?i)\bcolon\b"), ":"),
        (re(r"(?i)\bunderscore\b"), "_"),
    ]
});

const CORRECTION_MARKERS: [&str; 8] = [
    r"wait,\s*no\b",
    r"wait\s+no\b",
    r"sorry,\s*I\s+mean\b",
    r"sorry\s+I\s+mean\b",
    r"actually\b",
    r"scratch\s+that\b",
    r"or\s+rather\b",
    r"no\s+wait\b",
];

static CORRECTION_PATTERNS: Lazy<Vec<Regex>> = Lazy::new(|| {
    CORRECTION_MARKERS
        .iter()
        .map(|m| re(&format!(r"(?i)(.*?)(?:[-\x{{2014}},;\s]+)?{m}[,\s]+(.+)$")))
        .collect()
});

static TRAILING_DASH_PUNCT: Lazy<Regex> = Lazy::new(|| re(r"[-\x{2014},;]+$"));
fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// True when position `i` starts a word (`\b` before a word char).
fn word_start(chars: &[char], i: usize) -> bool {
    i == 0 || !is_word(chars[i - 1])
}

/// End of the ASCII-letter run starting at `i`.
fn ascii_run_end(chars: &[char], i: usize) -> usize {
    let mut j = i;
    while j < chars.len() && chars[j].is_ascii_alphabetic() {
        j += 1;
    }
    j
}

/// `chars[at..]` starts with `word`, ASCII case-insensitively.
fn starts_with_ci(chars: &[char], at: usize, word: &[char]) -> bool {
    at + word.len() <= chars.len() && chars[at..at + word.len()].iter().zip(word).all(|(a, b)| a.eq_ignore_ascii_case(b))
}

/// Python `re.sub(r"\b([a-zA-Z]+)(?:\s+\1\b)+", r"\1", text, flags=re.I)`.
/// Hand-written because the backreference must match case-insensitively
/// (`I i` collapses to `I`), which fancy-regex does not do.
fn collapse_word_repeats(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_alphabetic() && word_start(&chars, i) {
            let g_end = ascii_run_end(&chars, i);
            let word = &chars[i..g_end];
            let mut end = g_end;
            loop {
                let mut k = end;
                while k < chars.len() && chars[k].is_whitespace() {
                    k += 1;
                }
                if k == end || !starts_with_ci(&chars, k, word) {
                    break;
                }
                let after = k + word.len();
                if after < chars.len() && is_word(chars[after]) {
                    break;
                }
                end = after;
            }
            if end > g_end {
                out.extend(word.iter());
                i = end;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Python `re.sub(r"\b([a-zA-Z]{1,2})-(?:\1-)*(\1[a-zA-Z]+)\b", r"\2", text, flags=re.I)`.
fn collapse_hyphen_stutters(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_alphabetic() && word_start(&chars, i) {
            let g_end = ascii_run_end(&chars, i);
            let glen = g_end - i;
            if (1..=2).contains(&glen) && g_end < chars.len() && chars[g_end] == '-' {
                let prefix = &chars[i..g_end];
                let mut k = g_end + 1;
                while starts_with_ci(&chars, k, prefix) && chars.get(k + glen) == Some(&'-') {
                    k += glen + 1;
                }
                if starts_with_ci(&chars, k, prefix) {
                    let tail_end = ascii_run_end(&chars, k + glen);
                    let boundary = tail_end == chars.len() || !is_word(chars[tail_end]);
                    if tail_end > k + glen && boundary {
                        out.extend(chars[k..tail_end].iter());
                        i = tail_end;
                        continue;
                    }
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

static MULTI_WS: Lazy<Regex> = Lazy::new(|| re(r"\s+"));

static FILLERS: Lazy<Vec<Regex>> = Lazy::new(|| {
    [
        r"(?i)\b(um+|uh+|er+|ah+)\b[,;]?",
        r"(?i)\byou\s+know\b[,;]?",
        r"(?i)\blike\b[,;]?",
        r"(?i)\bbasically\b[,;]?",
        r"(?i)\bliterally\b[,;]?",
        r"(?i)\bI\s+mean,\s*",
    ]
    .iter()
    .map(|p| re(p))
    .collect()
});
static LEADING_PUNCT: Lazy<Regex> = Lazy::new(|| re(r"^[,\.\s]+"));
static SPACE_BEFORE_PUNCT: Lazy<Regex> = Lazy::new(|| re(r"\s+([,\.\?!;:])"));

static BULLET_SPLIT: Lazy<Regex> = Lazy::new(|| re(r"[.\n;]+|\band\s+also\s+|\bnext\s+"));
static PART_SPLIT: Lazy<Regex> = Lazy::new(|| re(r"[,;.]+|\band\s+"));
static TRIGGER: Lazy<Regex> = Lazy::new(|| {
    re(r"(?i)(?:(?:just\s+)?(?:create\s+a\s+list|make\s+a\s+list|here\s+is\s+a\s+list|the\s+list\s+is|list\s+of|a\s+list\s+of|items\s+are|the\s+items\s+are|here\s+are\s+the\s+steps|here\s+are\s+a\s+few\s+things|make\s+this\s+bullet\s+points|bullet\s+points)[.,:\s]*(?:I\s+mean\s+)?(?:it\s+should\s+have\s+)?)")
});
static ITEM_MARKER: Lazy<Regex> = Lazy::new(|| {
    re(r"(?i)(?:\b(?:one|two|three|four|five|six|seven|eight|nine|ten|first|second|third|fourth|fifth|finally|next|lastly|step\s+\d+|\d+)\b[.:,\s]+)")
});
static CLAUSE_LEAD: Lazy<Regex> = Lazy::new(|| {
    re(r"(?i)^(?:it\s+will\s+be\s+(?:the\s+)?|it\s+should\s+be\s+(?:the\s+)?|is\s+(?:the\s+)?|the\s+)")
});

static COMMAND_LIST_SPLIT: Lazy<Regex> = Lazy::new(|| re(r"[,\.\n]|\band\s+"));
static CONCISE_WORDS: Lazy<Regex> =
    Lazy::new(|| re(r"(?i)\b(very|extremely|basically|really|in order to|just|simply)\b"));

static CODE_FIXES: Lazy<Vec<(Regex, &'static str)>> = Lazy::new(|| {
    vec![
        (re(r"(\w+)\s+\("), "${1}("),
        (re(r"\(\s+"), "("),
        (re(r"\s+\)"), ")"),
        (re(r"\[\s+"), "["),
        (re(r"\s+\]"), "]"),
        (re(r"\s*->\s*"), " -> "),
        (re(r"\s*=>\s*"), " => "),
        (re(r"\s*==\s*"), " == "),
        (re(r"\s*!=\s*"), " != "),
    ]
});
static CODE_ASSIGN: Lazy<fancy_regex::Regex> = Lazy::new(|| fre(r"(?<![!<>=])\s*=\s*(?![=])"));
static CODE_COMMA: Lazy<Regex> = Lazy::new(|| re(r"\s*,\s*"));
static CODE_COLON: Lazy<Regex> = Lazy::new(|| re(r"\s*:\s*"));
static CODE_COLON_END: Lazy<Regex> = Lazy::new(|| re(r"\s*:\s*$"));

fn fancy_replace_all(r: &fancy_regex::Regex, text: &str, rep: &str) -> String {
    r.replace_all(text, rep).into_owned()
}

/// Python `[c.strip()... for c in re.split(pat, text) if c.strip()]` with an
/// extra `rstrip(".,;")`.
fn split_clauses(pat: &Regex, text: &str, rstrip: bool) -> Vec<String> {
    pat.split(text)
        .filter(|c| !c.trim().is_empty())
        .map(|c| {
            let t = c.trim();
            if rstrip {
                rstrip_chars(t, ".,;").to_string()
            } else {
                t.to_string()
            }
        })
        .collect()
}

fn bullets(items: &[String]) -> String {
    items.iter().map(|c| format!("- {}", upper_first(c))).collect::<Vec<_>>().join("\n")
}

/// Numbered items for each marker span (Python Case 2 and Case 3 loops).
fn numbered_items(body: &str, markers: &[regex::Match<'_>]) -> Vec<String> {
    let mut items = Vec::new();
    for (i, m) in markers.iter().enumerate() {
        let start = m.end();
        let end = if i + 1 < markers.len() { markers[i + 1].start() } else { body.len() };
        let clause = strip_chars(body[start..end].trim(), ".,;");
        let clause = CLAUSE_LEAD.replace(clause, "").into_owned();
        if !clause.is_empty() {
            items.push(format!("{}. {}", i + 1, upper_first(&clause)));
        }
    }
    items
}

#[derive(Debug, Clone)]
struct Stats {
    total_words: i64,
    total_sessions: i64,
    total_duration_sec: f64,
    streak_days: i64,
    favorite_intents: Value,
}

impl Default for Stats {
    fn default() -> Self {
        Self {
            total_words: 0,
            total_sessions: 0,
            total_duration_sec: 0.0,
            streak_days: 1,
            favorite_intents: json!({"code": 14, "notes": 8, "email": 5}),
        }
    }
}

fn as_i64(v: Option<&Value>, default: i64) -> i64 {
    match v {
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)).unwrap_or(default),
        Some(Value::Bool(b)) => *b as i64,
        _ => default,
    }
}

fn as_f64(v: Option<&Value>, default: f64) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(default),
        _ => default,
    }
}

/// Body of `POST /api/flow/correct`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FlowCorrectRequest {
    pub text: String,
    #[serde(default)]
    pub context: String,
    #[serde(default = "default_app_id")]
    pub app_id: String,
    #[serde(default = "default_strength")]
    pub correction_strength: String,
    #[serde(default)]
    pub prosody_hints: Option<Value>,
}

fn default_app_id() -> String {
    "default".to_string()
}
fn default_strength() -> String {
    "full".to_string()
}

/// Body of `POST /api/command/apply`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CommandApplyRequest {
    pub selected_text: String,
    pub instruction: String,
    #[serde(default)]
    pub surrounding_context: String,
}

/// Body of `POST /api/dictionary/auto-add`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AutoAddWatcherRequest {
    pub original_inserted: String,
    pub current_field_text: String,
    /// Optional learning scope / provenance (Phase B). Backward compatible:
    /// older callers omit these and get default-scope learning.
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub speaker_id: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
}

/// Result of the post-paste auto-learn watcher
/// (`CorrectionDictionary.detect_post_paste_correction`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostPasteCorrection {
    pub spoken: String,
    pub replacement: String,
    pub added_via: String,
}

/// What the auto-add watcher needs from the dictionary. The dictionary crate
/// implements this; the watcher logic itself lives here.
pub trait AutoAddSink {
    /// `CorrectionDictionary._is_pack_owned(spoken)`; `spoken` is lowercase.
    fn is_pack_owned(&self, spoken: &str) -> bool;
    /// `add_word(spoken, replacement, category="auto-learned", added_via="auto")`.
    fn add_auto_learned(&self, spoken: &str, replacement: &str);
}

/// The diff half of `detect_post_paste_correction`: finds the candidate
/// correction without touching the dictionary.
pub fn detect_post_paste_diff(original_inserted: &str, current_field_text: &str) -> Option<PostPasteCorrection> {
    if original_inserted.is_empty() || current_field_text.is_empty() || original_inserted == current_field_text {
        return None;
    }
    let punct = ".,;:!?";
    let orig_words = split_ws(original_inserted.trim());
    let curr_words = split_ws(current_field_text.trim());
    let found = |spoken: String, replacement: String| PostPasteCorrection {
        spoken,
        replacement,
        added_via: "auto".to_string(),
    };

    if orig_words.len() == curr_words.len() {
        let diffs: Vec<(&str, &str)> = orig_words
            .iter()
            .zip(curr_words.iter())
            .map(|(o, c)| (strip_chars(o, punct), strip_chars(c, punct)))
            .filter(|(o, c)| o != c)
            .collect();
        if diffs.len() == 1 {
            let (o, c) = diffs[0];
            if !o.is_empty() && !c.is_empty() && o != c {
                return Some(found(o.to_lowercase(), c.to_string()));
            }
        }
    }

    if orig_words.len() == curr_words.len() + 1 {
        for i in 0..curr_words.len() {
            if i + 1 < orig_words.len() {
                let pair = format!("{} {}", orig_words[i], orig_words[i + 1]);
                let spoken = strip_chars(&pair, punct).to_lowercase();
                let replacement = strip_chars(curr_words[i], punct).to_string();
                let prefix_match = orig_words[..i] == curr_words[..i];
                let suffix_match = orig_words[i + 2..] == curr_words[i + 1..];
                if prefix_match && suffix_match {
                    return Some(found(spoken, replacement));
                }
            }
        }
    }
    None
}

/// Full `detect_post_paste_correction`: diff, then refuse pack-owned terms,
/// then record the auto-learned word.
pub fn detect_post_paste_correction(
    sink: &dyn AutoAddSink,
    original_inserted: &str,
    current_field_text: &str,
) -> Option<PostPasteCorrection> {
    let cand = detect_post_paste_diff(original_inserted, current_field_text)?;
    if sink.is_pack_owned(&cand.spoken) {
        return None;
    }
    sink.add_auto_learned(&cand.spoken, &cand.replacement);
    Some(cand)
}

/// Response of `POST /api/dictionary/auto-add`.
pub fn auto_add_response(res: Option<&PostPasteCorrection>) -> Value {
    json!({"success": res.is_some(), "detected_correction": res})
}

/// Response of `GET /api/app-profiles` (static in Python).
pub fn app_profiles_response() -> Value {
    json!({
        "profiles": {
            "code": {
                "apps": ["VS Code", "Cursor", "Terminal", "PyCharm", "IntelliJ"],
                "directives": "Code-comment syntax, symbol translation active, variable identifiers preserved",
            },
            "formal": {
                "apps": ["Gmail", "Outlook", "Thunderbird"],
                "directives": "Formal tone, complete sentences, professional punctuation",
            },
            "casual": {
                "apps": ["Slack", "Discord", "Teams", "iMessage"],
                "directives": "Concise, conversational, short sentences",
            },
        }
    })
}

/// Python `FlowIntelligence`. Text passes are associated functions; the
/// milestone stats are behind a mutex and saved to `stats_path`.
pub struct FlowIntelligence {
    stats_path: PathBuf,
    stats: Mutex<Stats>,
}

impl FlowIntelligence {
    /// Loads `stats_path` (normally `config.paths.stats_file`); writes the
    /// Python starter defaults when the file does not exist.
    pub fn new(stats_path: impl AsRef<Path>) -> Self {
        let fi = Self { stats_path: stats_path.as_ref().to_path_buf(), stats: Mutex::new(Stats::default()) };
        fi.load_stats();
        fi
    }

    // ---- 1. self-correction and stutter removal ----

    pub fn handle_self_corrections(text: &str) -> String {
        if text.trim().is_empty() {
            return String::new();
        }
        let mut result = text.trim().to_string();

        for pat in CORRECTION_PATTERNS.iter() {
            let found = pat.captures(&result).map(|c| {
                let g = |i: usize| c.get(i).map(|m| m.as_str()).unwrap_or("").trim().to_string();
                (g(1), g(2))
            });
            if let Some((before, after)) = found {
                let clean_before = TRAILING_DASH_PUNCT.replace(&before, "").trim().to_string();
                let clean_before_words = split_ws(&clean_before);
                let after_words = split_ws(&after);
                result = if after_words.len() <= 2 && clean_before_words.len() > 1 {
                    format!("{} {}", clean_before_words[..clean_before_words.len() - 1].join(" "), after)
                } else {
                    after
                };
                break;
            }
        }

        result = collapse_word_repeats(&result);
        result = collapse_hyphen_stutters(&result);
        let result = MULTI_WS.replace_all(&result, " ").trim().to_string();
        upper_first_if_lower(&result)
    }

    // ---- 2. filler and disfluency cleanup ----

    pub fn clean_disfluencies(text: &str, _context: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        let mut cleaned = text.to_string();
        for f in FILLERS.iter() {
            cleaned = f.replace_all(&cleaned, " ").into_owned();
        }
        let cleaned = MULTI_WS.replace_all(&cleaned, " ").trim().to_string();
        let cleaned = LEADING_PUNCT.replace(&cleaned, "").into_owned();
        let cleaned = SPACE_BEFORE_PUNCT.replace_all(&cleaned, "${1}").into_owned();
        upper_first_if_lower(&cleaned)
    }

    // ---- 3. full correction pipeline ----

    /// `strength` is `"off"`, `"light"` or anything else (treated as full).
    pub fn correct_transcript(text: &str, context: &str, prosody_hints: Option<&Value>, strength: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        if strength == "off" {
            return text.to_string();
        }
        let cleaned = Self::handle_self_corrections(text);
        let mut cleaned = Self::clean_disfluencies(&cleaned, context);
        if strength == "light" {
            return cleaned;
        }
        let pause = prosody_hints
            .and_then(|h| h.get("trailing_pause_ms"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        if pause > 800.0 && !cleaned.is_empty() && !ends_with_any(&cleaned, &[".", "?", "!"]) {
            cleaned.push('.');
        }
        if word_count(&cleaned) >= 4 && !ends_with_any(&cleaned, &[".", "?", "!", ":"]) {
            cleaned.push('.');
        }
        cleaned
    }

    // ---- 4. list and structure detection ----

    /// `tone` defaults to `"clean"` in Python.
    pub fn detect_structure(text: &str, tone: &str) -> String {
        if text.is_empty() || word_count(text) < 2 {
            return text.to_string();
        }

        if tone == "bullets" {
            let clauses = split_clauses(&BULLET_SPLIT, text, true);
            if clauses.len() > 1 {
                return bullets(&clauses);
            }
            return format!("- {text}");
        }

        // Case 1: short one-at-a-time items.
        let parts = split_clauses(&PART_SPLIT, text, true);
        if parts.len() >= 3 && parts.iter().all(|p| (1..=4).contains(&word_count(p))) {
            return bullets(&parts);
        }

        // Case 2: explicit list trigger.
        if let Some(tm) = TRIGGER.find(text) {
            let raw_intro = text[..tm.start()].trim();
            let intro = if raw_intro.is_empty() {
                String::new()
            } else {
                format!("{}:", rstrip_chars(raw_intro, ".,;"))
            };
            let list_body = text[tm.end()..].trim();
            let markers: Vec<_> = ITEM_MARKER.find_iter(list_body).collect();
            let join = |formatted: String| {
                if intro.is_empty() {
                    formatted
                } else {
                    format!("{intro}\n\n{formatted}")
                }
            };
            if markers.len() >= 2 {
                let items = numbered_items(list_body, &markers);
                if items.len() >= 2 {
                    return join(items.join("\n"));
                }
            } else {
                let clauses = split_clauses(&PART_SPLIT, list_body, true);
                if clauses.len() >= 2 && clauses.iter().all(|c| (1..=8).contains(&word_count(c))) {
                    return join(bullets(&clauses));
                }
            }
        }

        // Case 3: ordinals or cardinals without a trigger.
        let markers: Vec<_> = ITEM_MARKER.find_iter(text).collect();
        if markers.len() >= 2 {
            let intro = text[..markers[0].start()].trim();
            let items = numbered_items(text, &markers);
            if items.len() >= 2 && items.iter().all(|it| word_count(it) <= 18) {
                let formatted = items.join("\n");
                return if intro.is_empty() { formatted } else { format!("{intro}\n\n{formatted}") };
            }
        }
        text.to_string()
    }

    // ---- 5. command mode ----

    pub fn apply_command(selected_text: &str, instruction: &str, _surrounding_context: &str) -> Value {
        if selected_text.is_empty() {
            return json!({
                "success": false,
                "error": "No text selected to edit.",
                "original": "",
                "replacement": "",
                "diff_html": "",
            });
        }
        let il = instruction.to_lowercase();
        let il = il.trim();
        let has = |keys: &[&str]| keys.iter().any(|k| il.contains(k));

        let replacement = if has(&["bullet", "list", "numbered"]) {
            let clauses = split_clauses(&COMMAND_LIST_SPLIT, selected_text, false);
            if clauses.len() > 1 {
                bullets(&clauses)
            } else {
                format!("- {selected_text}")
            }
        } else if has(&["concise", "shorten", "brief", "summarize"]) {
            let clean = CONCISE_WORDS.replace_all(selected_text, "");
            MULTI_WS.replace_all(&clean, " ").trim().to_string()
        } else if has(&["grammar", "polish", "fix", "clean up"]) {
            Self::correct_transcript(selected_text, "", None, "full")
        } else if il.contains("formal") {
            Self::app_tone_adaptation(selected_text, "mail.google.com")
        } else if il.contains("casual") {
            Self::app_tone_adaptation(selected_text, "slack")
        } else if il.contains("spanish") {
            format!("[ES] {selected_text}")
        } else if il.contains("french") {
            format!("[FR] {selected_text}")
        } else if il.contains("german") {
            format!("[DE] {selected_text}")
        } else {
            format!("{selected_text} ({instruction})")
        };

        let diff_html = format!(
            "<del class=\"diff-del-inline\">{selected_text}</del> <ins class=\"diff-add-inline\">{replacement}</ins>"
        );
        json!({
            "success": true,
            "original": selected_text,
            "instruction": instruction,
            "replacement": replacement,
            "diff_html": diff_html,
        })
    }

    // ---- 6. code syntax and app tone ----

    pub fn apply_code_syntax(text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        let mut res = text.to_string();
        for (pat, sym) in SPOKEN_CODE_SYNTAX.iter() {
            res = pat.replace_all(&res, regex::NoExpand(*sym)).into_owned();
        }
        for (pat, rep) in CODE_FIXES.iter() {
            res = pat.replace_all(&res, *rep).into_owned();
        }
        res = fancy_replace_all(&CODE_ASSIGN, &res, " = ");
        res = CODE_COMMA.replace_all(&res, ", ").into_owned();
        res = CODE_COLON.replace_all(&res, ": ").into_owned();
        res = CODE_COLON_END.replace_all(&res, ":").into_owned();
        res.trim().to_string()
    }

    pub fn app_tone_adaptation(text: &str, app_id: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        let a = app_id.to_lowercase();
        let has = |keys: &[&str]| keys.iter().any(|k| a.contains(k));
        if has(&["code", "terminal", "cursor", "sublime", "pycharm", "intellij", "git"]) {
            return Self::apply_code_syntax(text);
        }
        if has(&["mail", "outlook", "gmail", "thunderbird"]) {
            let mut t = Self::correct_transcript(text, "", None, "full");
            if !ends_with_any(&t, &[".", "?", "!"]) {
                t.push('.');
            }
            return t;
        }
        if has(&["slack", "discord", "teams", "telegram", "imessage", "whatsapp"]) {
            return Self::clean_disfluencies(text, "");
        }
        text.to_string()
    }

    /// `POST /api/flow/correct`.
    pub fn flow_correct(req: &FlowCorrectRequest) -> Value {
        let cleaned = Self::correct_transcript(
            &req.text,
            &req.context,
            req.prosody_hints.as_ref(),
            &req.correction_strength,
        );
        let structured = Self::detect_structure(&cleaned, "clean");
        let adapted = Self::app_tone_adaptation(&structured, &req.app_id);
        json!({
            "success": true,
            "original": req.text,
            "corrected": adapted,
            "strength": req.correction_strength,
            "app_id": req.app_id,
        })
    }

    /// `POST /api/command/apply`.
    pub fn command_apply(req: &CommandApplyRequest) -> Value {
        Self::apply_command(&req.selected_text, &req.instruction, &req.surrounding_context)
    }

    // ---- stats and milestones ----

    pub fn load_stats(&self) {
        if !self.stats_path.exists() {
            self.save_defaults();
            return;
        }
        let parsed = std::fs::read_to_string(&self.stats_path)
            .map_err(|e| e.to_string())
            .and_then(|t| serde_json::from_str::<Value>(&t).map_err(|e| e.to_string()));
        match parsed {
            Ok(data) => {
                let mut s = self.stats.lock();
                s.total_words = as_i64(data.get("total_words"), 0);
                s.total_sessions = as_i64(data.get("total_sessions"), 0);
                s.total_duration_sec = as_f64(data.get("total_duration_sec"), 0.0);
                s.streak_days = as_i64(data.get("streak_days"), 1);
                if let Some(fav) = data.get("favorite_intents") {
                    s.favorite_intents = fav.clone();
                }
            }
            Err(e) => tracing::warn!("Could not load stats from {}: {e}", self.stats_path.display()),
        }
    }

    fn save_defaults(&self) {
        {
            let mut s = self.stats.lock();
            s.total_words = 1250;
            s.total_sessions = 12;
            s.total_duration_sec = 600.0;
            s.streak_days = 3;
        }
        self.save_stats();
    }

    pub fn save_stats(&self) -> bool {
        let s = self.stats.lock().clone();
        let v = json!({
            "total_words": s.total_words,
            "total_sessions": s.total_sessions,
            "total_duration_sec": s.total_duration_sec,
            "streak_days": s.streak_days,
            "favorite_intents": s.favorite_intents,
        });
        match write_json_pretty(&self.stats_path, &v) {
            Ok(()) => true,
            Err(e) => {
                tracing::error!("Error saving stats: {e}");
                false
            }
        }
    }

    pub fn total_words(&self) -> i64 {
        self.stats.lock().total_words
    }

    /// `POST /api/stats/set-words` style update; returns `get_summary()`.
    pub fn set_words(&self, count: i64) -> Value {
        self.stats.lock().total_words = count;
        self.save_stats();
        self.get_summary()
    }

    pub fn add_transcription(&self, text: &str, _latency_ms: f64) {
        let words = word_count(text) as i64;
        {
            let mut s = self.stats.lock();
            s.total_words += words;
            s.total_sessions += 1;
            s.total_duration_sec += (words as f64 / 2.5).max(1.0);
        }
        self.save_stats();
    }

    pub fn get_summary(&self) -> Value {
        let s = self.stats.lock().clone();
        let words = s.total_words as f64;
        let typing_time_min = words / 40.0;
        let speaking_time_min = words / 150.0;
        let time_saved_min = (typing_time_min - speaking_time_min).max(0.0);
        let time_saved_hours = py_round(time_saved_min / 60.0, 1);
        let time_saved_minutes = time_saved_min.rem_euclid(60.0) as i64;
        let wpm = if s.total_sessions > 0 { 148 } else { 0 };
        let is_10k_unlocked = s.total_words >= 10000;

        let tiers = &*MILESTONE_TIERS;
        let threshold = |t: &Value| t["threshold"].as_i64().unwrap_or(0);
        let mut current_tier = "starter".to_string();
        let mut next_tier: Option<&Value> = Some(&tiers[0]);
        for (idx, tier) in tiers.iter().enumerate() {
            if s.total_words >= threshold(tier) {
                current_tier = tier["id"].as_str().unwrap_or("").to_string();
                next_tier = tiers.get(idx + 1);
            } else {
                next_tier = Some(tier);
                break;
            }
        }
        let progress_pct = match next_tier {
            Some(nt) => {
                let prev = if current_tier == "starter" {
                    0
                } else {
                    tiers.iter().find(|t| t["id"] == current_tier.as_str()).map(threshold).unwrap_or(0)
                };
                let span = (threshold(nt) - prev) as f64;
                let done = (s.total_words - prev) as f64;
                py_round((done / span) * 100.0, 1).clamp(0.0, 100.0)
            }
            None => 100.0,
        };

        json!({
            "total_words": s.total_words,
            "total_sessions": s.total_sessions,
            "time_saved_hours": time_saved_hours,
            "time_saved_minutes": time_saved_minutes,
            "wpm": wpm,
            "streak_days": s.streak_days,
            "current_tier": current_tier,
            "next_tier": next_tier,
            "progress_pct": progress_pct,
            "is_10k_unlocked": is_10k_unlocked,
            "milestones": tiers,
            "favorite_intents": s.favorite_intents,
        })
    }

    pub fn predict_and_adapt_intent(&self, text: &str) -> Value {
        if self.total_words() < 10000 {
            return json!({
                "intent_feature_active": false,
                "reason": "Locked. Dictate 10,000 words to activate.",
                "inferred_intent": "standard_transcription",
                "adapted_text": text,
                "confidence": 0.0,
            });
        }
        let tl = text.to_lowercase();
        let has = |keys: &[&str]| keys.iter().any(|k| tl.contains(k));
        let mut inferred = "general_note";
        let mut confidence = 0.88;
        let mut adapted = text.to_string();
        let mut auto_actions: Vec<&str> = Vec::new();

        if has(&["function", "def ", "class ", "router", "endpoint", "api", "import ", "const "]) {
            inferred = "code_definition";
            confidence = 0.96;
            auto_actions.push("Formatted identifier syntax & enclosed keywords");
            adapted = Self::apply_code_syntax(text);
        } else if has(&["commit", "fix", "refactor", "pull request", "merge", "branch", "pr "]) {
            inferred = "git_workflow";
            confidence = 0.94;
            auto_actions.push("Structured into conventional commit style");
            if !["feat:", "fix:", "docs:", "refactor:", "chore:"].iter().any(|p| text.starts_with(p)) {
                adapted = format!("feat: {text}");
            }
        } else if has(&["todo", "remember to", "need to", "action item", "follow up"]) {
            inferred = "task_action_item";
            confidence = 0.92;
            auto_actions.push("Converted to actionable checklist checkbox");
            adapted = format!("[ ] {text}");
        }

        json!({
            "intent_feature_active": true,
            "inferred_intent": inferred,
            "confidence": confidence,
            "adapted_text": adapted,
            "auto_actions": auto_actions,
            "voice_twin_adaptation": "Profile synced with user developer patterns.",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    type F = FlowIntelligence;

    // ---- tests/test_flow_intelligence.py ----

    #[test]
    fn test_self_correction_resolution() {
        let c1 = F::handle_self_corrections("let's meet Tuesday \u{2014} wait, no, Friday");
        assert!(c1.contains("Friday"));
        assert!(!c1.contains("Tuesday"));
        assert_eq!(c1, "Let's meet Friday");

        let c2 = F::handle_self_corrections("send the email to Bob, sorry, I mean Alice");
        assert!(c2.contains("Alice"));
        assert!(!c2.contains("Bob"));
        assert_eq!(c2, "Send the email to Alice");

        let c3 = F::handle_self_corrections("deploy to staging \u{2014} scratch that, deploy directly to production");
        assert!(c3.contains("production"));
        assert!(!c3.contains("staging"));
        assert_eq!(c3, "Deploy directly to production");
    }

    #[test]
    fn test_stutter_and_word_repetition_collapse() {
        assert_eq!(F::handle_self_corrections("I I I want to to check the the server"), "I want to check the server");
        assert_eq!(F::handle_self_corrections("th-th-this is clean"), "This is clean");
        // Python oracle outputs for edge cases.
        assert_eq!(F::handle_self_corrections("I i want The the thing"), "I want The thing");
        assert_eq!(F::handle_self_corrections("the theory is is true"), "The theory is true");
        assert_eq!(F::handle_self_corrections("actually yes"), "Yes");
        assert_eq!(F::handle_self_corrections("Text-to-Speech w-wait"), "Text-to-Speech wait");
        assert_eq!(F::handle_self_corrections("   "), "");
        let oracle = [
            ("w-W-Wait here", "Wait here"),
            ("a-a-a apple", "A-a-a apple"),
            ("the the, the", "The, the"),
            ("go go2 go", "Go go2 go"),
            ("b-b-b- bob", "B-b-b- bob"),
            ("I-I-I think", "I-I-I think"),
            ("x_y y y", "X_y y"),
            ("yes YES yes no", "Yes no"),
            ("th-th-th-this", "This"),
        ];
        for (raw, want) in oracle {
            assert_eq!(F::handle_self_corrections(raw), want, "input {raw:?}");
        }
    }

    #[test]
    fn test_disfluency_and_filler_cleanup() {
        assert_eq!(F::clean_disfluencies("um, like, we should basically test the database", ""), "We should test the database");
        assert_eq!(F::clean_disfluencies("uhh I mean, you know, the API , is fine .", ""), "The API, is fine.");
    }

    #[test]
    fn test_correction_strength_levels() {
        let raw = "um, I I want to to deploy";
        assert_eq!(F::correct_transcript(raw, "", None, "off"), raw);
        assert_eq!(F::correct_transcript(raw, "", None, "light"), "I want to deploy");
        assert_eq!(F::correct_transcript(raw, "", None, "full"), "I want to deploy.");
        let hints = json!({"trailing_pause_ms": 900});
        assert_eq!(F::correct_transcript("hi there", "", Some(&hints), "full"), "Hi there.");
    }

    /// The Python test asserts "- First:" and "- User auth", but the Python
    /// implementation returns the values below (checked by running it), so the
    /// Python test fails against its own code. This port follows the code.
    #[test]
    fn test_automatic_list_detection_matches_python_code() {
        let s = F::detect_structure("First verify authentication, second run assertions, finally deploy containers", "clean");
        assert_eq!(s, "- First verify authentication\n- Second run assertions\n- Finally deploy containers");
        let raw = "make this a list: user auth, database migration, api router";
        assert_eq!(F::detect_structure(raw, "clean"), raw);

        assert_eq!(
            F::detect_structure("Okay so here are the steps: first install deps, second run the build, third deploy it", "clean"),
            "Okay so:\n\n1. Install deps\n2. Run the build\n3. Deploy it"
        );
        assert_eq!(
            F::detect_structure("we need to make a list of milk, eggs and bread", "clean"),
            "we need to:\n\n- Of milk\n- Eggs\n- Bread"
        );
        assert_eq!(F::detect_structure("one is apples two is pears", "clean"), "1. Apples\n2. Pears");
        assert_eq!(F::detect_structure("step 1 open the door step 2 walk in", "clean"), "1. Open the door\n2. Walk in");
        assert_eq!(F::detect_structure("Hello there friend", "clean"), "Hello there friend");
        assert_eq!(F::detect_structure("do this. next do that; and also ship", "bullets"), "- Do this\n- Do that\n- Ship");
    }

    #[test]
    fn test_command_mode_editing() {
        let res = F::apply_command("apples, bananas, oranges", "format as a bulleted list", "");
        assert_eq!(res["success"], true);
        let rep = res["replacement"].as_str().unwrap();
        assert!(rep.contains("- Apples"));
        assert_eq!(rep, "- Apples\n- Bananas\n- Oranges");
        let diff = res["diff_html"].as_str().unwrap();
        assert!(diff.contains("<del"));
        assert!(diff.contains("<ins"));

        let res2 = F::apply_command("we really simply basically just want to deploy", "make this concise", "");
        let rep2 = res2["replacement"].as_str().unwrap();
        assert!(!rep2.contains("basically"));
        assert!(rep2.contains("deploy"));
        assert_eq!(rep2, "we want to deploy");

        assert_eq!(F::apply_command("um i i want it", "fix grammar", "")["replacement"], "I want it");
        assert_eq!(F::apply_command("hello", "make it formal", "")["replacement"], "Hello.");
        assert_eq!(F::apply_command("hello", "casual", "")["replacement"], "Hello");
        assert_eq!(F::apply_command("hi", "spanish", "")["replacement"], "[ES] hi");
        assert_eq!(F::apply_command("hi", "do magic", "")["replacement"], "hi (do magic)");
        let empty = F::apply_command("", "anything", "");
        assert_eq!(empty["success"], false);
        assert_eq!(empty["error"], "No text selected to edit.");
    }

    #[test]
    fn test_code_syntax_dictation() {
        assert_eq!(
            F::apply_code_syntax("def process open paren x comma y close paren arrow bool colon"),
            "def process(x, y) -> bool:"
        );
        assert_eq!(F::apply_code_syntax("if a double equals b and c not equals d"), "if a == b and c != d");
        assert_eq!(F::apply_code_syntax("x equals y fat arrow z"), "x = y = > z");
        assert_eq!(F::apply_code_syntax("a open bracket 0 close bracket underscore b semicolon"), "a [0] _ b ;");
    }

    #[test]
    fn test_app_tone_adaptation() {
        assert_eq!(F::app_tone_adaptation("um so we will deploy now", "mail.google.com"), "So we will deploy now.");
        assert_eq!(F::app_tone_adaptation("um so like deploy", "slack"), "So deploy");
        assert_eq!(F::app_tone_adaptation("foo open paren close paren", "vscode"), "foo()");
        assert_eq!(F::app_tone_adaptation("plain", "notepad"), "plain");
    }

    struct Sink {
        pack: Vec<String>,
        added: Mutex<Vec<(String, String)>>,
    }
    impl AutoAddSink for Sink {
        fn is_pack_owned(&self, spoken: &str) -> bool {
            self.pack.iter().any(|p| p == spoken)
        }
        fn add_auto_learned(&self, spoken: &str, replacement: &str) {
            self.added.lock().push((spoken.to_string(), replacement.to_string()));
        }
    }

    #[test]
    fn test_post_paste_auto_add_watcher() {
        let sink = Sink { pack: vec![], added: Mutex::new(vec![]) };
        let res = detect_post_paste_correction(&sink, "we configured fast api", "we configured FastAPI").unwrap();
        assert_eq!(res.spoken, "fast api");
        assert_eq!(res.replacement, "FastAPI");
        assert_eq!(res.added_via, "auto");
        assert_eq!(sink.added.lock().len(), 1);

        assert!(detect_post_paste_diff("a b c", "x y c").is_none());
        assert!(detect_post_paste_diff("same", "same").is_none());
        let swap = detect_post_paste_diff("ship the colonel today.", "ship the kernel today.").unwrap();
        assert_eq!(swap.spoken, "colonel");
        assert_eq!(swap.replacement, "kernel");

        let packed = Sink { pack: vec!["fast api".into()], added: Mutex::new(vec![]) };
        assert!(detect_post_paste_correction(&packed, "we configured fast api", "we configured FastAPI").is_none());
        assert!(packed.added.lock().is_empty());

        let v = auto_add_response(Some(&res));
        assert_eq!(v["success"], true);
        assert_eq!(v["detected_correction"]["spoken"], "fast api");
        assert_eq!(auto_add_response(None), json!({"success": false, "detected_correction": null}));
    }

    #[test]
    fn flow_correct_route_shape() {
        let req: FlowCorrectRequest = serde_json::from_value(json!({"text": "um, I I want to to deploy"})).unwrap();
        let v = F::flow_correct(&req);
        assert_eq!(v["success"], true);
        assert_eq!(v["original"], "um, I I want to to deploy");
        assert_eq!(v["corrected"], "I want to deploy.");
        assert_eq!(v["strength"], "full");
        assert_eq!(v["app_id"], "default");
        assert!(app_profiles_response()["profiles"]["code"]["apps"].is_array());
    }

    #[test]
    fn stats_and_milestones_match_python() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stats.json");
        let f = F::new(&path);
        assert!(path.exists());
        assert_eq!(f.total_words(), 1250);

        let cases: [(i64, f64, i64, &str, Option<&str>, f64, bool); 6] = [
            (0, 0.0, 0, "starter", Some("bronze"), 0.0, false),
            (1250, 0.4, 22, "bronze", Some("silver"), 6.2, false),
            (5000, 1.5, 31, "silver", Some("gold"), 0.0, false),
            (9999, 3.1, 3, "silver", Some("gold"), 100.0, false),
            (10000, 3.1, 3, "gold", Some("platinum"), 0.0, true),
            (30000, 9.2, 10, "platinum", None, 100.0, true),
        ];
        for (w, hours, mins, tier, next, pct, unlocked) in cases {
            let s = f.set_words(w);
            assert_eq!(s["time_saved_hours"].as_f64().unwrap(), hours, "words {w}");
            assert_eq!(s["time_saved_minutes"], mins, "words {w}");
            assert_eq!(s["current_tier"], tier);
            assert_eq!(s["next_tier"]["id"].as_str(), next);
            assert_eq!(s["progress_pct"].as_f64().unwrap(), pct, "words {w}");
            assert_eq!(s["is_10k_unlocked"], unlocked);
            assert_eq!(s["wpm"], 148);
        }

        // Reload from disk keeps the last value.
        let f2 = F::new(&path);
        assert_eq!(f2.total_words(), 30000);
        f2.add_transcription("one two three", 0.0);
        assert_eq!(f2.total_words(), 30003);
    }

    #[test]
    fn intent_prediction_matches_python() {
        let dir = tempfile::tempdir().unwrap();
        let f = F::new(dir.path().join("stats.json"));
        f.set_words(5);
        let locked = f.predict_and_adapt_intent("x");
        assert_eq!(locked["intent_feature_active"], false);
        assert_eq!(locked["inferred_intent"], "standard_transcription");

        f.set_words(30000);
        let v = f.predict_and_adapt_intent("create a function endpoint");
        assert_eq!(v["inferred_intent"], "code_definition");
        assert_eq!(v["confidence"], 0.96);
        assert_eq!(v["adapted_text"], "create a function endpoint");
        let g = f.predict_and_adapt_intent("merge the branch");
        assert_eq!(g["adapted_text"], "feat: merge the branch");
        let t = f.predict_and_adapt_intent("remember to call mom");
        assert_eq!(t["adapted_text"], "[ ] remember to call mom");
        let n = f.predict_and_adapt_intent("hello world");
        assert_eq!(n["inferred_intent"], "general_note");
        assert_eq!(n["auto_actions"], json!([]));
    }
}
