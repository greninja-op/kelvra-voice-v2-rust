//! Phase B: correction classification and evidence-gated learning.
//!
//! Hermetic — in-memory SQLite plus temp JSON files. `KELVRA_LEARN_MIN_OBSERVATIONS`
//! is left unset so the default (2) applies.

use std::path::PathBuf;
use std::sync::Arc;

use serde_json::Value;
use voice_store::{classify, CorrectionDictionary, CorrectionKind, DictationPackManager, EchoScribeDb};

fn shipped_packs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("packs")
}

struct Ctx {
    cd: CorrectionDictionary,
    _dir: tempfile::TempDir,
    tmp: PathBuf,
}

fn setup() -> Ctx {
    let dir = tempfile::tempdir().unwrap();
    let tmp = dir.path().to_path_buf();
    let db = Arc::new(EchoScribeDb::open(tmp.join("learn.db")).unwrap());
    let mut cd = CorrectionDictionary::new(db, tmp.join("dictionary.json"), tmp.join("snippets.json"), tmp.join("suggestions.json"));
    cd.clear_words();
    Ctx { cd, _dir: dir, tmp }
}

const MIN: i64 = 2;

// ---------------------------------------------------------------- classification

#[test]
fn classify_covers_every_kind() {
    assert_eq!(classify("api", "API"), CorrectionKind::Case);
    assert_eq!(classify("hello world", "hello, world"), CorrectionKind::Formatting);
    assert_eq!(classify("superbase", "Supabase"), CorrectionKind::Substitution);
    assert_eq!(classify("fast api", "FastAPI"), CorrectionKind::Merge);
    assert_eq!(classify("the quick brown fox", "a totally different thing"), CorrectionKind::Rewrite);
    // Unrelated single-word swap is a rewrite, never vocabulary.
    assert_eq!(classify("cat", "helicopter"), CorrectionKind::Rewrite);
}

// ---------------------------------------------------------------- evidence gating

#[test]
fn one_observation_stays_pending() {
    let mut ctx = setup();
    let r = ctx.cd.observe_correction("superbase", "Supabase", "paste", "we use superbase daily", None, None, None, MIN);
    assert_eq!(r["status"], "observed");
    assert_eq!(r["observations"], 1);
    assert!(!ctx.cd.words.contains_key("superbase"), "must not promote on first sight");
}

#[test]
fn two_distinct_contexts_promote() {
    let mut ctx = setup();
    ctx.cd.observe_correction("superbase", "Supabase", "paste", "context one about superbase", None, None, None, MIN);
    let r = ctx.cd.observe_correction("superbase", "Supabase", "paste", "a different context entirely", None, None, None, MIN);
    assert_eq!(r["status"], "promoted", "{r}");
    assert_eq!(r["observations"], 2);
    assert!(ctx.cd.words.contains_key("superbase"));
    assert_eq!(ctx.cd.words.get("superbase").unwrap().added_via, "learned");
}

#[test]
fn same_context_twice_does_not_promote() {
    let mut ctx = setup();
    let ctx_text = "exact same surrounding sentence";
    ctx.cd.observe_correction("superbase", "Supabase", "paste", ctx_text, None, None, None, MIN);
    let r = ctx.cd.observe_correction("superbase", "Supabase", "paste", ctx_text, None, None, None, MIN);
    assert_eq!(r["status"], "observed", "same context is not independent evidence: {r}");
    assert_eq!(r["observations"], 1);
    assert!(!ctx.cd.words.contains_key("superbase"));
}

#[test]
fn conflict_blocks_promotion() {
    let mut ctx = setup();
    ctx.cd.observe_correction("fastaapi", "FastAPI", "paste", "ctx a", None, None, None, MIN);
    // Same wrong, different right in another context: conflict.
    let r = ctx.cd.observe_correction("fastaapi", "FastAPIv2", "paste", "ctx b", None, None, None, MIN);
    assert_eq!(r["status"], "conflict", "{r}");
    assert!(!ctx.cd.words.contains_key("fastaapi"));
}

#[test]
fn rewrites_and_formatting_never_learn() {
    let mut ctx = setup();
    let rw = ctx.cd.observe_correction("the quick brown fox", "an unrelated phrase here", "paste", "ctx", None, None, None, MIN);
    assert_eq!(rw["status"], "ignored_rewrite");
    let fmt = ctx.cd.observe_correction("hello world", "hello, world", "paste", "ctx", None, None, None, MIN);
    assert_eq!(fmt["status"], "ignored_formatting");
    let case = ctx.cd.observe_correction("api", "API", "paste", "ctx", None, None, None, MIN);
    assert_eq!(case["status"], "ignored_formatting");
}

// ---------------------------------------------------------------- suppression

#[test]
fn removal_suppresses_relearning() {
    let mut ctx = setup();
    ctx.cd.observe_correction("superbase", "Supabase", "paste", "ctx one", None, None, None, MIN);
    ctx.cd.observe_correction("superbase", "Supabase", "paste", "ctx two", None, None, None, MIN);
    assert!(ctx.cd.words.contains_key("superbase"));

    let removed = ctx.cd.remove_learned_rule("superbase", None, None);
    assert_eq!(removed.as_deref(), Some("Supabase"));
    assert!(!ctx.cd.words.contains_key("superbase"));

    // Feeding the same correction again must not re-learn (suppressed 30 days).
    let a = ctx.cd.observe_correction("superbase", "Supabase", "paste", "ctx three", None, None, None, MIN);
    let b = ctx.cd.observe_correction("superbase", "Supabase", "paste", "ctx four", None, None, None, MIN);
    assert_eq!(a["suppressed"], Value::Bool(true));
    assert_eq!(b["suppressed"], Value::Bool(true));
    assert!(!ctx.cd.words.contains_key("superbase"), "suppressed pair must not promote");
}

// ---------------------------------------------------------------- pack protection

#[test]
fn pack_owned_terms_are_never_overridden() {
    let mut ctx = setup();
    let mgr = DictationPackManager::new(shipped_packs_dir(), ctx.tmp.join("packs_state.json"));
    mgr.install_pack(&mut ctx.cd, "code", false).unwrap();
    // `git lab` -> GitLab is a pack-owned merge; a user correction must not
    // learn over it (even twice).
    let r = ctx.cd.observe_correction("git lab", "Gitlab", "paste", "ctx a", None, None, None, MIN);
    assert_eq!(r["status"], "conflict");
    assert_eq!(r["pack_owned"], Value::Bool(true));
    let r2 = ctx.cd.observe_correction("git lab", "Gitlab", "paste", "ctx b", None, None, None, MIN);
    assert_eq!(r2["pack_owned"], Value::Bool(true));
    assert_eq!(ctx.cd.words.get("git lab").unwrap().added_via, "pack:code");
}

// ---------------------------------------------------------------- review surface

#[test]
fn candidates_and_rules_review() {
    let mut ctx = setup();
    ctx.cd.observe_correction("superbase", "Supabase", "paste", "ctx one", None, None, None, MIN);
    let cands = ctx.cd.learning_candidates();
    assert_eq!(cands.len(), 1);
    assert_eq!(cands[0]["wrong"], "superbase");
    assert_eq!(cands[0]["observations"], 1);

    assert!(ctx.cd.accept_candidate("superbase", None).is_some());
    assert!(ctx.cd.words.contains_key("superbase"));
    let rules = ctx.cd.learned_rules();
    assert!(rules.iter().any(|r| r["wrong"] == "superbase" && r["added_via"] == "learned"));
}

#[test]
fn reset_clears_learned_only() {
    let mut ctx = setup();
    ctx.cd.add_word("manualterm", "ManualTerm", "tech", "manual", "default", "");
    ctx.cd.observe_correction("superbase", "Supabase", "paste", "a", None, None, None, MIN);
    ctx.cd.observe_correction("superbase", "Supabase", "paste", "b", None, None, None, MIN);
    assert!(ctx.cd.words.contains_key("superbase"));
    let res = ctx.cd.reset_learning();
    assert!(res["removed_rules"].as_i64().unwrap() >= 1);
    assert!(!ctx.cd.words.contains_key("superbase"));
    assert!(ctx.cd.words.contains_key("manualterm"), "manual entries survive reset");
}
