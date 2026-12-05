//! Port of `tests/test_dictionary.py` — dictionary engine, tones, snippets.
//!
//! The 10K-milestone case (`test_10k_milestone_auto_intent`) exercises
//! `FlowIntelligence`, which lives in the `voice-text` crate, not here; it is
//! not ported into voice-store (see the task report).

use std::sync::Arc;

use voice_store::{CorrectionDictionary, EchoScribeDb};

fn make_cd() -> (CorrectionDictionary, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let db = Arc::new(EchoScribeDb::open_in_memory().unwrap());
    let cd = CorrectionDictionary::new(
        db,
        dir.path().join("test_dictionary.json"),
        dir.path().join("test_snippets.json"),
        dir.path().join("test_suggestions.json"),
    );
    (cd, dir)
}

#[test]
fn default_dictionary_loaded() {
    let (cd, _dir) = make_cd();
    assert!(!cd.words.is_empty());
    assert!(cd.words.contains_key("fast api"));
}

#[test]
fn dictionary_word_replacement() {
    let (mut cd, _dir) = make_cd();
    let raw = "I am creating a fast api endpoint with git hub actions and open ai models";
    let res = cd.apply(raw, "clean", true, None, None);
    assert_eq!(
        res["corrected"].as_str().unwrap(),
        "I am creating a FastAPI endpoint with GitHub actions and OpenAI models."
    );
    assert!(res["replacements"].as_array().unwrap().len() >= 3);
}

#[test]
fn casing_macros() {
    let (mut cd, _dir) = make_cd();
    let r1 = cd.apply("define a function called camel case user profile status", "clean", true, None, None);
    assert!(r1["corrected"].as_str().unwrap().contains("userProfileStatus"));

    let r2 = cd.apply("query database using snake case get all active records", "clean", true, None, None);
    assert!(r2["corrected"].as_str().unwrap().contains("get_all_active_records"));

    let r3 = cd.apply("deploy to kebab case internal auth service", "clean", true, None, None);
    assert!(r3["corrected"].as_str().unwrap().contains("internal-auth-service"));
}

#[test]
fn snippets_expansion() {
    let (mut cd, _dir) = make_cd();
    cd.add_snippet("!sign", "Best regards, Athul");
    let res = cd.apply("Please review the PR. !sign", "clean", true, None, None);
    assert!(res["corrected"].as_str().unwrap().contains("Best regards, Athul"));
}

#[test]
fn wispr_flow_tones() {
    let (mut cd, _dir) = make_cd();
    let clean = cd.apply("um, basically, we need to, like, deploy the fast api router", "clean", true, None, None);
    assert!(!clean["corrected"].as_str().unwrap().contains("basically"));
    assert!(clean["corrected"].as_str().unwrap().contains("FastAPI"));

    let prof = cd.apply("hey we gotta push the docker compose build", "professional", true, None, None);
    assert!(prof["corrected"].as_str().unwrap().contains("Greetings"));
    assert!(prof["corrected"].as_str().unwrap().contains("need to"));

    let bullets = cd.apply("first item. second item. third item", "bullets", true, None, None);
    assert!(bullets["corrected"].as_str().unwrap().starts_with("- "));
}

#[test]
fn auto_learning_suggestions() {
    let (mut cd, _dir) = make_cd();
    let new_disc = cd.detect_potential_learnings("We are connecting to supabase and redis database clusters");
    assert!(!new_disc.is_empty());

    let suggestions = cd.get_suggestions();
    assert!(suggestions.iter().any(|s| s["phrase"] == "supabase"));

    assert!(cd.accept_suggestion("supabase", None));
    assert!(cd.words.contains_key("supabase"));

    let had_redis = suggestions.iter().any(|s| s["phrase"] == "redis");
    let dismissed = cd.dismiss_suggestion("redis");
    if had_redis {
        assert!(dismissed);
    }
}

#[test]
fn in_place_voice_editing() {
    let (mut cd, _dir) = make_cd();
    let last = "We basically need to fix the router and make sure the server responds with status code 200.";

    let short = cd.detect_and_apply_in_place_edit("please make this shorter", last).unwrap();
    assert_eq!(short["in_place_edit"], true);
    assert_eq!(short["command"], "shorten");

    let prof = cd
        .detect_and_apply_in_place_edit("make it formal", "hey we gotta deploy this build")
        .unwrap();
    assert_eq!(prof["command"], "professional");
    assert!(prof["corrected"].as_str().unwrap().contains("Greetings"));

    let bullets = cd
        .detect_and_apply_in_place_edit("format as bullets", "task one. task two. task three.")
        .unwrap();
    assert!(bullets["corrected"].as_str().unwrap().starts_with("- "));
}
