//! Port of `tests/test_dictation_packs.py` — domain dictation packs.
//!
//! Hermetic: in-memory SQLite + temp JSON files + temp pack state. The shipped
//! `packs/*.json` at the workspace root are read but never written.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{json, Value};
use voice_store::{CorrectionDictionary, DictationPackManager, EchoScribeDb, PackError};

fn shipped_packs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("packs")
}

struct Ctx {
    cd: CorrectionDictionary,
    mgr: DictationPackManager,
    state_path: PathBuf,
    _dir: tempfile::TempDir,
    tmp: PathBuf,
}

fn setup() -> Ctx {
    let dir = tempfile::tempdir().unwrap();
    let tmp = dir.path().to_path_buf();
    let db = Arc::new(EchoScribeDb::open(tmp.join("dict_test.db")).unwrap());
    let mut cd = CorrectionDictionary::new(
        db,
        tmp.join("dictionary.json"),
        tmp.join("snippets.json"),
        tmp.join("suggestions.json"),
    );
    cd.clear_words();
    let state_path = tmp.join("packs_state.json");
    let mgr = DictationPackManager::new(shipped_packs_dir(), state_path.clone());
    Ctx { cd, mgr, state_path, _dir: dir, tmp }
}

fn corrected(cd: &mut CorrectionDictionary, text: &str) -> String {
    cd.apply(text, "clean", true, None, None)["corrected"].as_str().unwrap().to_string()
}

#[test]
fn shipped_packs_validate_and_counts() {
    let ctx = setup();
    assert_eq!(ctx.mgr.available_packs(), vec!["code", "legal", "medical"]);
    for name in ["code", "medical", "legal"] {
        let pack = ctx.mgr.load_pack(name).unwrap();
        assert_eq!(pack.name, name);
        assert!(!pack.version.is_empty());
        assert!(pack.entries.len() >= 25, "{name} has {} entries", pack.entries.len());
        assert!(pack.entries.len() <= 60);
    }
}

#[test]
fn shipped_pack_spot_checks() {
    let ctx = setup();
    let map = |name: &str| -> HashMap<String, String> {
        ctx.mgr
            .load_pack(name)
            .unwrap()
            .entries
            .iter()
            .map(|e| (e.phrase.clone(), e.replacement.clone()))
            .collect()
    };
    let code = map("code");
    assert_eq!(code["c i c d"], "CI/CD");
    assert_eq!(code["a p i"], "API");
    assert_eq!(code["null pointer exception"], "NullPointerException");
    let medical = map("medical");
    assert_eq!(medical["c t scan"], "CT scan");
    assert_eq!(medical["met formin"], "metformin");
    let legal = map("legal");
    assert_eq!(legal["tortoise interference"], "tortious interference");
    assert_eq!(legal["judgement"], "judgment");
}

#[test]
fn install_enable_disable_lifecycle() {
    let mut ctx = setup();
    let res = ctx.mgr.install_pack(&mut ctx.cd, "code", false).unwrap();
    assert_eq!(res["success"], true);
    assert!(res["installed"].as_u64().unwrap() > 25);
    assert_eq!(res["conflicts"], json!({}));
    assert!(corrected(&mut ctx.cd, "push the c i c d pipeline live").contains("CI/CD"));

    let dis = ctx.mgr.disable_pack(&mut ctx.cd, "code").unwrap();
    assert_eq!(dis["success"], true);
    assert!(dis["removed"].as_i64().unwrap() > 25);
    assert!(!corrected(&mut ctx.cd, "push the c i c d pipeline live").contains("CI/CD"));

    let en = ctx.mgr.enable_pack(&mut ctx.cd, "code").unwrap();
    assert_eq!(en["success"], true);
    assert!(corrected(&mut ctx.cd, "push the c i c d pipeline live").contains("CI/CD"));

    let un = ctx.mgr.uninstall_pack(&mut ctx.cd, "code").unwrap();
    assert_eq!(un["success"], true);
    assert!(un["removed"].as_i64().unwrap() > 25);
    assert!(!corrected(&mut ctx.cd, "push the c i c d pipeline live").contains("CI/CD"));

    if ctx.state_path.exists() {
        let state: Value = serde_json::from_str(&std::fs::read_to_string(&ctx.state_path).unwrap()).unwrap();
        assert!(state.get("code").is_none());
    }
}

#[test]
fn language_scoping_hindi_pack() {
    let mut ctx = setup();
    let pack_dir = ctx.tmp.join("test_packs");
    std::fs::create_dir_all(&pack_dir).unwrap();
    std::fs::write(
        pack_dir.join("hindi-test.json"),
        serde_json::to_string(&json!({
            "pack_format": 1, "name": "hindi-test", "version": "0.1.0", "language": "hi",
            "description": "Test-only Hindi pack for scoping checks.",
            "entries": [{"phrase": "dhanyavad", "replacement": "\u{0927}\u{0928}\u{094d}\u{092f}\u{0935}\u{093e}\u{0926}", "category": "test"}]
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        pack_dir.join("default-mini.json"),
        serde_json::to_string(&json!({
            "pack_format": 1, "name": "default-mini", "version": "0.1.0", "language": "default",
            "description": "Test-only global pack for scoping checks.",
            "entries": [{"phrase": "shipit test phrase", "replacement": "SHIPIT", "category": "test"}]
        }))
        .unwrap(),
    )
    .unwrap();
    let mgr = DictationPackManager::new(pack_dir, ctx.state_path.clone());
    mgr.install_pack(&mut ctx.cd, "hindi-test", false).unwrap();
    mgr.install_pack(&mut ctx.cd, "default-mini", false).unwrap();

    let devnagari = "\u{0927}\u{0928}\u{094d}\u{092f}\u{0935}\u{093e}\u{0926}";
    assert!(ctx.cd.apply("say dhanyavad loudly", "clean", true, Some("hi"), None)["corrected"].as_str().unwrap().contains(devnagari));
    assert!(ctx.cd.apply("say dhanyavad loudly", "clean", true, Some("hi-IN"), None)["corrected"].as_str().unwrap().contains(devnagari));
    assert!(!ctx.cd.apply("say dhanyavad loudly", "clean", true, Some("en"), None)["corrected"].as_str().unwrap().contains(devnagari));
    assert!(!ctx.cd.apply("say dhanyavad loudly", "clean", true, None, None)["corrected"].as_str().unwrap().contains(devnagari));

    assert!(ctx.cd.apply("run shipit test phrase now", "clean", true, Some("hi"), None)["corrected"].as_str().unwrap().contains("SHIPIT"));
    assert!(ctx.cd.apply("run shipit test phrase now", "clean", true, Some("en"), None)["corrected"].as_str().unwrap().contains("SHIPIT"));
}

#[test]
fn uninstall_precision_user_entries_survive() {
    let mut ctx = setup();
    assert!(ctx.cd.add_word("user only phrase", "USERKEPT", "test", "manual", "default", ""));
    assert!(ctx.cd.add_word("c i c d", "USER-CICD", "test", "manual", "default", ""));
    ctx.mgr.install_pack(&mut ctx.cd, "code", false).unwrap();

    let un = ctx.mgr.uninstall_pack(&mut ctx.cd, "code").unwrap();
    assert_eq!(un["success"], true);

    assert!(corrected(&mut ctx.cd, "run user only phrase now").contains("USERKEPT"));
    let out = corrected(&mut ctx.cd, "push the c i c d pipeline live");
    assert!(out.contains("USER-CICD"));
    assert!(!out.contains("CI/CD"));
    assert!(!corrected(&mut ctx.cd, "fix the null pointer exception bug").contains("NullPointerException"));
}

#[test]
fn user_entry_wins_over_pack() {
    let mut ctx = setup();
    assert!(ctx.cd.add_word("c i c d", "USER-CICD", "test", "manual", "default", ""));
    let res = ctx.mgr.install_pack(&mut ctx.cd, "code", false).unwrap();
    assert!(res["conflicts"].get("c i c d").is_some());
    let out = corrected(&mut ctx.cd, "push the c i c d pipeline live");
    assert!(out.contains("USER-CICD"));
    assert!(!out.contains("CI/CD"));

    assert!(ctx.cd.remove_word("c i c d", None, None));
    let res = ctx.mgr.install_pack(&mut ctx.cd, "code", false).unwrap();
    assert!(res["conflicts"].get("c i c d").is_none());
    assert!(corrected(&mut ctx.cd, "push the c i c d pipeline live").contains("CI/CD"));
}

#[test]
fn pack_wins_over_auto_learn_write_path() {
    let mut ctx = setup();
    assert!(ctx.cd.add_word("c i c d", "auto-guess", "auto-learned", "auto", "default", ""));
    let res = ctx.mgr.install_pack(&mut ctx.cd, "code", false).unwrap();
    assert!(res["conflicts"].get("c i c d").is_none());
    assert!(corrected(&mut ctx.cd, "push the c i c d pipeline live").contains("CI/CD"));
}

#[test]
fn post_paste_watcher_keeps_pack_entries() {
    let mut ctx = setup();
    ctx.mgr.install_pack(&mut ctx.cd, "code", false).unwrap();
    let res = ctx.cd.detect_post_paste_correction("open intellij now", "open IDEA now");
    assert!(res.is_none());
    assert!(corrected(&mut ctx.cd, "open intellij now").contains("IntelliJ"));
}

#[test]
fn review_flow_accept_dismiss_provenance() {
    let mut ctx = setup();
    let res = ctx.mgr.install_pack(&mut ctx.cd, "code", true).unwrap();
    assert_eq!(res["mode"], "review");
    assert!(res["staged"].as_u64().unwrap() > 25);

    let pending: HashMap<String, Value> = ctx
        .cd
        .get_suggestions()
        .into_iter()
        .map(|s| (s["phrase"].as_str().unwrap().to_string(), s))
        .collect();
    assert!(pending.contains_key("c i c d"));
    assert_eq!(pending["c i c d"]["pack"], "code");
    assert_eq!(pending["c i c d"]["proposed_replacement"], "CI/CD");

    assert!(ctx.cd.accept_suggestion("c i c d", None));
    assert_eq!(ctx.cd.words.get("c i c d").unwrap().added_via, "pack:code");
    assert!(corrected(&mut ctx.cd, "push the c i c d pipeline live").contains("CI/CD"));

    assert!(ctx.cd.dismiss_suggestion("u u i d"));
    let direct = ctx.mgr.install_pack(&mut ctx.cd, "code", false).unwrap();
    assert!(direct["dismissed_skipped"].as_array().unwrap().iter().any(|v| v == "u u i d"));
    assert!(!corrected(&mut ctx.cd, "paste the u u i d value").contains("UUID"));
}

#[test]
fn uninstall_drops_pending_pack_reviews() {
    let mut ctx = setup();
    ctx.mgr.install_pack(&mut ctx.cd, "code", true).unwrap();
    assert!(ctx.cd.get_suggestions().iter().any(|s| s["phrase"] == "c i c d"));
    let un = ctx.mgr.uninstall_pack(&mut ctx.cd, "code").unwrap();
    assert!(un["pending_review_dropped"].as_i64().unwrap() > 25);
    assert!(!ctx.cd.get_suggestions().iter().any(|s| s["phrase"] == "c i c d"));
}

#[test]
fn unknown_and_invalid_packs() {
    let mut ctx = setup();
    assert!(matches!(ctx.mgr.load_pack("no-such-pack"), Err(PackError::NotFound(_))));
    assert!(matches!(ctx.mgr.load_pack("../dictionary"), Err(PackError::Invalid(_))));

    let bad_dir = ctx.tmp.join("bad_packs");
    std::fs::create_dir_all(&bad_dir).unwrap();
    std::fs::write(
        bad_dir.join("empty.json"),
        serde_json::to_string(&json!({"pack_format": 1, "name": "empty", "version": "1", "language": "default", "entries": []})).unwrap(),
    )
    .unwrap();
    let bad_mgr = DictationPackManager::new(bad_dir, ctx.state_path.clone());
    assert!(matches!(bad_mgr.load_pack("empty"), Err(PackError::Invalid(_))));

    assert!(matches!(ctx.mgr.enable_pack(&mut ctx.cd, "code"), Err(PackError::Runtime(_))));
}
