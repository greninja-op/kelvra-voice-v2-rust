//! Port of `tests/test_speakers.py` (P2-10 household speaker profiles).
//! The per-speaker dictionary cases (`TestSpeakerDictionaryScope`) belong
//! to the text crate and the HTTP cases (`TestSpeakerEndpoints`) to the
//! server crate. `_resolve_speaker` lives here as `resolve_speaker`, so that
//! case is ported in full.

#[allow(dead_code)]
mod common;

use std::path::Path;
use std::sync::Arc;

use common::*;
use voice_audio::speakers::{
    read_speakers_json, resolve_speaker, BaselineSpectralEmbedder, JsonSpeakerStore, MemorySpeakerStore,
    SpeakerConfig, SpeakerEmbedder, SpeakerRegistry, SpeakerStore, UNIDENTIFIED,
};

struct Clips {
    alice: Vec<u8>,
    bob: Vec<u8>,
    alice_variant: Vec<u8>,
    bob_variant: Vec<u8>,
    stranger: Vec<u8>,
    noise: Vec<u8>,
}

fn clips() -> Clips {
    Clips {
        alice: pcm(&sine(0.6, 220.0, 0.5)),
        bob: pcm(&sine(0.6, 440.0, 0.5)),
        alice_variant: pcm(&sine_phase(0.4, 220.0, 0.3, 1.1)),
        bob_variant: pcm(&sine_phase(0.8, 440.0, 0.7, 2.2)),
        stranger: pcm(&sine(0.6, 330.0, 0.5)),
        noise: pcm(&noise(0.6, 0.05, 7)),
    }
}

/// Isolated registry: in-memory primary store + temp JSON fallback.
fn make_registry(dir: &Path, threshold: f64) -> (SpeakerRegistry, Arc<MemorySpeakerStore>) {
    let store = Arc::new(MemorySpeakerStore::new());
    let reg = SpeakerRegistry::new(
        SpeakerConfig { match_threshold: threshold, ..SpeakerConfig::default() },
        None,
        Some(store.clone() as Arc<dyn SpeakerStore>),
        Some(dir.join("speakers.json")),
    );
    (reg, store)
}

// -- TestBaselineHonesty --------------------------------------------------

#[test]
fn same_tone_matches_cross_tone_does_not() {
    let c = clips();
    let emb = BaselineSpectralEmbedder::default();
    let a = emb.embed(&c.alice).unwrap();
    let a2 = emb.embed(&c.alice_variant).unwrap();
    let b = emb.embed(&c.bob).unwrap();
    let s = emb.embed(&c.stranger).unwrap();
    assert_eq!(a.len(), emb.embedding_dim());
    assert!(emb.similarity(&a, &a2) >= 0.95, "{}", emb.similarity(&a, &a2));
    assert!(emb.similarity(&a, &b) < 0.85);
    assert!(emb.similarity(&a, &s) < 0.85);
    assert!(emb.similarity(&b, &s) < 0.85);
}

#[test]
fn silence_embeds_to_zero_and_never_matches() {
    let c = clips();
    let emb = BaselineSpectralEmbedder::default();
    let silent = emb.embed(&pcm(&silence(0.6))).unwrap();
    assert!(silent.iter().all(|v| *v == 0.0));
    let voice = emb.embed(&c.alice).unwrap();
    assert_eq!(emb.similarity(&silent, &voice), 0.0);
    assert_eq!(emb.similarity(&silent, &silent), 0.0);
    assert_eq!(emb.embed(b"").unwrap(), silent);
}

#[test]
fn limits_are_documented_in_code() {
    let src = include_str!("../src/speakers.rs");
    let flat: String = src
        .replace("//!", " ")
        .replace("///", " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    for marker in [
        "CANNOT identify real human voices",
        "MUST NEVER be presented as human speaker recognition",
        "ECAPA",
        "Resemblyzer",
        "zero vector",
    ] {
        assert!(flat.contains(marker), "honesty marker missing: {marker}");
    }
}

struct LoudEmbedder;

impl SpeakerEmbedder for LoudEmbedder {
    fn name(&self) -> &str {
        "LoudEmbedder"
    }
    fn embed(&self, _pcm: &[u8]) -> anyhow::Result<Vec<f64>> {
        Ok(vec![1.0; self.embedding_dim()])
    }
}

#[test]
fn custom_embedder_slot() {
    let tmp = tempfile::tempdir().unwrap();
    let (reg, _) = make_registry(tmp.path(), 0.85);
    reg.set_embedder(Arc::new(LoudEmbedder));
    assert_eq!(reg.embedder_name(), "LoudEmbedder");
}

// -- TestRegistryLifecycle ------------------------------------------------

#[test]
fn no_enrollment_means_everyone_unidentified() {
    let c = clips();
    let tmp = tempfile::tempdir().unwrap();
    let (reg, _) = make_registry(tmp.path(), 0.85);
    assert_eq!(reg.enrolled_count(), 0);
    let res = reg.identify(&c.alice);
    assert_eq!(res["speaker_id"], UNIDENTIFIED);
    assert_eq!(res["confidence"], 0.0);
}

#[test]
fn enroll_two_voices_each_identifies() {
    let c = clips();
    let tmp = tempfile::tempdir().unwrap();
    let (reg, _) = make_registry(tmp.path(), 0.85);
    reg.enroll("alice", &c.alice, "Alice").unwrap();
    reg.enroll("bob", &c.bob, "Bob").unwrap();
    assert_eq!(reg.enrolled_count(), 2);
    let ra = reg.identify(&c.alice_variant);
    assert_eq!(ra["speaker_id"], "alice");
    assert!(ra["confidence"].as_f64().unwrap() >= 0.85);
    let rb = reg.identify(&c.bob_variant);
    assert_eq!(rb["speaker_id"], "bob");
    assert!(rb["confidence"].as_f64().unwrap() >= 0.85);
}

#[test]
fn unknown_stays_unidentified_never_misattributed() {
    let c = clips();
    let tmp = tempfile::tempdir().unwrap();
    let (reg, _) = make_registry(tmp.path(), 0.85);
    reg.enroll("alice", &c.alice, "").unwrap();
    reg.enroll("bob", &c.bob, "").unwrap();
    let silent = pcm(&silence(0.6));
    for clip in [&c.stranger, &c.noise, &silent, &Vec::new()] {
        let res = reg.identify(clip);
        assert_eq!(res["speaker_id"], UNIDENTIFIED, "must never misattribute");
        assert!(res["confidence"].as_f64().unwrap() < 0.85);
    }
}

#[test]
fn match_interface_shape() {
    let c = clips();
    let tmp = tempfile::tempdir().unwrap();
    let (reg, _) = make_registry(tmp.path(), 0.85);
    let (pid, conf) = reg.match_embedding(&reg.embedder().embed(&c.alice).unwrap());
    assert!(pid.is_none());
    assert_eq!(conf, 0.0);
    reg.enroll("alice", &c.alice, "").unwrap();
    let (pid, conf) = reg.match_embedding(&reg.embedder().embed(&c.alice_variant).unwrap());
    assert_eq!(pid.as_deref(), Some("alice"));
    assert!(conf >= 0.85);
}

#[test]
fn reenroll_replaces_and_remove_purge_work() {
    let c = clips();
    let tmp = tempfile::tempdir().unwrap();
    let (reg, store) = make_registry(tmp.path(), 0.85);
    reg.enroll("alice", &c.alice, "").unwrap();
    reg.enroll("alice", &c.bob, "").unwrap();
    assert_eq!(reg.identify(&c.bob_variant)["speaker_id"], "alice");
    assert_eq!(reg.enrolled_count(), 1);

    assert!(!reg.remove("nobody"));
    assert!(reg.remove("alice"));
    assert_eq!(reg.enrolled_count(), 0);
    assert_eq!(reg.identify(&c.bob)["speaker_id"], UNIDENTIFIED);
    assert!(store.get_speakers(false).unwrap().is_empty());

    reg.enroll("alice", &c.alice, "").unwrap();
    reg.enroll("bob", &c.bob, "").unwrap();
    let purged = reg.purge();
    assert_eq!(purged["purged"], 2);
    assert_eq!(purged["success"], true);
    assert_eq!(reg.enrolled_count(), 0);
    assert!(reg.list_profiles().is_empty());
    assert_eq!(reg.identify(&c.alice)["speaker_id"], UNIDENTIFIED);
    assert!(store.get_speakers(false).unwrap().is_empty());
}

#[test]
fn list_hides_embeddings_and_rejects_bad_ids() {
    let c = clips();
    let tmp = tempfile::tempdir().unwrap();
    let (reg, _) = make_registry(tmp.path(), 0.85);
    let res = reg.enroll("alice", &c.alice, "Alice").unwrap();
    for key in ["success", "profile_id", "display_name", "embedding_dim", "profiles_count"] {
        assert!(res.get(key).is_some(), "enroll missing {key}");
    }
    let profiles = reg.list_profiles();
    assert_eq!(profiles.len(), 1);
    assert_eq!(profiles[0]["profile_id"], "alice");
    assert!(profiles[0].get("embedding").is_none());
    assert!(profiles[0].get("embedding_dim").is_some());
    assert!(reg.enroll(UNIDENTIFIED, &c.alice, "").unwrap_err().is_invalid());
    assert!(reg.enroll("   ", &c.alice, "").unwrap_err().is_invalid());
    assert!(reg.enroll("alice2", &pcm(&silence(0.5)), "").unwrap_err().is_invalid());
}

#[test]
fn persistence_round_trip() {
    let c = clips();
    let tmp = tempfile::tempdir().unwrap();
    let (reg, _) = make_registry(tmp.path(), 0.85);
    reg.enroll("alice", &c.alice, "").unwrap();
    reg.reload();
    assert_eq!(reg.enrolled_count(), 1);
    assert_eq!(reg.identify(&c.alice_variant)["speaker_id"], "alice");
}

#[test]
fn json_fallback_written_and_migrated_into_empty_store() {
    let c = clips();
    let tmp = tempfile::tempdir().unwrap();
    {
        let (reg, _) = make_registry(tmp.path(), 0.85);
        reg.enroll("alice", &c.alice, "Alice").unwrap();
    }
    // Python fallback format on disk.
    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(tmp.path().join("speakers.json")).unwrap()).unwrap();
    assert_eq!(raw["version"], "1.0");
    let rec = &raw["profiles"]["alice"];
    assert_eq!(rec["display_name"], "Alice");
    assert_eq!(rec["sample_rate"], 16000);
    assert_eq!(rec["embedding"].as_array().unwrap().len(), 24);
    assert!(rec.get("updated_at").is_some());
    // Fresh empty store: the registry reads the JSON and migrates it.
    let (reg2, store2) = make_registry(tmp.path(), 0.85);
    assert_eq!(reg2.identify(&c.alice_variant)["speaker_id"], "alice");
    let rows = store2.get_speakers(true).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].profile_id, "alice");
    assert_eq!(rows[0].embedding.as_ref().unwrap().len(), 24);
}

#[test]
fn json_store_impl_round_trip() {
    let tmp = tempfile::tempdir().unwrap();
    let store = JsonSpeakerStore::new(tmp.path().join("store.json"));
    assert!(store.upsert_speaker("Alice", "  A  ", &[0.1, 0.2], 16000).unwrap());
    assert!(!store.upsert_speaker("", "x", &[0.1], 16000).unwrap());
    assert!(store.upsert_speaker("unidentified", "x", &[0.1], 16000).is_err());
    let rows = store.get_speakers(false).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].profile_id, "alice");
    assert_eq!(rows[0].display_name, "A");
    assert_eq!(rows[0].embedding_dim, 2);
    assert!(rows[0].embedding.is_none());
    assert_eq!(store.get_speakers(true).unwrap()[0].embedding.as_deref(), Some(&[0.1, 0.2][..]));
    assert_eq!(read_speakers_json(store.path(), 16000).len(), 1);
    assert!(!store.remove_speaker("bob").unwrap());
    assert!(store.remove_speaker("alice").unwrap());
    store.upsert_speaker("a1", "", &[1.0], 16000).unwrap();
    store.upsert_speaker("b1", "", &[1.0], 16000).unwrap();
    assert_eq!(store.purge_speakers().unwrap(), 2);
    assert!(store.get_speakers(false).unwrap().is_empty());
}

#[test]
fn memory_store_sorted_and_keeps_created_at() {
    let store = MemorySpeakerStore::new();
    store.upsert_speaker("zed", "", &[1.0], 16000).unwrap();
    store.upsert_speaker("amy", "", &[1.0], 16000).unwrap();
    let first = store.get_speakers(false).unwrap();
    assert_eq!(first[0].profile_id, "amy");
    assert_eq!(first[1].profile_id, "zed");
    let created = first[0].created_at.clone();
    store.upsert_speaker("amy", "Amy", &[0.5, 0.5], 16000).unwrap();
    let again = store.get_speakers(true).unwrap();
    assert_eq!(again[0].created_at, created);
    assert_eq!(again[0].embedding_dim, 2);
}

// -- TestSpeakerZeroNetwork -----------------------------------------------

#[test]
fn module_has_no_network_imports() {
    assert_no_network("speakers.rs", include_str!("../src/speakers.rs"));
}

#[test]
fn identify_works_offline() {
    let c = clips();
    let tmp = tempfile::tempdir().unwrap();
    let (reg, _) = make_registry(tmp.path(), 0.85);
    reg.enroll("alice", &c.alice, "").unwrap();
    assert_eq!(reg.identify(&c.alice_variant)["speaker_id"], "alice");
    assert_eq!(reg.identify(&c.stranger)["speaker_id"], UNIDENTIFIED);
}

// -- TestSpeakerEndpoints: status shape + transcribe-path resolution ------

#[test]
fn status_shape() {
    let c = clips();
    let tmp = tempfile::tempdir().unwrap();
    let (reg, _) = make_registry(tmp.path(), 0.85);
    reg.enroll("alice", &c.alice, "Alice").unwrap();
    let body = reg.get_status();
    for key in [
        "profiles",
        "count",
        "unidentified_label",
        "embedder",
        "embedding_dim",
        "match_threshold",
        "sample_rate",
        "local_only",
        "network_egress",
        "browser_api_used",
    ] {
        assert!(body.get(key).is_some(), "missing {key}");
    }
    assert_eq!(body["count"], 1);
    assert_eq!(body["unidentified_label"], UNIDENTIFIED);
    assert_eq!(body["embedder"], "BaselineSpectralEmbedder");
    assert_eq!(body["local_only"], true);
    for p in body["profiles"].as_array().unwrap() {
        assert!(p.get("embedding").is_none());
    }
}

#[test]
fn transcribe_path_speaker_resolution_never_forced() {
    let c = clips();
    let tmp = tempfile::tempdir().unwrap();
    let (reg, _) = make_registry(tmp.path(), 0.85);
    reg.enroll("alice", &c.alice, "").unwrap();
    reg.enroll("bob", &c.bob, "").unwrap();

    let explicit = resolve_speaker(&reg, &c.alice, Some("alice"), true);
    assert_eq!(explicit["speaker_id"], "alice");
    assert_eq!(explicit["speaker_source"], "explicit");
    assert_eq!(explicit["scope_speaker"], "alice");

    let identified = resolve_speaker(&reg, &c.bob_variant, None, true);
    assert_eq!(identified["speaker_id"], "bob");
    assert_eq!(identified["speaker_source"], "identified");

    let unknown = resolve_speaker(&reg, &c.stranger, None, true);
    assert_eq!(unknown["speaker_id"], UNIDENTIFIED);
    assert!(unknown["scope_speaker"].is_null());

    let tmp2 = tempfile::tempdir().unwrap();
    let (empty_reg, _) = make_registry(tmp2.path(), 0.85);
    assert_eq!(resolve_speaker(&empty_reg, &c.alice, None, true)["speaker_id"], UNIDENTIFIED);
}
