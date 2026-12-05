//! Phase B HTTP surface: learning review/removal endpoints and metrics.

mod common;

use common::TestApp;
use serde_json::json;

async fn observe(app: &TestApp, orig: &str, cur: &str) -> serde_json::Value {
    app.post_json("/api/dictionary/auto-add", json!({"original_inserted": orig, "current_field_text": cur})).await.json()
}

#[tokio::test]
async fn learning_candidate_promote_review_and_remove_cycle() {
    let app = TestApp::new();

    // One observation -> pending candidate.
    let d = observe(&app, "we configured fast api", "we configured FastAPI").await;
    assert_eq!(d["status"], "observed");

    let cands = app.get("/api/learning/candidates").await.json();
    assert_eq!(cands["count"], 1);
    assert_eq!(cands["candidates"][0]["wrong"], "fast api");
    assert_eq!(cands["min_observations"], 2);

    // Second distinct context -> promoted to a learned rule.
    let d2 = observe(&app, "the fast api layer", "the FastAPI layer").await;
    assert_eq!(d2["status"], "promoted");

    let rules = app.get("/api/learning/rules").await.json();
    assert!(rules["rules"].as_array().unwrap().iter().any(|r| r["wrong"] == "fast api" && r["added_via"] == "learned"));

    // Remove it: records a rule_removed event and suppresses re-learning.
    let del = app.delete("/api/learning/rules/fast%20api").await;
    assert_eq!(del.status, 200);
    assert_eq!(del.json()["was"], "FastAPI");

    // Re-feeding the same pair must not re-learn (suppressed).
    observe(&app, "another fast api call", "another FastAPI call").await;
    let s2 = observe(&app, "yet another fast api thing", "yet another FastAPI thing").await;
    assert_eq!(s2["suppressed"], true);
    assert_eq!(s2["success"], false);

    // Reset is fail-closed.
    let bad = app.post_json("/api/learning/reset", json!({})).await;
    assert_eq!(bad.status, 400);
    let ok = app.post_json("/api/learning/reset", json!({"confirm": true})).await;
    assert_eq!(ok.status, 200);
    assert_eq!(ok.json()["success"], true);
}

#[tokio::test]
async fn learning_accept_and_dismiss_endpoints() {
    let app = TestApp::new();
    observe(&app, "we use superbase", "we use Supabase").await;

    // Accept the pending candidate directly.
    let acc = app.post_json("/api/learning/candidates/accept", json!({"wrong": "superbase"})).await;
    assert_eq!(acc.status, 200);
    assert_eq!(acc.json()["success"], true);
    let rules = app.get("/api/learning/rules").await.json();
    assert!(rules["rules"].as_array().unwrap().iter().any(|r| r["wrong"] == "superbase"));

    // Dismiss a non-existent candidate -> 404.
    let miss = app.post_json("/api/learning/candidates/dismiss", json!({"wrong": "nothinghere"})).await;
    assert_eq!(miss.status, 404);
}

#[tokio::test]
async fn learning_metrics_shape_and_counts() {
    let app = TestApp::new();
    observe(&app, "we configured fast api", "we configured FastAPI").await;
    observe(&app, "the fast api layer", "the FastAPI layer").await;

    let m = app.get("/api/learning/metrics?days=30").await.json();
    assert_eq!(m["days"], 30);
    assert_eq!(m["local_only"], true);
    assert!(m["per_day"].is_array());
    assert!(m["totals"]["corrections"].as_i64().unwrap() >= 2);
    assert!(m["totals"].get("corrections_per_100").is_some());
    assert!(m["totals"].get("suggestion_acceptance_rate").is_some());
    assert!(m.get("latency").is_some());
}
