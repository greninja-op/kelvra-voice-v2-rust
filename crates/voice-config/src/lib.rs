//! Kelvra Voice shared configuration.
//!
//! Port of `src/config.py`, `src/latency.py` and `src/auth/credential_vault.py`
//! from the Python service. Every other crate reads settings from here.

pub mod config;
pub mod latency;
pub mod vault;

pub use config::{discover_base_dir, Config, Paths};
pub use latency::{LatencyTracker, StageTimer, LATENCY_BUDGETS};
pub use vault::CredentialVault;
