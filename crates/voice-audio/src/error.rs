//! Error type shared by the audio modules.

/// `Invalid` is the Python `ValueError` (the server maps it to HTTP 400).
/// `Device` is a hardware problem: no device, permission denied, the stream
/// failed to open (the server should map it to 503 and report the message).
#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Device(String),
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

impl AudioError {
    pub fn invalid(msg: impl Into<String>) -> Self {
        AudioError::Invalid(msg.into())
    }

    pub fn device(msg: impl Into<String>) -> Self {
        AudioError::Device(msg.into())
    }

    /// True for the Python `ValueError` case.
    pub fn is_invalid(&self) -> bool {
        matches!(self, AudioError::Invalid(_))
    }
}

pub type AudioResult<T> = Result<T, AudioError>;
