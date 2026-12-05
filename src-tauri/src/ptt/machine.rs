//! Session state machine: key edges and clock ticks in, start/stop actions out.
//!
//! One session at a time. A new key-down while a session is recording or still being
//! transcribed never starts a second one.

use std::time::{Duration, Instant};

use super::config::TalkMode;
use super::keys::KeyEdge;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// Hold mode: the key came up.
    Released,
    /// Toggle mode: the key was pressed a second time.
    Toggled,
    /// No stop arrived within the maximum session length (lost key-up, lock screen).
    Timeout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    None,
    Start,
    Stop(StopReason),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Idle,
    Recording { since: Instant },
    /// Stop sent; waiting for the transcript and insertion to finish.
    Finishing { since: Instant },
}

/// How long a finishing session may take before the machine gives up waiting for it.
pub const FINISH_GRACE: Duration = Duration::from_secs(120);

#[derive(Debug)]
pub struct Machine {
    pub phase: Phase,
    key_down: bool,
}

impl Default for Machine {
    fn default() -> Self {
        Self { phase: Phase::Idle, key_down: false }
    }
}

impl Machine {
    pub fn key(&mut self, edge: KeyEdge, mode: TalkMode, now: Instant) -> Action {
        match edge {
            KeyEdge::Down => {
                if self.key_down {
                    return Action::None; // auto-repeat that slipped through
                }
                self.key_down = true;
                match self.phase {
                    Phase::Idle => {
                        self.phase = Phase::Recording { since: now };
                        Action::Start
                    }
                    Phase::Recording { .. } if mode == TalkMode::Toggle => {
                        self.phase = Phase::Finishing { since: now };
                        Action::Stop(StopReason::Toggled)
                    }
                    // Hold mode with a missed key-up: the new press continues the same session.
                    Phase::Recording { .. } => Action::None,
                    Phase::Finishing { .. } => Action::None,
                }
            }
            KeyEdge::Up => {
                if !self.key_down {
                    return Action::None;
                }
                self.key_down = false;
                match self.phase {
                    Phase::Recording { .. } if mode == TalkMode::Hold => {
                        self.phase = Phase::Finishing { since: now };
                        Action::Stop(StopReason::Released)
                    }
                    _ => Action::None,
                }
            }
        }
    }

    pub fn tick(&mut self, now: Instant, max: Duration) -> Action {
        match self.phase {
            Phase::Recording { since } if now.saturating_duration_since(since) >= max => {
                self.phase = Phase::Finishing { since: now };
                self.key_down = false;
                Action::Stop(StopReason::Timeout)
            }
            Phase::Finishing { since } if now.saturating_duration_since(since) >= FINISH_GRACE => {
                self.phase = Phase::Idle;
                Action::None
            }
            _ => Action::None,
        }
    }

    /// The session task reported that it is done (success or failure).
    pub fn finished(&mut self) {
        if matches!(self.phase, Phase::Finishing { .. }) {
            self.phase = Phase::Idle;
        }
    }

    /// The session task ended before a stop was sent (it could not start).
    pub fn aborted(&mut self) {
        self.phase = Phase::Idle;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use KeyEdge::{Down, Up};
    use TalkMode::{Hold, Toggle};

    const MAX: Duration = Duration::from_secs(120);

    #[test]
    fn hold_down_starts_up_stops() {
        let t = Instant::now();
        let mut m = Machine::default();
        assert_eq!(m.key(Down, Hold, t), Action::Start);
        assert_eq!(m.key(Down, Hold, t), Action::None, "repeat");
        assert_eq!(m.key(Up, Hold, t), Action::Stop(StopReason::Released));
        assert!(matches!(m.phase, Phase::Finishing { .. }));
        m.finished();
        assert_eq!(m.phase, Phase::Idle);
    }

    #[test]
    fn no_duplicate_session_while_finishing() {
        let t = Instant::now();
        let mut m = Machine::default();
        m.key(Down, Hold, t);
        m.key(Up, Hold, t);
        assert_eq!(m.key(Down, Hold, t), Action::None);
        assert_eq!(m.key(Up, Hold, t), Action::None);
        m.finished();
        assert_eq!(m.key(Down, Hold, t), Action::Start);
    }

    #[test]
    fn toggle_press_starts_second_press_stops() {
        let t = Instant::now();
        let mut m = Machine::default();
        assert_eq!(m.key(Down, Toggle, t), Action::Start);
        assert_eq!(m.key(Up, Toggle, t), Action::None);
        assert!(matches!(m.phase, Phase::Recording { .. }));
        assert_eq!(m.key(Down, Toggle, t), Action::Stop(StopReason::Toggled));
        assert_eq!(m.key(Up, Toggle, t), Action::None);
        assert_eq!(m.key(Down, Toggle, t), Action::None, "still finishing");
    }

    #[test]
    fn stuck_session_times_out_and_resets_key_state() {
        let t = Instant::now();
        let mut m = Machine::default();
        m.key(Down, Hold, t);
        assert_eq!(m.tick(t + Duration::from_secs(119), MAX), Action::None);
        assert_eq!(m.tick(t + MAX, MAX), Action::Stop(StopReason::Timeout));
        // The key-up never arrives; once finished, the next press starts a fresh session.
        m.finished();
        assert_eq!(m.key(Down, Hold, t + MAX), Action::Start);
    }

    #[test]
    fn finishing_that_never_reports_is_released() {
        let t = Instant::now();
        let mut m = Machine::default();
        m.key(Down, Hold, t);
        m.key(Up, Hold, t);
        assert_eq!(m.tick(t + FINISH_GRACE, MAX), Action::None);
        assert_eq!(m.phase, Phase::Idle);
    }

    #[test]
    fn stray_up_and_missed_up_are_harmless() {
        let t = Instant::now();
        let mut m = Machine::default();
        assert_eq!(m.key(Up, Hold, t), Action::None);
        assert_eq!(m.phase, Phase::Idle);
        m.key(Down, Hold, t);
        m.aborted();
        assert_eq!(m.phase, Phase::Idle);
    }
}
