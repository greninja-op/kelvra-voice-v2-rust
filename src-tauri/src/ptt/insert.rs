//! Inserting the final text into the app that had focus when the key went down.
//!
//! Win32 sits behind the `Desktop` trait; the decisions and the fallbacks are plain code.

use std::time::Duration;

use super::config::InsertMode;
use super::machine::StopReason;

/// A top-level window handle as an integer (HWND values are not `Send`).
pub type WinId = isize;

pub const VK_RETURN: u16 = 0x0D;
pub const VK_TAB: u16 = 0x09;
pub const VK_CONTROL: u16 = 0x11;
pub const VK_V: u16 = 0x56;

/// One keyboard event for `SendInput`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stroke {
    /// `KEYEVENTF_UNICODE` with one UTF-16 code unit.
    Unicode { unit: u16, up: bool },
    /// A virtual key (Enter, Tab, Ctrl, V).
    Vk { vk: u16, up: bool },
}

fn tap_vk(out: &mut Vec<Stroke>, vk: u16) {
    out.push(Stroke::Vk { vk, up: false });
    out.push(Stroke::Vk { vk, up: true });
}

/// Text to key events. Characters outside the BMP become a surrogate pair, each unit sent as
/// its own down/up; Windows joins the pair into one character. `\r\n`, `\n` and `\r` become one
/// Enter, `\t` becomes Tab (Unicode Enter/Tab events are not understood by every app).
pub fn text_to_strokes(text: &str) -> Vec<Stroke> {
    let mut out = Vec::with_capacity(text.len() * 2);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                tap_vk(&mut out, VK_RETURN);
            }
            '\n' => tap_vk(&mut out, VK_RETURN),
            '\t' => tap_vk(&mut out, VK_TAB),
            c => {
                let mut buf = [0u16; 2];
                for &unit in c.encode_utf16(&mut buf).iter() {
                    out.push(Stroke::Unicode { unit, up: false });
                    out.push(Stroke::Unicode { unit, up: true });
                }
            }
        }
    }
    out
}

pub fn ctrl_v_strokes() -> Vec<Stroke> {
    vec![
        Stroke::Vk { vk: VK_CONTROL, up: false },
        Stroke::Vk { vk: VK_V, up: false },
        Stroke::Vk { vk: VK_V, up: true },
        Stroke::Vk { vk: VK_CONTROL, up: true },
    ]
}

/// The window that had focus at key-down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub hwnd: Option<WinId>,
    /// The window belongs to Kelvra Voice itself.
    pub is_self: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyWhy {
    /// Another window has focus now; typing would land in the wrong place.
    FocusChanged,
    /// No foreground window at key-down (desktop, lock screen).
    NoTarget,
    /// The session ended on the safety timeout; nobody is necessarily watching.
    Timeout,
    /// Modifier keys were still held, so typed text would turn into shortcuts.
    ModifiersHeld,
    /// Windows dropped the input. Usually the target runs as administrator (UIPI).
    InputBlocked,
}

impl CopyWhy {
    pub fn message(self) -> &'static str {
        match self {
            CopyWhy::FocusChanged => "Focus moved to another window",
            CopyWhy::NoTarget => "No app had focus",
            CopyWhy::Timeout => "Stopped after the time limit",
            CopyWhy::ModifiersHeld => "Modifier keys were still held",
            CopyWhy::InputBlocked => "That app does not accept typed input (it may run as administrator)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// Kelvra Voice was focused: hand the text to the HUD instead of typing.
    ShowInApp,
    Type,
    Paste,
    CopyOnly(CopyWhy),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InsertPrefs {
    pub mode: InsertMode,
    pub paste_long_text: bool,
    pub long_text_chars: usize,
}

pub fn plan(target: Target, fg_now: Option<WinId>, reason: StopReason, chars: usize, prefs: InsertPrefs) -> Plan {
    if target.is_self {
        return Plan::ShowInApp;
    }
    let Some(hwnd) = target.hwnd else {
        return Plan::CopyOnly(CopyWhy::NoTarget);
    };
    if fg_now != Some(hwnd) {
        return Plan::CopyOnly(CopyWhy::FocusChanged);
    }
    if reason == StopReason::Timeout {
        return Plan::CopyOnly(CopyWhy::Timeout);
    }
    match prefs.mode {
        InsertMode::Paste => Plan::Paste,
        InsertMode::Type if prefs.paste_long_text && chars > prefs.long_text_chars => Plan::Paste,
        InsertMode::Type => Plan::Type,
    }
}

/// Text clipboard contents before a paste.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ClipSnapshot {
    pub text: Option<String>,
    /// The clipboard holds something that is not text (an image, files).
    pub other_formats: bool,
}

pub trait Desktop {
    fn foreground(&self) -> Option<WinId>;
    fn modifiers_held(&self) -> bool;
    /// Returns how many events Windows accepted.
    fn send(&self, strokes: &[Stroke]) -> usize;
    fn clipboard_snapshot(&self) -> Result<ClipSnapshot, String>;
    fn set_clipboard_text(&self, text: &str) -> Result<(), String>;
    fn clear_clipboard(&self) -> Result<(), String>;
    fn clipboard_seq(&self) -> u32;
    fn sleep(&self, d: Duration);
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Typed,
    Pasted,
    ShownInApp,
    Copied(CopyWhy),
    Failed(String),
}

const MODIFIER_WAIT: Duration = Duration::from_millis(1500);
const POLL: Duration = Duration::from_millis(20);
/// The target reads the clipboard while handling Ctrl+V; restoring sooner can paste the old text.
pub const RESTORE_DELAY: Duration = Duration::from_millis(600);

fn copy(d: &dyn Desktop, text: &str, why: CopyWhy) -> Outcome {
    match d.set_clipboard_text(text) {
        Ok(()) => Outcome::Copied(why),
        Err(e) => Outcome::Failed(format!("{}; copying also failed: {e}", why.message())),
    }
}

/// Carry out `plan` for `text`, falling back to the clipboard whenever typing is unsafe.
pub fn deliver(d: &dyn Desktop, text: &str, plan: Plan, target: Option<WinId>) -> Outcome {
    let paste = match plan {
        Plan::ShowInApp => return Outcome::ShownInApp,
        Plan::CopyOnly(why) => return copy(d, text, why),
        Plan::Type => false,
        Plan::Paste => true,
    };

    // The shortcut's own modifiers (Ctrl+Shift+Space) may still be down; typed letters would
    // become Ctrl+letter shortcuts in the target.
    let mut waited = Duration::ZERO;
    while d.modifiers_held() {
        if waited >= MODIFIER_WAIT {
            return copy(d, text, CopyWhy::ModifiersHeld);
        }
        d.sleep(POLL);
        waited += POLL;
    }
    if d.foreground() != target {
        return copy(d, text, CopyWhy::FocusChanged);
    }

    if paste {
        match d.clipboard_snapshot() {
            // Only text is saved and restored, so never overwrite an image or a file list.
            Ok(snap) if snap.text.is_some() || !snap.other_formats => return paste_with_restore(d, text, snap),
            Ok(_) | Err(_) => {} // fall through to typing
        }
    }

    let strokes = text_to_strokes(text);
    let sent = d.send(&strokes);
    if sent < strokes.len() {
        // UIPI drops the whole call when the target is elevated, so normally nothing was typed.
        return copy(d, text, CopyWhy::InputBlocked);
    }
    Outcome::Typed
}

fn paste_with_restore(d: &dyn Desktop, text: &str, snap: ClipSnapshot) -> Outcome {
    if let Err(e) = d.set_clipboard_text(text) {
        return Outcome::Failed(format!("Could not use the clipboard: {e}"));
    }
    let ours = d.clipboard_seq();
    let keys = ctrl_v_strokes();
    if d.send(&keys) < keys.len() {
        // Leave the text on the clipboard so the user can paste it.
        return Outcome::Copied(CopyWhy::InputBlocked);
    }
    d.sleep(RESTORE_DELAY);
    // Restore only if nobody copied something else in the meantime.
    if d.clipboard_seq() == ours {
        let _ = match snap.text {
            Some(prev) => d.set_clipboard_text(&prev),
            None => d.clear_clipboard(),
        };
    }
    Outcome::Pasted
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    #[test]
    fn ascii_becomes_down_up_pairs() {
        let s = text_to_strokes("hi");
        assert_eq!(
            s,
            vec![
                Stroke::Unicode { unit: 'h' as u16, up: false },
                Stroke::Unicode { unit: 'h' as u16, up: true },
                Stroke::Unicode { unit: 'i' as u16, up: false },
                Stroke::Unicode { unit: 'i' as u16, up: true },
            ]
        );
    }

    #[test]
    fn astral_char_splits_into_surrogate_pair() {
        // U+1D11E MUSICAL SYMBOL G CLEF = D834 DD1E.
        let s = text_to_strokes("\u{1D11E}");
        assert_eq!(
            s,
            vec![
                Stroke::Unicode { unit: 0xD834, up: false },
                Stroke::Unicode { unit: 0xD834, up: true },
                Stroke::Unicode { unit: 0xDD1E, up: false },
                Stroke::Unicode { unit: 0xDD1E, up: true },
            ]
        );
        // BMP non-ASCII stays one unit.
        assert_eq!(text_to_strokes("\u{00E9}").len(), 2);
        assert_eq!(text_to_strokes("\u{0928}\u{092E}").len(), 4);
    }

    #[test]
    fn newlines_and_tabs_become_keys() {
        let enter = [Stroke::Vk { vk: VK_RETURN, up: false }, Stroke::Vk { vk: VK_RETURN, up: true }];
        assert_eq!(text_to_strokes("\n"), enter);
        assert_eq!(text_to_strokes("\r\n"), enter);
        assert_eq!(text_to_strokes("\r"), enter);
        assert_eq!(text_to_strokes("a\r\n\r\nb").len(), 2 + 4 + 2);
        assert_eq!(text_to_strokes("\t")[0], Stroke::Vk { vk: VK_TAB, up: false });
    }

    const PREFS: InsertPrefs = InsertPrefs { mode: InsertMode::Type, paste_long_text: true, long_text_chars: 400 };
    const T: Target = Target { hwnd: Some(42), is_self: false };

    #[test]
    fn plan_same_window_types() {
        assert_eq!(plan(T, Some(42), StopReason::Released, 10, PREFS), Plan::Type);
        assert_eq!(plan(T, Some(42), StopReason::Toggled, 10, PREFS), Plan::Type);
    }

    #[test]
    fn plan_changed_window_copies() {
        assert_eq!(plan(T, Some(7), StopReason::Released, 10, PREFS), Plan::CopyOnly(CopyWhy::FocusChanged));
        assert_eq!(plan(T, None, StopReason::Released, 10, PREFS), Plan::CopyOnly(CopyWhy::FocusChanged));
    }

    #[test]
    fn plan_self_shows_in_app_even_if_focus_moved() {
        let me = Target { hwnd: Some(1), is_self: true };
        assert_eq!(plan(me, Some(1), StopReason::Released, 10, PREFS), Plan::ShowInApp);
        assert_eq!(plan(me, Some(9), StopReason::Released, 10, PREFS), Plan::ShowInApp);
    }

    #[test]
    fn plan_no_target_or_timeout_copies() {
        let none = Target { hwnd: None, is_self: false };
        assert_eq!(plan(none, None, StopReason::Released, 1, PREFS), Plan::CopyOnly(CopyWhy::NoTarget));
        assert_eq!(plan(T, Some(42), StopReason::Timeout, 1, PREFS), Plan::CopyOnly(CopyWhy::Timeout));
    }

    #[test]
    fn plan_long_text_and_paste_mode() {
        assert_eq!(plan(T, Some(42), StopReason::Released, 400, PREFS), Plan::Type);
        assert_eq!(plan(T, Some(42), StopReason::Released, 401, PREFS), Plan::Paste);
        let no_fallback = InsertPrefs { paste_long_text: false, ..PREFS };
        assert_eq!(plan(T, Some(42), StopReason::Released, 5000, no_fallback), Plan::Type);
        let paste = InsertPrefs { mode: InsertMode::Paste, ..PREFS };
        assert_eq!(plan(T, Some(42), StopReason::Released, 1, paste), Plan::Paste);
    }

    /// Scripted desktop for the delivery tests.
    struct Fake {
        fg: Cell<Option<WinId>>,
        mods_held_polls: Cell<u32>,
        accept: Cell<Option<usize>>, // None = accept everything
        sent: RefCell<Vec<Stroke>>,
        clip: RefCell<ClipSnapshot>,
        seq: Cell<u32>,
        bump_seq_on_sleep: Cell<bool>,
        slept: Cell<Duration>,
    }

    impl Fake {
        fn new() -> Self {
            Fake {
                fg: Cell::new(Some(42)),
                mods_held_polls: Cell::new(0),
                accept: Cell::new(None),
                sent: RefCell::new(Vec::new()),
                clip: RefCell::new(ClipSnapshot { text: Some("before".into()), other_formats: false }),
                seq: Cell::new(1),
                bump_seq_on_sleep: Cell::new(false),
                slept: Cell::new(Duration::ZERO),
            }
        }
        fn clip_text(&self) -> Option<String> {
            self.clip.borrow().text.clone()
        }
    }

    impl Desktop for Fake {
        fn foreground(&self) -> Option<WinId> {
            self.fg.get()
        }
        fn modifiers_held(&self) -> bool {
            let n = self.mods_held_polls.get();
            if n > 0 {
                self.mods_held_polls.set(n - 1);
                true
            } else {
                false
            }
        }
        fn send(&self, strokes: &[Stroke]) -> usize {
            let n = self.accept.get().unwrap_or(strokes.len()).min(strokes.len());
            self.sent.borrow_mut().extend_from_slice(&strokes[..n]);
            n
        }
        fn clipboard_snapshot(&self) -> Result<ClipSnapshot, String> {
            Ok(self.clip.borrow().clone())
        }
        fn set_clipboard_text(&self, text: &str) -> Result<(), String> {
            *self.clip.borrow_mut() = ClipSnapshot { text: Some(text.into()), other_formats: false };
            self.seq.set(self.seq.get() + 1);
            Ok(())
        }
        fn clear_clipboard(&self) -> Result<(), String> {
            *self.clip.borrow_mut() = ClipSnapshot::default();
            self.seq.set(self.seq.get() + 1);
            Ok(())
        }
        fn clipboard_seq(&self) -> u32 {
            self.seq.get()
        }
        fn sleep(&self, d: Duration) {
            self.slept.set(self.slept.get() + d);
            if self.bump_seq_on_sleep.get() {
                self.seq.set(self.seq.get() + 1);
            }
        }
    }

    #[test]
    fn type_success() {
        let d = Fake::new();
        assert_eq!(deliver(&d, "ok", Plan::Type, Some(42)), Outcome::Typed);
        assert_eq!(d.sent.borrow().len(), 4);
        assert_eq!(d.clip_text().as_deref(), Some("before"), "clipboard untouched");
    }

    #[test]
    fn uipi_shortfall_copies_instead() {
        let d = Fake::new();
        d.accept.set(Some(0));
        assert_eq!(deliver(&d, "secret", Plan::Type, Some(42)), Outcome::Copied(CopyWhy::InputBlocked));
        assert_eq!(d.clip_text().as_deref(), Some("secret"));
    }

    #[test]
    fn focus_change_after_wait_copies_and_types_nothing() {
        let d = Fake::new();
        d.fg.set(Some(7));
        assert_eq!(deliver(&d, "x", Plan::Type, Some(42)), Outcome::Copied(CopyWhy::FocusChanged));
        assert!(d.sent.borrow().is_empty());
    }

    #[test]
    fn waits_for_modifiers_then_types() {
        let d = Fake::new();
        d.mods_held_polls.set(5);
        assert_eq!(deliver(&d, "x", Plan::Type, Some(42)), Outcome::Typed);
        assert_eq!(d.slept.get(), POLL * 5);
    }

    #[test]
    fn modifiers_stuck_copies() {
        let d = Fake::new();
        d.mods_held_polls.set(10_000);
        assert_eq!(deliver(&d, "x", Plan::Type, Some(42)), Outcome::Copied(CopyWhy::ModifiersHeld));
        assert!(d.sent.borrow().is_empty());
    }

    #[test]
    fn paste_restores_previous_text() {
        let d = Fake::new();
        assert_eq!(deliver(&d, "long text", Plan::Paste, Some(42)), Outcome::Pasted);
        assert_eq!(*d.sent.borrow(), ctrl_v_strokes());
        assert_eq!(d.clip_text().as_deref(), Some("before"));
    }

    #[test]
    fn paste_does_not_restore_over_a_newer_copy() {
        let d = Fake::new();
        d.bump_seq_on_sleep.set(true);
        assert_eq!(deliver(&d, "dictated", Plan::Paste, Some(42)), Outcome::Pasted);
        assert_eq!(d.clip_text().as_deref(), Some("dictated"));
    }

    #[test]
    fn paste_clears_when_clipboard_was_empty() {
        let d = Fake::new();
        *d.clip.borrow_mut() = ClipSnapshot::default();
        assert_eq!(deliver(&d, "t", Plan::Paste, Some(42)), Outcome::Pasted);
        assert_eq!(d.clip_text(), None);
    }

    #[test]
    fn paste_types_instead_of_destroying_an_image() {
        let d = Fake::new();
        *d.clip.borrow_mut() = ClipSnapshot { text: None, other_formats: true };
        assert_eq!(deliver(&d, "ab", Plan::Paste, Some(42)), Outcome::Typed);
        assert!(d.clip.borrow().other_formats, "image left alone");
    }

    #[test]
    fn paste_blocked_leaves_text_for_manual_paste() {
        let d = Fake::new();
        d.accept.set(Some(0));
        assert_eq!(deliver(&d, "t", Plan::Paste, Some(42)), Outcome::Copied(CopyWhy::InputBlocked));
        assert_eq!(d.clip_text().as_deref(), Some("t"));
    }

    #[test]
    fn copy_only_and_show_in_app() {
        let d = Fake::new();
        assert_eq!(deliver(&d, "t", Plan::CopyOnly(CopyWhy::Timeout), Some(42)), Outcome::Copied(CopyWhy::Timeout));
        assert!(d.sent.borrow().is_empty());
        let d = Fake::new();
        assert_eq!(deliver(&d, "t", Plan::ShowInApp, Some(1)), Outcome::ShownInApp);
        assert!(d.sent.borrow().is_empty());
        assert_eq!(d.clip_text().as_deref(), Some("before"));
    }
}
