//! Shortcut names, the parsed binding, and the filter the keyboard hook runs on every key.
//!
//! Everything here is pure so it can be unit-tested without a keyboard hook.

/// Modifier keys held at the moment a key event arrives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mods {
    pub ctrl: bool,
    pub shift: bool,
    pub alt: bool,
    pub win: bool,
}

/// A parsed shortcut: one main key plus the modifiers that must be held with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    /// Windows virtual-key code of the main key.
    pub vk: u16,
    /// Required modifiers (only Ctrl and Shift can be set; see `parse_binding`).
    pub mods: Mods,
    /// The main key is itself a modifier (Right Ctrl, Right Alt): it fires whatever else is held.
    pub modifier_key: bool,
}

struct Named {
    name: &'static str,
    vk: u16,
    modifier_key: bool,
    combo_only: bool,
}

const NAMED: &[Named] = &[
    Named { name: "RightCtrl", vk: 0xA3, modifier_key: true, combo_only: false },
    Named { name: "RightAlt", vk: 0xA5, modifier_key: true, combo_only: false },
    Named { name: "CapsLock", vk: 0x14, modifier_key: false, combo_only: false },
    Named { name: "ScrollLock", vk: 0x91, modifier_key: false, combo_only: false },
    Named { name: "Pause", vk: 0x13, modifier_key: false, combo_only: false },
    Named { name: "Insert", vk: 0x2D, modifier_key: false, combo_only: false },
    // A bare Space would swallow every space typed; it is only allowed with modifiers.
    Named { name: "Space", vk: 0x20, modifier_key: false, combo_only: true },
];

const VK_F1: u16 = 0x70;

/// Every main-key name the settings accept, in display order.
pub fn allowed_key_names() -> Vec<String> {
    let mut out: Vec<String> = NAMED.iter().map(|n| n.name.to_string()).collect();
    out.extend((1..=24).map(|n| format!("F{n}")));
    out
}

fn lookup_main(name: &str) -> Option<(String, u16, bool, bool)> {
    if let Some(n) = NAMED.iter().find(|n| n.name.eq_ignore_ascii_case(name)) {
        return Some((n.name.to_string(), n.vk, n.modifier_key, n.combo_only));
    }
    let rest = name.strip_prefix('F').or_else(|| name.strip_prefix('f'))?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) || rest.starts_with('0') {
        return None;
    }
    let n: u16 = rest.parse().ok()?;
    if (1..=24).contains(&n) {
        Some((format!("F{n}"), VK_F1 + n - 1, false, false))
    } else {
        None
    }
}

/// Parse a shortcut such as `RightCtrl`, `F9` or `Ctrl+Shift+Space` (case-insensitive).
///
/// Alt and Win are refused as combo modifiers: when the main key is swallowed, the app under
/// the cursor sees a lone Alt or Win press and opens its menu bar or the Start menu.
pub fn parse_binding(text: &str) -> Result<Binding, String> {
    let parts: Vec<&str> = text.split('+').map(str::trim).collect();
    if parts.iter().any(|p| p.is_empty()) {
        return Err(format!("'{text}' is not a valid shortcut."));
    }
    let (main, modifiers) = parts.split_last().ok_or_else(|| "Shortcut is empty.".to_string())?;
    let mut mods = Mods::default();
    for m in modifiers {
        let slot = match m.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => &mut mods.ctrl,
            "shift" => &mut mods.shift,
            "alt" | "win" | "meta" | "super" => {
                return Err(format!("{m} cannot be part of a shortcut; use Ctrl and/or Shift."))
            }
            _ => return Err(format!("'{m}' is not a modifier; use Ctrl and/or Shift.")),
        };
        if *slot {
            return Err(format!("'{m}' appears twice in '{text}'."));
        }
        *slot = true;
    }
    let (_, vk, modifier_key, combo_only) =
        lookup_main(main).ok_or_else(|| format!("'{main}' is not an allowed key."))?;
    let has_mods = mods != Mods::default();
    if modifier_key && has_mods {
        return Err(format!("{main} is used on its own, without other modifiers."));
    }
    if combo_only && !has_mods {
        return Err(format!("{main} needs Ctrl and/or Shift with it."));
    }
    Ok(Binding { vk, mods, modifier_key })
}

/// Canonical name for a shortcut string (`ctrl+shift+space` becomes `Ctrl+Shift+Space`).
pub fn canonical_name(text: &str) -> Result<String, String> {
    let b = parse_binding(text)?;
    let main = text.rsplit('+').next().unwrap_or_default().trim();
    let (name, ..) = lookup_main(main).ok_or_else(|| format!("'{main}' is not an allowed key."))?;
    let mut out = String::new();
    if b.mods.ctrl {
        out.push_str("Ctrl+");
    }
    if b.mods.shift {
        out.push_str("Shift+");
    }
    out.push_str(&name);
    Ok(out)
}

/// Readable label for the UI ("RightCtrl" -> "Right Ctrl").
pub fn display_label(canonical: &str) -> String {
    canonical
        .split('+')
        .map(|p| match p {
            "RightCtrl" => "Right Ctrl".to_string(),
            "RightAlt" => "Right Alt".to_string(),
            "CapsLock" => "Caps Lock".to_string(),
            "ScrollLock" => "Scroll Lock".to_string(),
            other => other.to_string(),
        })
        .collect::<Vec<_>>()
        .join(" + ")
}

impl Binding {
    /// Pack into a u64 so the hook thread can read it from an atomic (0 means "no binding").
    pub fn pack(self) -> u64 {
        let m = (self.mods.ctrl as u64)
            | (self.mods.shift as u64) << 1
            | (self.mods.alt as u64) << 2
            | (self.mods.win as u64) << 3;
        (1u64 << 63) | (self.modifier_key as u64) << 20 | m << 16 | self.vk as u64
    }

    pub fn unpack(v: u64) -> Option<Binding> {
        if v >> 63 == 0 {
            return None;
        }
        let m = (v >> 16) & 0xF;
        Some(Binding {
            vk: (v & 0xFFFF) as u16,
            mods: Mods { ctrl: m & 1 != 0, shift: m & 2 != 0, alt: m & 4 != 0, win: m & 8 != 0 },
            modifier_key: (v >> 20) & 1 != 0,
        })
    }

    fn mods_match(&self, held: Mods) -> bool {
        self.modifier_key || held == self.mods
    }
}

/// Edge reported to the session worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyEdge {
    Down,
    Up,
}

/// What the hook does with one key event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilterOut {
    /// Return non-zero from the hook so the focused app never sees the key.
    pub swallow: bool,
    /// Edge to post to the worker, if any. Auto-repeat downs produce none.
    pub emit: Option<KeyEdge>,
}

const PASS: FilterOut = FilterOut { swallow: false, emit: None };

/// Per-hook-thread state: which key we swallowed on the way down, so its up is swallowed too
/// even if the modifiers were released first or the binding changed in between.
#[derive(Debug, Default)]
pub struct HookFilter {
    down_vk: Option<u16>,
}

impl HookFilter {
    /// `held` is only called when the event is for the bound key (it reads key state).
    pub fn on_key(
        &mut self,
        binding: Option<Binding>,
        vk: u16,
        is_down: bool,
        injected: bool,
        held: impl FnOnce() -> Mods,
    ) -> FilterOut {
        if injected {
            // Our own SendInput (and other tools' injections) must never trigger a session.
            return PASS;
        }
        if is_down {
            if self.down_vk == Some(vk) {
                return FilterOut { swallow: true, emit: None }; // auto-repeat
            }
            match binding {
                Some(b) if b.vk == vk && self.down_vk.is_none() && b.mods_match(held()) => {
                    self.down_vk = Some(vk);
                    FilterOut { swallow: true, emit: Some(KeyEdge::Down) }
                }
                _ => PASS,
            }
        } else if self.down_vk == Some(vk) {
            self.down_vk = None;
            FilterOut { swallow: true, emit: Some(KeyEdge::Up) }
        } else {
            PASS
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_allowed_single_keys() {
        assert_eq!(parse_binding("RightCtrl").unwrap().vk, 0xA3);
        assert!(parse_binding("RightCtrl").unwrap().modifier_key);
        assert_eq!(parse_binding("rightalt").unwrap().vk, 0xA5);
        assert_eq!(parse_binding("F1").unwrap().vk, 0x70);
        assert_eq!(parse_binding("f9").unwrap().vk, 0x78);
        assert_eq!(parse_binding("F24").unwrap().vk, 0x87);
        assert_eq!(parse_binding("CapsLock").unwrap().vk, 0x14);
        assert_eq!(parse_binding("ScrollLock").unwrap().vk, 0x91);
        assert_eq!(parse_binding("Pause").unwrap().vk, 0x13);
        assert_eq!(parse_binding("Insert").unwrap().vk, 0x2D);
    }

    #[test]
    fn rejects_keys_outside_allowlist() {
        for bad in ["", "A", "F0", "F25", "F09", "Fx", "Enter", "LeftCtrl", "Space", "+", "Ctrl+", "Escape"] {
            assert!(parse_binding(bad).is_err(), "{bad} should be rejected");
        }
    }

    #[test]
    fn parses_combos_with_ctrl_and_shift_only() {
        let b = parse_binding("Ctrl+Shift+Space").unwrap();
        assert_eq!(b.vk, 0x20);
        assert_eq!(b.mods, Mods { ctrl: true, shift: true, alt: false, win: false });
        assert!(!b.modifier_key);
        assert!(parse_binding("shift + f9").is_ok());
        assert!(parse_binding("Alt+Space").is_err());
        assert!(parse_binding("Win+F9").is_err());
        assert!(parse_binding("Ctrl+Ctrl+F9").is_err());
        assert!(parse_binding("Ctrl+RightCtrl").is_err());
        assert!(parse_binding("Ctrl+X").is_err());
    }

    #[test]
    fn canonical_names() {
        assert_eq!(canonical_name("ctrl+shift+space").unwrap(), "Ctrl+Shift+Space");
        assert_eq!(canonical_name("Shift+Ctrl+f9").unwrap(), "Ctrl+Shift+F9");
        assert_eq!(canonical_name("rightctrl").unwrap(), "RightCtrl");
        assert_eq!(display_label("Ctrl+Shift+Space"), "Ctrl + Shift + Space");
        assert_eq!(display_label("RightCtrl"), "Right Ctrl");
    }

    #[test]
    fn allowlist_round_trips() {
        for name in allowed_key_names() {
            if name == "Space" {
                assert!(parse_binding(&name).is_err());
                assert!(parse_binding(&format!("Ctrl+{name}")).is_ok());
            } else {
                assert_eq!(canonical_name(&name).unwrap(), name);
            }
        }
    }

    #[test]
    fn pack_round_trip() {
        for s in ["RightCtrl", "F9", "Ctrl+Shift+Space", "Shift+Insert"] {
            let b = parse_binding(s).unwrap();
            assert_eq!(Binding::unpack(b.pack()), Some(b));
        }
        assert_eq!(Binding::unpack(0), None);
    }

    fn none() -> Mods {
        Mods::default()
    }

    #[test]
    fn filter_swallows_down_repeat_up_and_emits_edges_once() {
        let b = Some(parse_binding("RightCtrl").unwrap());
        let mut f = HookFilter::default();
        assert_eq!(f.on_key(b, 0xA3, true, false, none), FilterOut { swallow: true, emit: Some(KeyEdge::Down) });
        assert_eq!(f.on_key(b, 0xA3, true, false, none), FilterOut { swallow: true, emit: None });
        assert_eq!(f.on_key(b, 0xA3, true, false, none), FilterOut { swallow: true, emit: None });
        assert_eq!(f.on_key(b, 0xA3, false, false, none), FilterOut { swallow: true, emit: Some(KeyEdge::Up) });
        // An unrelated key passes through untouched.
        assert_eq!(f.on_key(b, 0x41, true, false, none), PASS);
        // A stray up for the bound key we never saw go down is not ours.
        assert_eq!(f.on_key(b, 0xA3, false, false, none), PASS);
    }

    #[test]
    fn filter_ignores_injected_events() {
        let b = Some(parse_binding("F9").unwrap());
        let mut f = HookFilter::default();
        assert_eq!(f.on_key(b, 0x78, true, true, none), PASS);
        assert_eq!(f.on_key(b, 0x78, false, true, none), PASS);
    }

    #[test]
    fn filter_requires_exact_modifiers_for_plain_keys() {
        let b = Some(parse_binding("Ctrl+Shift+Space").unwrap());
        let mut f = HookFilter::default();
        let ctrl_only = || Mods { ctrl: true, ..Mods::default() };
        let ctrl_shift = || Mods { ctrl: true, shift: true, ..Mods::default() };
        let ctrl_shift_alt = || Mods { ctrl: true, shift: true, alt: true, win: false };
        // Plain Space and Ctrl+Space type normally.
        assert_eq!(f.on_key(b, 0x20, true, false, none), PASS);
        assert_eq!(f.on_key(b, 0x20, false, false, none), PASS);
        assert_eq!(f.on_key(b, 0x20, true, false, ctrl_only), PASS);
        assert_eq!(f.on_key(b, 0x20, false, false, none), PASS);
        assert_eq!(f.on_key(b, 0x20, true, false, ctrl_shift_alt), PASS);
        assert_eq!(f.on_key(b, 0x20, false, false, none), PASS);
        // The real combo fires, and its up is swallowed even after the modifiers came up first.
        assert_eq!(f.on_key(b, 0x20, true, false, ctrl_shift).emit, Some(KeyEdge::Down));
        assert_eq!(f.on_key(b, 0x20, false, false, none), FilterOut { swallow: true, emit: Some(KeyEdge::Up) });

        // F9 alone does not fire while Shift is held (Shift+F9 stays with the app).
        let f9 = Some(parse_binding("F9").unwrap());
        let shift = || Mods { shift: true, ..Mods::default() };
        assert_eq!(f.on_key(f9, 0x78, true, false, shift), PASS);
    }

    #[test]
    fn modifier_key_binding_ignores_other_modifiers() {
        let b = Some(parse_binding("RightAlt").unwrap());
        let mut f = HookFilter::default();
        // AltGr reports a held Ctrl; it must still fire.
        let ctrl = || Mods { ctrl: true, alt: true, ..Mods::default() };
        assert_eq!(f.on_key(b, 0xA5, true, false, ctrl).emit, Some(KeyEdge::Down));
    }

    #[test]
    fn filter_finishes_press_after_binding_change_or_disable() {
        let b = Some(parse_binding("F9").unwrap());
        let mut f = HookFilter::default();
        assert_eq!(f.on_key(b, 0x78, true, false, none).emit, Some(KeyEdge::Down));
        // Binding switched off mid-press: the up is still swallowed and reported.
        assert_eq!(f.on_key(None, 0x78, false, false, none), FilterOut { swallow: true, emit: Some(KeyEdge::Up) });
        assert_eq!(f.on_key(None, 0x78, true, false, none), PASS);
    }
}
