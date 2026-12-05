//! Windows side: the low-level keyboard hook thread, `Desktop` over Win32, overlay window
//! styles. Nothing in here makes decisions; see `keys`, `machine` and `insert`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::thread::JoinHandle;
use std::time::Duration;

use windows::core::PCWSTR;
use windows::Win32::Foundation::{GlobalFree, HANDLE, HGLOBAL, HINSTANCE, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::System::DataExchange::{
    CloseClipboard, CountClipboardFormats, EmptyClipboard, GetClipboardData, GetClipboardSequenceNumber,
    IsClipboardFormatAvailable, OpenClipboard, SetClipboardData,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalSize, GlobalUnlock, GMEM_MOVEABLE};
use windows::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, MapVirtualKeyW, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYBD_EVENT_FLAGS,
    KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, MAPVK_VK_TO_VSC, VIRTUAL_KEY,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, GetForegroundWindow, GetMessageW, GetWindowLongPtrW, GetWindowThreadProcessId, PeekMessageW,
    PostThreadMessageW, SetWindowLongPtrW, SetWindowPos, SetWindowsHookExW, ShowWindow, UnhookWindowsHookEx,
    GWL_EXSTYLE, HC_ACTION, HWND_TOPMOST, KBDLLHOOKSTRUCT, LLKHF_INJECTED, MSG, PM_NOREMOVE, SWP_FRAMECHANGED,
    SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SWP_SHOWWINDOW, SW_HIDE, SW_SHOWNOACTIVATE,
    WH_KEYBOARD_LL, WM_KEYDOWN, WM_KEYUP, WM_QUIT, WM_SYSKEYDOWN, WM_SYSKEYUP, WS_EX_APPWINDOW, WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
};

use super::insert::{ClipSnapshot, Desktop, Stroke, WinId};
use super::keys::{Binding, HookFilter, Mods};
use super::WorkerMsg;

/// Current binding, packed (`Binding::pack`); 0 while paused or disabled.
pub static BINDING: AtomicU64 = AtomicU64::new(0);

/// Marks events we inject so they are recognisable in traces.
const KELVRA_EXTRA_INFO: usize = 0x4B56_5054; // "KVPT"

const CF_UNICODETEXT: u32 = 13;

struct HookCtx {
    filter: HookFilter,
    tx: Sender<WorkerMsg>,
}

thread_local! {
    // The hook procedure runs on the thread that installed it, so this needs no lock.
    static HOOK_CTX: RefCell<Option<HookCtx>> = const { RefCell::new(None) };
}

fn key_down(vk: u16) -> bool {
    // High bit set = currently down.
    let state = unsafe { GetAsyncKeyState(vk as i32) };
    state < 0
}

fn held_mods() -> Mods {
    // For keys other than the one being delivered, async state is already current inside a
    // low-level hook, so modifiers pressed earlier read correctly.
    Mods {
        ctrl: key_down(0x11),
        shift: key_down(0x10),
        alt: key_down(0x12),
        win: key_down(0x5B) || key_down(0x5C),
    }
}

unsafe extern "system" fn ll_keyboard_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code == HC_ACTION as i32 && lparam.0 != 0 {
        let kb = &*(lparam.0 as *const KBDLLHOOKSTRUCT);
        let msg = wparam.0 as u32;
        let is_down = msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN;
        let is_up = msg == WM_KEYUP || msg == WM_SYSKEYUP;
        if is_down || is_up {
            let injected = kb.flags.0 & LLKHF_INJECTED.0 != 0;
            let vk = kb.vkCode as u16;
            let binding = Binding::unpack(BINDING.load(Ordering::Relaxed));
            let swallow = HOOK_CTX.with(|cell| {
                let Ok(mut guard) = cell.try_borrow_mut() else { return false };
                let Some(ctx) = guard.as_mut() else { return false };
                let out = ctx.filter.on_key(binding, vk, is_down, injected, held_mods);
                if let Some(edge) = out.emit {
                    // Never blocks: unbounded channel.
                    let _ = ctx.tx.send(WorkerMsg::Key(edge));
                }
                out.swallow
            });
            if swallow {
                return LRESULT(1);
            }
        }
    }
    CallNextHookEx(None, code, wparam, lparam)
}

/// A running hook thread. Dropping it without `stop` leaves the hook installed until exit.
pub struct HookThread {
    thread_id: u32,
    join: Option<JoinHandle<()>>,
}

/// Install `WH_KEYBOARD_LL` on a dedicated thread with its own message loop.
pub fn start_hook(tx: Sender<WorkerMsg>) -> Result<HookThread, String> {
    let (ready_tx, ready_rx) = mpsc::channel::<Result<u32, String>>();
    let join = std::thread::Builder::new()
        .name("kelvra-ptt-hook".into())
        .spawn(move || unsafe {
            let tid = GetCurrentThreadId();
            let mut msg = MSG::default();
            // Create the message queue before anyone can post WM_QUIT to it.
            let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);
            HOOK_CTX.with(|c| *c.borrow_mut() = Some(HookCtx { filter: HookFilter::default(), tx }));
            let module = GetModuleHandleW(PCWSTR::null()).ok().map(|m| HINSTANCE(m.0));
            let hook = match SetWindowsHookExW(WH_KEYBOARD_LL, Some(ll_keyboard_proc), module, 0) {
                Ok(h) => h,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("Keyboard hook could not be installed: {e}")));
                    return;
                }
            };
            let _ = ready_tx.send(Ok(tid));
            loop {
                let r = GetMessageW(&mut msg, None, 0, 0);
                if r.0 <= 0 {
                    break; // WM_QUIT (0) or error (-1)
                }
            }
            let _ = UnhookWindowsHookEx(hook);
            HOOK_CTX.with(|c| *c.borrow_mut() = None);
        })
        .map_err(|e| format!("Could not start the keyboard hook thread: {e}"))?;
    match ready_rx.recv_timeout(Duration::from_secs(5)) {
        Ok(Ok(thread_id)) => Ok(HookThread { thread_id, join: Some(join) }),
        Ok(Err(e)) => {
            let _ = join.join();
            Err(e)
        }
        Err(_) => Err("Keyboard hook thread did not report back.".into()),
    }
}

impl HookThread {
    pub fn stop(mut self) {
        unsafe {
            let _ = PostThreadMessageW(self.thread_id, WM_QUIT, WPARAM(0), LPARAM(0));
        }
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn hwnd(id: WinId) -> HWND {
    HWND(id as *mut core::ffi::c_void)
}

pub fn foreground_window() -> Option<WinId> {
    let h = unsafe { GetForegroundWindow() };
    if h.0.is_null() {
        None
    } else {
        Some(h.0 as WinId)
    }
}

pub fn is_own_window(id: WinId) -> bool {
    let mut pid = 0u32;
    unsafe {
        GetWindowThreadProcessId(hwnd(id), Some(&mut pid));
        pid != 0 && pid == GetCurrentProcessId()
    }
}

/// Make the overlay a non-activating tool window: never takes focus, not in Alt+Tab.
pub fn make_overlay_noactivate(id: WinId) -> Result<(), String> {
    unsafe {
        let h = hwnd(id);
        let ex = GetWindowLongPtrW(h, GWL_EXSTYLE);
        let new = (ex | (WS_EX_NOACTIVATE.0 | WS_EX_TOOLWINDOW.0 | WS_EX_TOPMOST.0) as isize)
            & !(WS_EX_APPWINDOW.0 as isize);
        SetWindowLongPtrW(h, GWL_EXSTYLE, new);
        SetWindowPos(h, None, 0, 0, 0, 0, SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE)
            .map_err(|e| e.to_string())?;
        let check = GetWindowLongPtrW(h, GWL_EXSTYLE);
        if check & WS_EX_NOACTIVATE.0 as isize == 0 {
            return Err("WS_EX_NOACTIVATE did not stick".into());
        }
    }
    Ok(())
}

/// Show without activating (Tauri's `show()` activates the window).
pub fn show_noactivate(id: WinId) {
    unsafe {
        let h = hwnd(id);
        let _ = ShowWindow(h, SW_SHOWNOACTIVATE);
        let _ = SetWindowPos(h, Some(HWND_TOPMOST), 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW);
    }
}

pub fn hide(id: WinId) {
    unsafe {
        let _ = ShowWindow(hwnd(id), SW_HIDE);
    }
}

/// `Desktop` over Win32. `clip_owner` is one of our windows, used as clipboard owner.
pub struct WinDesktop {
    pub clip_owner: Option<WinId>,
}

struct ClipboardGuard;

impl ClipboardGuard {
    fn open(owner: Option<WinId>) -> Result<Self, String> {
        let mut last = String::new();
        for _ in 0..10 {
            match unsafe { OpenClipboard(owner.map(hwnd)) } {
                Ok(()) => return Ok(ClipboardGuard),
                Err(e) => last = e.to_string(),
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        Err(format!("clipboard is busy ({last})"))
    }
}

impl Drop for ClipboardGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseClipboard();
        }
    }
}

fn to_input(s: Stroke) -> INPUT {
    let (vk, scan, mut flags) = match s {
        Stroke::Unicode { unit, .. } => (0u16, unit, KEYEVENTF_UNICODE),
        Stroke::Vk { vk, .. } => {
            let scan = unsafe { MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC) } as u16;
            (vk, scan, KEYBD_EVENT_FLAGS(0))
        }
    };
    let up = match s {
        Stroke::Unicode { up, .. } | Stroke::Vk { up, .. } => up,
    };
    if up {
        flags |= KEYEVENTF_KEYUP;
    }
    // Only Enter, Tab, Ctrl and V are sent as virtual keys; none needs KEYEVENTF_EXTENDEDKEY.
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT { wVk: VIRTUAL_KEY(vk), wScan: scan, dwFlags: flags, time: 0, dwExtraInfo: KELVRA_EXTRA_INFO },
        },
    }
}

impl Desktop for WinDesktop {
    fn foreground(&self) -> Option<WinId> {
        foreground_window()
    }

    fn modifiers_held(&self) -> bool {
        let m = held_mods();
        m.ctrl || m.shift || m.alt || m.win
    }

    fn send(&self, strokes: &[Stroke]) -> usize {
        if strokes.is_empty() {
            return 0;
        }
        let inputs: Vec<INPUT> = strokes.iter().copied().map(to_input).collect();
        unsafe { SendInput(&inputs, std::mem::size_of::<INPUT>() as i32) as usize }
    }

    fn clipboard_snapshot(&self) -> Result<ClipSnapshot, String> {
        let _g = ClipboardGuard::open(self.clip_owner)?;
        unsafe {
            let formats = CountClipboardFormats();
            if IsClipboardFormatAvailable(CF_UNICODETEXT).is_err() {
                return Ok(ClipSnapshot { text: None, other_formats: formats > 0 });
            }
            let h = GetClipboardData(CF_UNICODETEXT).map_err(|e| e.to_string())?;
            let hg = HGLOBAL(h.0);
            let ptr = GlobalLock(hg) as *const u16;
            if ptr.is_null() {
                return Err("clipboard text could not be read".into());
            }
            let max_units = GlobalSize(hg) / 2;
            let mut len = 0usize;
            while len < max_units && *ptr.add(len) != 0 {
                len += 1;
            }
            let text = String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len));
            let _ = GlobalUnlock(hg);
            // Text plus other formats (rich text, HTML) is restored as plain text only.
            Ok(ClipSnapshot { text: Some(text), other_formats: formats > 1 })
        }
    }

    fn set_clipboard_text(&self, text: &str) -> Result<(), String> {
        let mut units: Vec<u16> = text.encode_utf16().collect();
        units.push(0);
        let _g = ClipboardGuard::open(self.clip_owner)?;
        unsafe {
            EmptyClipboard().map_err(|e| e.to_string())?;
            let bytes = units.len() * 2;
            let hg = GlobalAlloc(GMEM_MOVEABLE, bytes).map_err(|e| e.to_string())?;
            let ptr = GlobalLock(hg) as *mut u16;
            if ptr.is_null() {
                let _ = GlobalFree(Some(hg));
                return Err("could not lock clipboard memory".into());
            }
            std::ptr::copy_nonoverlapping(units.as_ptr(), ptr, units.len());
            let _ = GlobalUnlock(hg);
            if let Err(e) = SetClipboardData(CF_UNICODETEXT, Some(HANDLE(hg.0))) {
                let _ = GlobalFree(Some(hg));
                return Err(e.to_string());
            }
            // The system owns the memory now.
        }
        Ok(())
    }

    fn clear_clipboard(&self) -> Result<(), String> {
        let _g = ClipboardGuard::open(self.clip_owner)?;
        unsafe { EmptyClipboard().map_err(|e| e.to_string()) }
    }

    fn clipboard_seq(&self) -> u32 {
        unsafe { GetClipboardSequenceNumber() }
    }

    fn sleep(&self, d: Duration) {
        std::thread::sleep(d);
    }
}
