"""OS-specific pieces: hiding the overlay from screen capture, staying on top, global hotkey.

Windows is the supported platform. macOS paths are best effort (untested).
"""
from __future__ import annotations

import logging
import sys
import threading
from typing import Callable, Optional

log = logging.getLogger(__name__)

IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"

if IS_WIN:
    import ctypes
    from ctypes import wintypes

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    _user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    _user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    _user32.SetWindowPos.restype = wintypes.BOOL
    _user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_uint, ctypes.c_uint]
    _user32.RegisterHotKey.restype = wintypes.BOOL
    _user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, ctypes.c_uint, ctypes.c_uint]
    _user32.GetMessageW.restype = ctypes.c_int
    _user32.PostThreadMessageW.argtypes = [wintypes.DWORD, ctypes.c_uint, wintypes.WPARAM, wintypes.LPARAM]

    WDA_EXCLUDEFROMCAPTURE = 0x11
    HWND_TOPMOST = wintypes.HWND(-1)
    SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE = 0x1, 0x2, 0x10
    WM_HOTKEY, WM_QUIT = 0x0312, 0x0012
    MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN, MOD_NOREPEAT = 0x1, 0x2, 0x4, 0x8, 0x4000


def exclude_from_capture(widget) -> bool:
    """Make a top-level window invisible to screen capture (but not to the user).

    This is what lets us keep capturing the screen while our overlay covers it.
    """
    if IS_WIN:
        ok = bool(_user32.SetWindowDisplayAffinity(int(widget.winId()), WDA_EXCLUDEFROMCAPTURE))
        if not ok:
            log.warning("SetWindowDisplayAffinity failed (error %d); needs Windows 10 2004 or later",
                        ctypes.get_last_error())
        return ok
    if IS_MAC:
        try:
            import objc  # type: ignore

            view = objc.objc_object(c_void_p=int(widget.winId()))
            view.window().setSharingType_(0)  # NSWindowSharingNone
            return True
        except Exception as e:  # noqa: BLE001
            log.warning("could not exclude overlay from capture: %s", e)
            return False
    return False


def raise_topmost(widget) -> None:
    """Put the overlay back above other always-on-top windows, without activating it."""
    if IS_WIN:
        _user32.SetWindowPos(int(widget.winId()), HWND_TOPMOST, 0, 0, 0, 0,
                             SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)


# --------------------------------------------------------------------------- hotkey

_VK_NAMES = {
    "space": 0x20, "tab": 0x09, "esc": 0x1B, "escape": 0x1B, "return": 0x0D, "enter": 0x0D,
    "backspace": 0x08, "ins": 0x2D, "insert": 0x2D, "del": 0x2E, "delete": 0x2E, "home": 0x24,
    "end": 0x23, "pgup": 0x21, "pageup": 0x21, "pgdown": 0x22, "pagedown": 0x22, "pause": 0x13,
    "scrolllock": 0x91, "print": 0x2C, "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "`": 0xC0, "-": 0xBD, "=": 0xBB, "[": 0xDB, "]": 0xDD, "\\": 0xDC, ";": 0xBA, "'": 0xDE,
    ",": 0xBC, ".": 0xBE, "/": 0xBF,
}
_PYNPUT_NAMES = {"esc": "esc", "escape": "esc", "return": "enter", "pgup": "page_up", "pageup": "page_up",
                 "pgdown": "page_down", "pagedown": "page_down", "del": "delete", "ins": "insert",
                 "scrolllock": "scroll_lock", "print": "print_screen"}


def _split(text: str) -> tuple[list[str], str]:
    parts = [p.strip() for p in text.replace(" ", "").split("+")]
    if text.endswith("++"):  # "Ctrl++"
        parts = parts[:-2] + ["+"]
    parts = [p for p in parts if p]
    if not parts:
        raise ValueError("empty hotkey")
    return [p.lower() for p in parts[:-1]], parts[-1]


def parse_hotkey_win(text: str) -> tuple[int, int]:
    mods_s, key = _split(text)
    mods = 0
    for m in mods_s:
        if m in ("ctrl", "control"):
            mods |= MOD_CONTROL
        elif m == "alt":
            mods |= MOD_ALT
        elif m == "shift":
            mods |= MOD_SHIFT
        elif m in ("meta", "win", "super", "cmd"):
            mods |= MOD_WIN
        else:
            raise ValueError(f"unknown modifier {m!r}")
    k = key.lower()
    if len(key) == 1 and key.isalnum():
        vk = ord(key.upper())
    elif k.startswith("f") and k[1:].isdigit() and 1 <= int(k[1:]) <= 24:
        vk = 0x70 + int(k[1:]) - 1
    elif k in _VK_NAMES:
        vk = _VK_NAMES[k]
    else:
        raise ValueError(f"unsupported key {key!r}")
    return mods, vk


def parse_hotkey_pynput(text: str) -> str:
    mods_s, key = _split(text)
    names = {"ctrl": "<ctrl>", "control": "<ctrl>", "alt": "<alt>", "shift": "<shift>",
             "meta": "<cmd>", "cmd": "<cmd>", "win": "<cmd>", "super": "<cmd>"}
    out = [names[m] for m in mods_s]
    k = key.lower()
    if len(key) == 1:
        out.append(k)
    else:
        out.append(f"<{_PYNPUT_NAMES.get(k, k)}>")
    return "+".join(out)


class HotkeyListener:
    """Calls `callback` (from a background thread) whenever the global hotkey is pressed."""

    def __init__(self, callback: Callable[[], None]):
        self.callback = callback
        self._thread: Optional[threading.Thread] = None
        self._tid = 0
        self._pynput = None

    def start(self, combo: str) -> Optional[str]:
        """Register `combo` (e.g. "Ctrl+Alt+T"). Returns an error message, or None on success."""
        self.stop()
        if IS_WIN:
            return self._start_win(combo)
        try:
            from pynput import keyboard  # type: ignore
        except ImportError:
            return "需要安裝 pynput 才能使用全域快捷鍵"
        try:
            self._pynput = keyboard.GlobalHotKeys({parse_hotkey_pynput(combo): self.callback})
            self._pynput.start()
        except Exception as e:  # noqa: BLE001
            return f"無法註冊快捷鍵 {combo}：{e}"
        return None

    def _start_win(self, combo: str) -> Optional[str]:
        try:
            mods, vk = parse_hotkey_win(combo)
        except ValueError as e:
            return f"無法辨識快捷鍵 {combo}（{e}）"
        result: dict = {}
        ready = threading.Event()

        def run() -> None:
            self._tid = _kernel32.GetCurrentThreadId()
            ok = _user32.RegisterHotKey(None, 1, mods | MOD_NOREPEAT, vk)
            result["ok"] = bool(ok)
            ready.set()
            if not ok:
                return
            msg = wintypes.MSG()
            while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY:
                    try:
                        self.callback()
                    except Exception:  # noqa: BLE001
                        log.exception("hotkey callback failed")
            _user32.UnregisterHotKey(None, 1)

        self._thread = threading.Thread(target=run, name="hotkey", daemon=True)
        self._thread.start()
        ready.wait(2.0)
        if not result.get("ok"):
            self._thread = None
            return f"快捷鍵 {combo} 無法註冊，可能已被其他程式使用"
        return None

    def stop(self) -> None:
        if self._thread is not None and self._tid:
            _user32.PostThreadMessageW(self._tid, WM_QUIT, 0, 0)
            self._thread.join(1.0)
        self._thread = None
        self._tid = 0
        if self._pynput is not None:
            try:
                self._pynput.stop()
            except Exception:  # noqa: BLE001
                pass
            self._pynput = None
