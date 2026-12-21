"""Find, pick and follow one top-level window, for translating a single window (Windows only).

Coordinates are absolute physical pixels: the same "capture units" mss uses on
Windows (Qt makes the process per-monitor DPI aware).

Other windows can sit on top of the one we translate. `window_state` reports
those parts as covered, so the worker does not read them and the overlay does
not paint over them. Popups that belong to the window itself (menus, dropdowns,
tooltips) are not counted as covering it.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Optional

from .datatypes import Rect

SUPPORTED = sys.platform == "win32"


@dataclass(frozen=True)
class WindowTarget:
    hwnd: int
    title: str = ""
    screens: tuple = ()      # monitor rects, to know which parts of the window are on screen


@dataclass
class WindowState:
    client: Rect                                   # client area
    covered: list[Rect] = field(default_factory=list)  # parts of the client area hidden by other windows
    hidden: bool = False                           # minimized, cloaked (other virtual desktop) or invisible


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    frame: Rect              # visible frame, without the invisible resize border


def intersect(a: Rect, b: Rect) -> Optional[Rect]:
    r = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return r if r[0] < r[2] and r[1] < r[3] else None


if SUPPORTED:
    import ctypes
    from ctypes import wintypes

    _u = ctypes.WinDLL("user32", use_last_error=True)
    _dwm = ctypes.WinDLL("dwmapi")
    H = wintypes.HWND
    for _name, _args, _res in [
        ("GetTopWindow", [H], H),
        ("GetWindow", [H, ctypes.c_uint], H),
        ("GetAncestor", [H, ctypes.c_uint], H),
        ("IsWindow", [H], wintypes.BOOL),
        ("IsWindowVisible", [H], wintypes.BOOL),
        ("IsIconic", [H], wintypes.BOOL),
        ("GetWindowLongW", [H, ctypes.c_int], ctypes.c_long),
        ("GetWindowRect", [H, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
        ("GetClientRect", [H, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
        ("ClientToScreen", [H, ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
        ("GetWindowThreadProcessId", [H, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
        ("GetWindowTextLengthW", [H], ctypes.c_int),
        ("GetWindowTextW", [H, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
        ("GetClassNameW", [H, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
        ("GetCursorPos", [ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
    ]:
        _f = getattr(_u, _name)
        _f.argtypes, _f.restype = _args, _res
    _dwm.DwmGetWindowAttribute.argtypes = [H, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    _dwm.DwmGetWindowAttribute.restype = ctypes.c_long

    GW_HWNDNEXT, GW_HWNDPREV = 2, 3
    GA_ROOTOWNER = 3
    GWL_EXSTYLE = -20
    WS_EX_TRANSPARENT = 0x20
    DWMWA_EXTENDED_FRAME_BOUNDS, DWMWA_CLOAKED = 9, 14
    _MAX_WINDOWS = 5000
    # The desktop and the taskbar can't be picked.
    _NOT_PICKABLE = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}

    def _cloaked(h) -> bool:
        v = wintypes.DWORD()
        return _dwm.DwmGetWindowAttribute(h, DWMWA_CLOAKED, ctypes.byref(v), 4) == 0 and v.value != 0

    def _frame(h) -> Optional[Rect]:
        r = wintypes.RECT()
        if _dwm.DwmGetWindowAttribute(h, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(r), ctypes.sizeof(r)) != 0:
            if not _u.GetWindowRect(h, ctypes.byref(r)):
                return None
        return (r.left, r.top, r.right, r.bottom)

    def _client(h) -> Optional[Rect]:
        r = wintypes.RECT()
        p = wintypes.POINT(0, 0)
        if not _u.GetClientRect(h, ctypes.byref(r)) or not _u.ClientToScreen(h, ctypes.byref(p)):
            return None
        return (p.x, p.y, p.x + r.right, p.y + r.bottom)

    def _pid(h) -> int:
        pid = wintypes.DWORD()
        _u.GetWindowThreadProcessId(h, ctypes.byref(pid))
        return pid.value

    def _class(h) -> str:
        buf = ctypes.create_unicode_buffer(256)
        _u.GetClassNameW(h, buf, 256)
        return buf.value

    def _root(h) -> int:
        return _u.GetAncestor(h, GA_ROOTOWNER) or h

    def _click_through(h) -> bool:
        return bool(_u.GetWindowLongW(h, GWL_EXSTYLE) & WS_EX_TRANSPARENT)

    def window_title(hwnd: int) -> str:
        n = _u.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(n + 1)
        _u.GetWindowTextW(hwnd, buf, n + 1)
        return buf.value

    def cursor_pos() -> tuple[int, int]:
        p = wintypes.POINT()
        _u.GetCursorPos(ctypes.byref(p))
        return p.x, p.y

    def window_at(x: int, y: int, exclude_pid: Optional[int] = None) -> Optional[WindowInfo]:
        """The window the user sees at (x, y), skipping our own windows. Popups map to their owner."""
        exclude_pid = os.getpid() if exclude_pid is None else exclude_pid
        h = _u.GetTopWindow(None)
        for _ in range(_MAX_WINDOWS):
            if not h:
                return None
            if _u.IsWindowVisible(h) and not _u.IsIconic(h):
                f = _frame(h)
                if (f and f[0] <= x < f[2] and f[1] <= y < f[3] and not _click_through(h)
                        and not _cloaked(h) and _pid(h) != exclude_pid):
                    if _class(h) in _NOT_PICKABLE:
                        return None
                    root = _root(h)
                    if root != h and _u.IsWindowVisible(root) and not _u.IsIconic(root):
                        h = root
                    c = _client(h)
                    if c is None or c[2] - c[0] < 32 or c[3] - c[1] < 32:
                        return None
                    return WindowInfo(int(h), window_title(h), _frame(h) or c)
            h = _u.GetWindow(h, GW_HWNDNEXT)
        return None

    def window_state(hwnd: int) -> Optional[WindowState]:
        """Where the window's client area is and what covers it; None once the window is gone."""
        if not _u.IsWindow(hwnd):
            return None
        client = _client(hwnd)
        if client is None:
            return None
        if (not _u.IsWindowVisible(hwnd) or _u.IsIconic(hwnd) or _cloaked(hwnd)
                or client[2] - client[0] < 16 or client[3] - client[1] < 16):
            return WindowState(client, [], True)
        root = _root(hwnd)
        covered: list[Rect] = []
        h = _u.GetWindow(hwnd, GW_HWNDPREV)
        for _ in range(_MAX_WINDOWS):
            if not h:
                break
            if _u.IsWindowVisible(h):
                f = _frame(h)
                r = intersect(f, client) if f else None
                if r and not _click_through(h) and not _cloaked(h) and _root(h) != root:
                    covered.append(r)
            h = _u.GetWindow(h, GW_HWNDPREV)
        return WindowState(client, covered)

else:
    def window_title(hwnd: int) -> str:
        return ""

    def cursor_pos() -> tuple[int, int]:
        return 0, 0

    def window_at(x: int, y: int, exclude_pid: Optional[int] = None) -> Optional[WindowInfo]:
        return None

    def window_state(hwnd: int) -> Optional[WindowState]:
        return None
