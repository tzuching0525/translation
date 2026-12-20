"""Screen capture (mss) and mapping between capture coordinates and Qt window coordinates.

"Capture units" are what mss uses for monitor rectangles: physical pixels on
Windows (the process is per-monitor DPI aware), points on macOS. A grabbed frame
may have more pixels than capture units (Retina), so frames carry their own scale.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Optional

import cv2
import mss
import numpy as np

from .datatypes import Rect

log = logging.getLogger(__name__)


def _new_mss():
    cls = getattr(mss, "MSS", None) or mss.mss
    return cls()


@dataclass
class Monitor:
    index: int                 # 0 = primary, then the others by position
    rect: Rect                 # absolute, in capture units
    primary: bool
    screen: object = None      # the matching QScreen (GUI thread only)

    @property
    def size(self) -> tuple[int, int]:
        return self.rect[2] - self.rect[0], self.rect[3] - self.rect[1]

    def label(self) -> str:
        w, h = self.size
        return f"螢幕 {self.index + 1}{'（主螢幕）' if self.primary else ''}  {w}×{h}"

    def units_per_logical(self) -> float:
        """Capture units per Qt logical pixel on this monitor."""
        if self.screen is None or sys.platform == "darwin":
            return 1.0
        return float(self.screen.devicePixelRatio())

    def to_logical(self, x: float, y: float) -> tuple[float, float]:
        """Absolute capture coordinates -> coordinates inside this monitor's overlay window."""
        u = self.units_per_logical()
        return (x - self.rect[0]) / u, (y - self.rect[1]) / u

    def from_logical(self, x: float, y: float) -> tuple[int, int]:
        """Coordinates inside this monitor's overlay window -> capture coordinates relative to the monitor."""
        u = self.units_per_logical()
        return int(round(x * u)), int(round(y * u))


def list_monitors() -> list[Monitor]:
    """Enumerate monitors and pair each with its QScreen. Call from the GUI thread."""
    with _new_mss() as sct:
        raw = list(sct.monitors[1:])
    if not raw:
        raise RuntimeError("no monitors found")
    if not any(m.get("is_primary") for m in raw):
        for m in raw:
            if m["left"] == 0 and m["top"] == 0:
                m["is_primary"] = True
                break
        else:
            raw[0]["is_primary"] = True
    raw.sort(key=lambda m: (not m.get("is_primary"), m["left"], m["top"]))
    mons = [Monitor(i, (m["left"], m["top"], m["left"] + m["width"], m["top"] + m["height"]),
                    bool(m.get("is_primary"))) for i, m in enumerate(raw)]
    _match_screens(mons)
    return mons


def _match_screens(mons: list[Monitor]) -> None:
    try:
        from PySide6.QtGui import QGuiApplication
    except ImportError:
        return
    screens = list(QGuiApplication.screens())
    if not screens:
        return
    primary = QGuiApplication.primaryScreen()
    free = list(screens)

    def native_rect(s) -> tuple[int, int, int, int]:
        g = s.geometry()
        if sys.platform == "darwin":
            return g.x(), g.y(), g.width(), g.height()
        # Qt keeps each screen's top-left in native pixels and scales only its size.
        d = s.devicePixelRatio()
        return g.x(), g.y(), int(round(g.width() * d)), int(round(g.height() * d))

    for m in mons:
        x, y = m.rect[0], m.rect[1]
        w, h = m.size
        best = None
        for s in free:
            nx, ny, nw, nh = native_rect(s)
            score = abs(nx - x) + abs(ny - y) + abs(nw - w) + abs(nh - h)
            if best is None or score < best[0]:
                best = (score, s)
        if best is not None and best[0] <= 4:
            m.screen = best[1]
            free.remove(best[1])
    for m in mons:  # anything left: primary to primary, the rest in order
        if m.screen is None and free:
            pick = primary if (m.primary and primary in free) else free[0]
            m.screen = pick
            free.remove(pick)
            log.warning("monitor %s matched to Qt screen %s by fallback", m.rect, pick.name())


def capture_area(mon: Monitor, region: Optional[list[int]]) -> Rect:
    """The absolute rectangle to capture: the monitor, or a region of it."""
    x0, y0, x1, y1 = mon.rect
    if not region:
        return mon.rect
    rx0, ry0, rx1, ry1 = region
    a = (max(x0, x0 + rx0), max(y0, y0 + ry0), min(x1, x0 + rx1), min(y1, y0 + ry1))
    if a[2] - a[0] < 16 or a[3] - a[1] < 16:
        return mon.rect
    return a


class Grabber:
    """Grabs BGR frames. mss handles are per thread, so create and use one in the worker thread."""

    def __init__(self):
        self._sct = _new_mss()

    def grab(self, area: Rect) -> tuple[np.ndarray, float]:
        """Returns (BGR frame, frame pixels per capture unit)."""
        x0, y0, x1, y1 = area
        shot = self._sct.grab({"left": x0, "top": y0, "width": x1 - x0, "height": y1 - y0})
        bgra = np.asarray(shot)
        frame = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        return frame, frame.shape[1] / float(x1 - x0)

    def close(self) -> None:
        try:
            self._sct.close()
        except Exception:  # noqa: BLE001
            pass
