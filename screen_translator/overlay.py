"""The transparent, click-through window that shows translated patches over the screen."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

from PySide6.QtCore import QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QRegion
from PySide6.QtWidgets import QWidget

from .capture import Monitor
from .datatypes import Rect
from .osutil import exclude_from_capture, raise_topmost

log = logging.getLogger(__name__)


@dataclass
class OverlayItem:
    x: float          # absolute capture coordinates of the top-left corner
    y: float
    image: QImage     # opaque patch, frame pixels
    scale: float      # frame pixels per capture unit
    key: str = ""
    ox: float = 0.0   # where the captured area's top-left was, so the item can follow a moving window
    oy: float = 0.0


class Overlay(QWidget):
    def __init__(self, monitor: Monitor):
        flags = (Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                 | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus | Qt.NoDropShadowWindowHint)
        super().__init__(None, flags)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setWindowTitle("Screen Translator Overlay")
        self.monitor = monitor
        self.excluded = False
        self._items: list[OverlayItem] = []
        self._view: Optional[tuple] = None        # window mode: (origin, client, covered, hidden)
        self._clip: Optional[QRegion] = None
        self._toast = ""
        self._toast_timer = QTimer(self, singleShot=True, timeout=self._hide_toast)
        self._top_timer = QTimer(self, interval=2000, timeout=self._keep_on_top)
        self.place(monitor)

    def place(self, monitor: Monitor) -> None:
        self.monitor = monitor
        self._view = None  # the clip region is in this monitor's coordinates: recompute on the next set_view
        self._clip = None
        if monitor.screen is not None:
            self.setScreen(monitor.screen)
            self.setGeometry(monitor.screen.geometry())

    def start(self) -> None:
        self.show()
        self.excluded = exclude_from_capture(self)
        self._top_timer.start()

    # ---------------------------------------------------------------- content
    def set_items(self, items: list[OverlayItem]) -> None:
        if [i.key for i in items] == [i.key for i in self._items] and all(
                a.x == b.x and a.y == b.y for a, b in zip(items, self._items)):
            return
        self._items = list(items)
        self.update()

    def clear(self) -> None:
        if self._items:
            self._items = []
            self.update()

    def set_view(self, client: Optional[Rect], covered: Optional[list[Rect]] = None, hidden: bool = False) -> None:
        """Window mode: draw items relative to the window's current client area, only where it is visible.

        None goes back to screen mode (items at the absolute position they were captured at).
        """
        view = None if client is None else (tuple(client), tuple(covered or ()), hidden)
        if view == self._view:
            return
        self._view = view
        self._clip = None
        if view is not None and not hidden:
            region = QRegion(self._logical_rect(client, outward=False))
            for c in covered or ():
                region -= QRegion(self._logical_rect(c, outward=True))
            self._clip = region
        if self._items:
            self.update()

    def _logical_rect(self, r: Rect, outward: bool) -> QRect:
        x0, y0 = self.monitor.to_logical(r[0], r[1])
        x1, y1 = self.monitor.to_logical(r[2], r[3])
        if outward:
            x0, y0, x1, y1 = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
        else:
            x0, y0, x1, y1 = math.ceil(x0), math.ceil(y0), math.floor(x1), math.floor(y1)
        return QRect(x0, y0, max(0, x1 - x0), max(0, y1 - y0))

    def toast(self, text: str, ms: int = 1600) -> None:
        self._toast = text
        self._toast_timer.start(ms)
        self.update()

    def hide_toast(self) -> None:
        self._toast_timer.stop()
        self._hide_toast()

    def _hide_toast(self) -> None:
        self._toast = ""
        self.update()

    def _keep_on_top(self) -> None:
        if self._items or self._toast:
            raise_topmost(self)

    # ---------------------------------------------------------------- paint
    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        u = self.monitor.units_per_logical()
        view = self._view
        if view is None or not view[2]:
            if self._clip is not None:
                p.setClipRegion(self._clip)
            for it in self._items:
                x, y = it.x, it.y
                if view is not None:  # follow the window: same offset from its client area as when captured
                    x, y = view[0][0] + (x - it.ox), view[0][1] + (y - it.oy)
                lx, ly = self.monitor.to_logical(x, y)
                k = it.scale * u  # frame pixels per logical pixel
                target = QRectF(lx, ly, it.image.width() / k, it.image.height() / k)
                p.drawImage(target, it.image, QRectF(it.image.rect()))
            p.setClipping(False)
        if self._toast:
            self._paint_toast(p)
        p.end()

    def _paint_toast(self, p: QPainter) -> None:
        p.setRenderHint(QPainter.Antialiasing)
        f = QFont(self.font())
        f.setPointSizeF(12)
        f.setBold(True)
        fm = QFontMetricsF(f)
        w = fm.horizontalAdvance(self._toast) + 36
        h = fm.height() + 18
        r = QRectF((self.width() - w) / 2, 28, w, h)
        path = QPainterPath()
        path.addRoundedRect(r, h / 2, h / 2)
        p.fillPath(path, QColor(20, 20, 24, 210))
        p.setFont(f)
        p.setPen(QColor(255, 255, 255))
        p.drawText(r, Qt.AlignCenter, self._toast)
