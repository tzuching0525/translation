"""The transparent, click-through window that shows translated patches over the screen."""
from __future__ import annotations

import logging
from dataclasses import dataclass

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath
from PySide6.QtWidgets import QWidget

from .capture import Monitor
from .osutil import exclude_from_capture, raise_topmost

log = logging.getLogger(__name__)


@dataclass
class OverlayItem:
    x: float          # absolute capture coordinates of the top-left corner
    y: float
    image: QImage     # opaque patch, frame pixels
    scale: float      # frame pixels per capture unit
    key: str = ""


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
        self._toast = ""
        self._toast_timer = QTimer(self, singleShot=True, timeout=self._hide_toast)
        self._top_timer = QTimer(self, interval=2000, timeout=self._keep_on_top)
        self.place(monitor)

    def place(self, monitor: Monitor) -> None:
        self.monitor = monitor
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

    def toast(self, text: str, ms: int = 1600) -> None:
        self._toast = text
        self._toast_timer.start(ms)
        self.update()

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
        for it in self._items:
            lx, ly = self.monitor.to_logical(it.x, it.y)
            k = it.scale * u  # frame pixels per logical pixel
            target = QRectF(lx, ly, it.image.width() / k, it.image.height() / k)
            p.drawImage(target, it.image, QRectF(it.image.rect()))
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
