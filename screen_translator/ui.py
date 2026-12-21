"""Tray icon, settings dialog, the drag-to-select region picker and the window picker."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QObject, QPoint, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QIcon, QKeySequence, QPainter, QPainterPath, QPen,
                           QPixmap)
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFontComboBox, QFormLayout,
                               QHBoxLayout, QKeySequenceEdit, QLabel, QPushButton, QSpinBox, QVBoxLayout,
                               QWidget)

from .capture import Monitor
from .config import SOURCE_LANGS, TARGET_LANGS, Config
from .models import MODELS, is_installed, spec_for
from .osutil import exclude_from_capture
from .render import default_font_family
from .wintrack import WindowInfo, cursor_pos, window_at


def make_icon(active: bool) -> QIcon:
    icon = QIcon()
    for size in (16, 20, 24, 32, 48, 64):
        pm = QPixmap(size, size)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(QRectF(0.5, 0.5, size - 1, size - 1), size * 0.22, size * 0.22)
        p.fillPath(path, QColor(37, 99, 235) if active else QColor(120, 120, 128))
        f = QFont(default_font_family("zh-TW"))
        f.setPixelSize(int(size * 0.72))
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(255, 255, 255))
        p.drawText(QRectF(0, 0, size, size), Qt.AlignCenter, "譯")
        p.end()
        icon.addPixmap(pm)
    return icon


class SettingsDialog(QDialog):
    clear_cache_requested = Signal()

    def __init__(self, cfg: Config, monitors: list[Monitor], parent: Optional[QWidget] = None):
        super().__init__(parent, Qt.WindowStaysOnTopHint)
        self.setWindowTitle("螢幕翻譯 — 設定")
        self._cfg = cfg.copy()

        self.source = QComboBox()
        for code, label in SOURCE_LANGS:
            self.source.addItem(label, code)
        self.source.setCurrentIndex(max(0, self.source.findData(cfg.source)))
        self.target = QComboBox()
        for code, label in TARGET_LANGS:
            self.target.addItem(label, code)
        self.target.setCurrentIndex(max(0, self.target.findData(cfg.target)))

        self.model = QComboBox()
        for name, spec in MODELS.items():
            state = "已下載" if is_installed(spec) else f"需下載約 {spec.size / 1e9:.1f} GB"
            self.model.addItem(f"{spec.label}　{state}", name)
        self.model.setCurrentIndex(max(0, self.model.findData(spec_for(cfg.model).name)))

        self.hotkey = QKeySequenceEdit(QKeySequence(cfg.hotkey))
        if hasattr(self.hotkey, "setMaximumSequenceLength"):
            self.hotkey.setMaximumSequenceLength(1)

        self.monitor = QComboBox()
        for m in monitors:
            self.monitor.addItem(m.label(), m.index)
        self.monitor.setCurrentIndex(max(0, self.monitor.findData(cfg.monitor)))

        self.interval = QSpinBox()
        self.interval.setRange(100, 5000)
        self.interval.setSingleStep(50)
        self.interval.setSuffix(" 毫秒")
        self.interval.setValue(cfg.interval_ms)

        self.auto_font = QCheckBox("依翻譯語言自動選擇")
        self.auto_font.setChecked(not cfg.font_family)
        self.font = QFontComboBox()
        self.font.setCurrentFont(QFont(cfg.font_family or default_font_family(cfg.target)))
        self.font.setEnabled(bool(cfg.font_family))
        self.auto_font.toggled.connect(lambda on: self.font.setEnabled(not on))
        font_row = QHBoxLayout()
        font_row.addWidget(self.auto_font)
        font_row.addWidget(self.font, 1)

        self.start_enabled = QCheckBox("開啟程式後立即開始翻譯")
        self.start_enabled.setChecked(cfg.start_enabled)

        clear = QPushButton("清除翻譯快取")
        clear.clicked.connect(self._clear_cache)
        self._cleared = QLabel("")

        form = QFormLayout()
        form.addRow("原文語言", self.source)
        form.addRow("翻譯成", self.target)
        form.addRow("翻譯模型", self.model)
        form.addRow("開關快捷鍵", self.hotkey)
        form.addRow("翻譯的螢幕", self.monitor)
        form.addRow("偵測間隔", self.interval)
        form.addRow("字型", font_row)
        form.addRow("", self.start_enabled)
        cache_row = QHBoxLayout()
        cache_row.addWidget(clear)
        cache_row.addWidget(self._cleared, 1)
        form.addRow("快取", cache_row)

        note = QLabel("翻譯完全在這台電腦上進行（離線模型 NLLB-200），文字不會傳出去，"
                      "也沒有使用次數限制。模型只在第一次使用時下載。")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("確定")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(note)
        lay.addWidget(buttons)
        self.setMinimumWidth(460)

    def showEvent(self, e) -> None:  # noqa: N802
        super().showEvent(e)
        exclude_from_capture(self)  # never translate our own settings window

    def _clear_cache(self) -> None:
        self.clear_cache_requested.emit()
        self._cleared.setText("已清除")

    def result_config(self) -> Config:
        cfg = self._cfg.copy()
        cfg.source = self.source.currentData()
        cfg.target = self.target.currentData()
        cfg.model = self.model.currentData()
        seq = self.hotkey.keySequence()
        if not seq.isEmpty():
            cfg.hotkey = seq.toString(QKeySequence.PortableText).split(", ")[0]
        new_monitor = int(self.monitor.currentData())
        if new_monitor != cfg.monitor:
            cfg.region = None
        cfg.monitor = new_monitor
        cfg.interval_ms = int(self.interval.value())
        cfg.font_family = "" if self.auto_font.isChecked() else self.font.currentFont().family()
        cfg.start_enabled = self.start_enabled.isChecked()
        return cfg


class RegionSelector(QWidget):
    """Full-screen dimmed layer on one monitor; drag a rectangle to choose what gets translated."""

    selected = Signal(object)  # [x0, y0, x1, y1] in capture units relative to the monitor, or None

    def __init__(self, monitor: Monitor):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setCursor(Qt.CrossCursor)
        self.monitor = monitor
        if monitor.screen is not None:
            self.setScreen(monitor.screen)
            self.setGeometry(monitor.screen.geometry())
        self._start: Optional[QPoint] = None
        self._end: Optional[QPoint] = None
        self._done = False

    def begin(self) -> None:
        self.show()
        exclude_from_capture(self)
        self.raise_()
        self.activateWindow()
        self.setFocus()

    def _rect(self) -> Optional[QRect]:
        if self._start is None or self._end is None:
            return None
        return QRect(self._start, self._end).normalized()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0, 110))
        r = self._rect()
        if r is not None:
            p.setCompositionMode(QPainter.CompositionMode_Clear)
            p.fillRect(r, Qt.transparent)
            p.setCompositionMode(QPainter.CompositionMode_SourceOver)
            p.setPen(QPen(QColor(59, 130, 246), 2))
            p.drawRect(r.adjusted(0, 0, -1, -1))
        p.setPen(QColor(255, 255, 255))
        f = QFont(self.font())
        f.setPointSizeF(13)
        p.setFont(f)
        p.drawText(self.rect().adjusted(0, 40, 0, 0), Qt.AlignHCenter | Qt.AlignTop,
                   "拖曳選取要翻譯的範圍　（Esc 取消，右鍵改回整個螢幕）")
        p.end()

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.RightButton:
            self._finish(None, full=True)
            return
        self._start = self._end = e.position().toPoint()
        self.update()

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._start is not None:
            self._end = e.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if e.button() != Qt.LeftButton or self._start is None:
            return
        self._end = e.position().toPoint()
        r = self._rect()
        if r is None or r.width() < 12 or r.height() < 12:
            self._start = self._end = None
            self.update()
            return
        x0, y0 = self.monitor.from_logical(r.left(), r.top())
        x1, y1 = self.monitor.from_logical(r.right() + 1, r.bottom() + 1)
        self._finish([x0, y0, x1, y1])

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if e.key() == Qt.Key_Escape:
            self._finish(None)

    def _finish(self, region, full: bool = False) -> None:
        if self._done:
            return
        self._done = True
        self.close()
        if region is not None or full:
            self.selected.emit(region)


def short_title(title: str, n: int = 28) -> str:
    title = " ".join(title.split()) or "（無標題）"
    return title if len(title) <= n else title[:n - 1] + "…"


def _pill(p: QPainter, text: str, x: float, y: float, size: float, center: bool = False) -> None:
    """Text on a dark rounded label, readable on any background."""
    f = QFont(p.font())
    f.setPointSizeF(size)
    fm = QFontMetricsF(f)
    w, h = fm.horizontalAdvance(text) + 28, fm.height() + 14
    r = QRectF(x - w / 2 if center else x, y, w, h)
    path = QPainterPath()
    path.addRoundedRect(r, h / 2, h / 2)
    p.fillPath(path, QColor(20, 20, 24, 220))
    p.setFont(f)
    p.setPen(QColor(255, 255, 255))
    p.drawText(r, Qt.AlignCenter, text)


class WindowPicker(QObject):
    """Dims every screen and highlights the window under the mouse; a click picks that window."""

    picked = Signal(int, str)   # hwnd, title
    closed = Signal()

    def __init__(self, monitors: list[Monitor]):
        super().__init__()
        self._layers = [_PickLayer(self, m) for m in monitors if m.screen is not None]
        self.hover: Optional[WindowInfo] = None
        self._timer = QTimer(self, interval=30, timeout=self._poll)
        self._done = False

    def begin(self) -> None:
        for layer in self._layers:
            layer.show()
            exclude_from_capture(layer)
        self._poll()
        x, y = cursor_pos()
        for layer in self._layers:
            r = layer.monitor.rect
            if r[0] <= x < r[2] and r[1] <= y < r[3]:
                layer.raise_()
                layer.activateWindow()
                layer.setFocus()
        self._timer.start()

    def _poll(self) -> None:
        info = window_at(*cursor_pos())
        old = self.hover
        if (info and (info.hwnd, info.frame, info.title)) != (old and (old.hwnd, old.frame, old.title)):
            self.hover = info
            for layer in self._layers:
                layer.update()

    def click(self, button) -> None:
        if button == Qt.RightButton:
            self.finish()
            return
        if button != Qt.LeftButton:
            return
        self._poll()
        if self.hover is None:
            return
        hwnd, title = self.hover.hwnd, self.hover.title
        self.finish()
        self.picked.emit(hwnd, title)

    def finish(self) -> None:
        if self._done:
            return
        self._done = True
        self._timer.stop()
        for layer in self._layers:
            layer.close()
        self.closed.emit()


class _PickLayer(QWidget):
    def __init__(self, picker: WindowPicker, monitor: Monitor):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setCursor(Qt.PointingHandCursor)
        self.picker = picker
        self.monitor = monitor
        self.setScreen(monitor.screen)
        self.setGeometry(monitor.screen.geometry())

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(0, 0, 0, 100))
        info = self.picker.hover
        if info is not None:
            x0, y0 = self.monitor.to_logical(info.frame[0], info.frame[1])
            x1, y1 = self.monitor.to_logical(info.frame[2], info.frame[3])
            r = QRectF(x0, y0, x1 - x0, y1 - y0)
            if r.intersects(QRectF(self.rect())):
                p.setCompositionMode(QPainter.CompositionMode_Clear)
                p.fillRect(r, Qt.transparent)
                p.setCompositionMode(QPainter.CompositionMode_SourceOver)
                p.setPen(QPen(QColor(59, 130, 246), 4))
                p.drawRect(r.adjusted(2, 2, -2, -2))
                vis = r.intersected(QRectF(self.rect()))
                _pill(p, f"翻譯這個視窗：{short_title(info.title, 40)}", vis.left() + 12, vis.top() + 12, 11)
        _pill(p, "點一下要翻譯的視窗　（Esc 或右鍵取消）", self.width() / 2, 40, 13, center=True)
        p.end()

    def mousePressEvent(self, e) -> None:  # noqa: N802
        self.picker.click(e.button())

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if e.key() == Qt.Key_Escape:
            self.picker.finish()
