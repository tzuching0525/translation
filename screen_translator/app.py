"""Desktop app: tray icon + overlay + background translator, toggled by a global hotkey."""
from __future__ import annotations

import faulthandler
import logging
import logging.handlers
import os
import sys
import threading
import time
from dataclasses import replace
from typing import Optional

from PySide6.QtCore import QLockFile, QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QGuiApplication
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QSystemTrayIcon

from . import __version__, wintrack
from .capture import Monitor, capture_area, list_monitors
from .config import Config, app_dir
from .datatypes import Rect
from .osutil import HotkeyListener, exclude_from_capture
from .overlay import Overlay
from .ui import RegionSelector, SettingsDialog, WindowPicker, make_icon, short_title
from .wintrack import WindowTarget, intersect
from .worker import Worker

log = logging.getLogger("screen_translator")


class Controller(QObject):
    hotkey_pressed = Signal()

    def __init__(self, app: QApplication):
        super().__init__()
        self.app = app
        self.cfg = Config.load()
        self.monitors = list_monitors()
        self.monitor = self._pick_monitor()
        self.enabled = self.cfg.start_enabled
        self._settings: Optional[SettingsDialog] = None
        self._selector: Optional[RegionSelector] = None
        self._picker: Optional[WindowPicker] = None
        self._status = "啟動中…"
        self.window: Optional[WindowTarget] = None   # set while translating a single window (not saved)
        self._gen = 0                                 # bumped whenever the target changes
        self._track_timer = QTimer(self, interval=33, timeout=self._track)
        self._was_hidden = False
        self._show_after = 0.0

        self.overlay = Overlay(self.monitor)
        self.overlay.start()
        if not self.overlay.excluded:
            log.warning("overlay is not excluded from capture; translations may be re-read")

        self.worker = Worker(self.cfg, self._target(), self._gen)
        self.worker.items_changed.connect(self._on_items)
        self.worker.status_changed.connect(self._on_status)
        self.worker.notice.connect(self._on_notice)

        self._icons = {True: make_icon(True), False: make_icon(False)}
        self.tray = QSystemTrayIcon(self._icons[self.enabled])
        self.tray.setContextMenu(self._build_menu())
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

        self.hotkey_pressed.connect(self.toggle, Qt.QueuedConnection)
        self.hotkeys = HotkeyListener(self.hotkey_pressed.emit)
        self._register_hotkey()

        QGuiApplication.instance().screenAdded.connect(lambda _s: QTimer.singleShot(500, self._screens_changed))
        QGuiApplication.instance().screenRemoved.connect(lambda _s: QTimer.singleShot(500, self._screens_changed))

        self.worker.set_enabled(self.enabled)
        self.worker.start()
        self._refresh()
        self.overlay.toast(f"螢幕翻譯已啟動　{'翻譯中' if self.enabled else '已暫停'}（{self.cfg.hotkey} 開關）", 2500)

    # ------------------------------------------------------------ setup helpers
    def _pick_monitor(self) -> Monitor:
        idx = self.cfg.monitor if 0 <= self.cfg.monitor < len(self.monitors) else 0
        return self.monitors[idx]

    def _build_menu(self) -> QMenu:
        m = QMenu()
        m.aboutToShow.connect(lambda: exclude_from_capture(m))
        self.act_toggle = QAction("翻譯中", m, checkable=True)
        self.act_toggle.triggered.connect(lambda _c: self.toggle())
        m.addAction(self.act_toggle)
        m.addSeparator()
        group = QActionGroup(m)
        self.act_screen = QAction("翻譯整個螢幕", group, checkable=True)
        self.act_screen.triggered.connect(lambda _c: self.clear_region())
        self.act_region = QAction("翻譯選取的範圍…", group, checkable=True)
        self.act_region.triggered.connect(lambda _c: self.select_region())
        self.act_window = QAction("翻譯單一視窗…", group, checkable=True)
        self.act_window.triggered.connect(lambda _c: self.select_window())
        self.act_window.setVisible(wintrack.SUPPORTED)
        m.addActions([self.act_screen, self.act_region, self.act_window])
        m.addSeparator()
        m.addAction("設定…", self.open_settings)
        m.addAction("開啟資料夾（設定／記錄檔）",
                    lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(app_dir()))))
        m.addSeparator()
        m.addAction("結束", self.quit)
        self._menu = m
        return m

    def _register_hotkey(self) -> None:
        err = self.hotkeys.start(self.cfg.hotkey)
        if err:
            log.warning(err)
            self.tray.showMessage("螢幕翻譯", err, QSystemTrayIcon.Warning, 5000)

    def _refresh(self) -> None:
        self.act_toggle.setChecked(self.enabled)
        self.act_toggle.setText(f"翻譯中（{self.cfg.hotkey}）")
        self.act_screen.setChecked(self.window is None and self.cfg.region is None)
        self.act_region.setChecked(self.window is None and self.cfg.region is not None)
        self.act_window.setChecked(self.window is not None)
        self.act_window.setText("翻譯單一視窗…" if self.window is None
                                else f"翻譯單一視窗：{short_title(self.window.title)}")
        self.tray.setIcon(self._icons[self.enabled])
        state = self._status if self.enabled else "已暫停"
        self.tray.setToolTip(f"螢幕翻譯 {__version__}\n{self._scope_text()}\n{state}")

    def _scope_text(self) -> str:
        if self.window is not None:
            return f"視窗：{short_title(self.window.title)}"
        return "選取的範圍" if self.cfg.region else "整個螢幕"

    def _target(self):
        if self.window is not None:
            return self.window
        return capture_area(self.monitor, self.cfg.region)

    def _apply_capture(self) -> None:
        """Send the current settings and target to the worker; anything already shown is dropped."""
        self._gen += 1
        self.overlay.clear()
        if self.window is None:
            self.overlay.set_view(None)
            if self.overlay.monitor.rect != self.monitor.rect:
                self.overlay.place(self.monitor)
        self.worker.reconfigure(self.cfg, self._target(), self._gen)
        self._update_tracking()

    # ------------------------------------------------------------ single-window mode
    def _update_tracking(self) -> None:
        if self.window is not None and self.enabled:
            if not self._track_timer.isActive():
                self._track_timer.start()
            self._track()
        else:
            self._track_timer.stop()

    def _track(self) -> None:
        """Keep the overlay on the window: follow it, skip covered parts, hide it when minimized."""
        if self.window is None:
            return
        st = wintrack.window_state(self.window.hwnd)
        if st is None:
            self._window_closed()
            return
        now = time.monotonic()
        if st.hidden:
            self._was_hidden = True
        elif self._was_hidden:
            self._was_hidden = False
            self._show_after = now + 0.3  # let the restore animation finish first
        if not st.hidden:
            mon = self._monitor_of(st.client)
            if mon is not None and mon.rect != self.overlay.monitor.rect:
                self.overlay.place(mon)
        self.overlay.set_view(st.client, st.covered, st.hidden or now < self._show_after)

    def _monitor_of(self, r: Rect) -> Optional[Monitor]:
        best, best_area = None, 0
        for m in self.monitors:
            i = intersect(r, m.rect)
            a = (i[2] - i[0]) * (i[3] - i[1]) if i else 0
            if a > best_area:
                best, best_area = m, a
        return best

    def _window_closed(self) -> None:
        self.window = None
        self._apply_capture()
        self._refresh()
        self.overlay.toast(f"翻譯的視窗已關閉，改回{self._scope_text()}", 3000)

    def select_window(self) -> None:
        self._refresh()  # the menu ticks the item at once; keep showing the real state until a pick
        if self._picker is not None or not wintrack.SUPPORTED:
            return
        self.overlay.hide_toast()  # it would sit on top of the picker's instructions
        self._picker = WindowPicker(self.monitors)
        self._picker.picked.connect(self._on_window)
        self._picker.closed.connect(lambda: setattr(self, "_picker", None))
        self._picker.begin()

    def _on_window(self, hwnd: int, title: str) -> None:
        self.window = WindowTarget(hwnd, title, tuple(m.rect for m in self.monitors))
        self._apply_capture()
        self._refresh()
        self.overlay.toast(f"翻譯視窗：{short_title(title, 40)}")

    # ------------------------------------------------------------ actions
    def toggle(self) -> None:
        self.enabled = not self.enabled
        if not self.enabled:
            self.overlay.clear()  # hide right away, don't wait for the worker
        self.worker.set_enabled(self.enabled)
        self._update_tracking()
        self.overlay.toast("翻譯：開啟" if self.enabled else "翻譯：關閉")
        self._refresh()

    def select_region(self) -> None:
        self._refresh()
        if self._selector is not None:
            return
        self.overlay.hide_toast()
        self._selector = RegionSelector(self.monitor)
        self._selector.selected.connect(self._on_region)
        self._selector.destroyed.connect(lambda: setattr(self, "_selector", None))
        self._selector.begin()

    def _on_region(self, region) -> None:
        self.window = None
        self.cfg.region = region
        self.cfg.save()
        self._apply_capture()
        self._refresh()
        self.overlay.toast("已設定翻譯範圍" if region else "翻譯整個螢幕")

    def clear_region(self) -> None:
        self._on_region(None)

    def open_settings(self) -> None:
        if self._settings is not None:
            self._settings.raise_()
            self._settings.activateWindow()
            return
        dlg = SettingsDialog(self.cfg, self.monitors)
        dlg.clear_cache_requested.connect(self.worker.clear_cache)
        self._settings = dlg
        try:
            if dlg.exec() != SettingsDialog.Accepted:
                return
            new = dlg.result_config()
        finally:
            self._settings = None
        hotkey_changed = new.hotkey != self.cfg.hotkey
        monitor_changed = new.monitor != self.cfg.monitor
        self.cfg = new
        self.cfg.save()
        if hotkey_changed:
            self._register_hotkey()
        if monitor_changed:
            self.monitor = self._pick_monitor()
        self._apply_capture()
        self._refresh()

    def _screens_changed(self) -> None:
        try:
            self.monitors = list_monitors()
        except Exception:  # noqa: BLE001
            log.exception("could not list monitors")
            return
        self.monitor = self._pick_monitor()
        if self.window is not None:
            self.window = replace(self.window, screens=tuple(m.rect for m in self.monitors))
        self.overlay.place(self.monitor)
        self._apply_capture()
        log.info("screens changed; using %s", self.monitor.rect)

    def quit(self) -> None:
        log.info("quit chosen from the tray menu")
        self._track_timer.stop()
        self.hotkeys.stop()
        self.overlay.hide()
        self.tray.hide()
        self.worker.stop()
        self.app.quit()

    # ------------------------------------------------------------ worker signals
    def _on_items(self, payload) -> None:
        gen, items = payload
        if gen != self._gen:
            return  # computed for a previous target
        if self.enabled:
            self.overlay.set_items(items)
        else:
            self.overlay.clear()

    def _on_status(self, text: str) -> None:
        self._status = text
        self._refresh()

    def _on_notice(self, text: str) -> None:
        self.overlay.toast(text, 3500)

    def _on_tray_activated(self, reason) -> None:
        log.info("tray icon clicked (%s)", getattr(reason, "name", reason))
        if reason == QSystemTrayIcon.DoubleClick:
            self.open_settings()
        elif reason == QSystemTrayIcon.Trigger:
            self._menu.popup(self.tray.geometry().center())


def _setup_logging() -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fh = logging.handlers.RotatingFileHandler(app_dir() / "screen_translator.log", maxBytes=1_000_000,
                                              backupCount=2, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    if sys.stderr is not None:
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)
    if os.environ.get("SCREEN_TRANSLATOR_DEBUG"):
        logging.getLogger("screen_translator").setLevel(logging.DEBUG)


_crash_file = None


def _log_crashes() -> None:
    """Keep errors that would otherwise vanish: pythonw has no console to print them on."""
    global _crash_file
    sys.excepthook = lambda t, v, tb: log.critical("uncaught exception", exc_info=(t, v, tb))
    threading.excepthook = lambda a: log.critical(
        "uncaught exception in thread %s", getattr(a.thread, "name", "?"),
        exc_info=(a.exc_type, a.exc_value, a.exc_traceback))
    # A crash inside Qt, the OCR or the translation library leaves no Python traceback; faulthandler
    # writes the Python stack at that moment to crash.log.
    path = app_dir() / "crash.log"
    mode = "w" if path.exists() and path.stat().st_size > 1_000_000 else "a"
    _crash_file = open(path, mode, encoding="utf-8")
    _crash_file.write(f"--- started {time.strftime('%Y-%m-%d %H:%M:%S')} (pid {os.getpid()})\n")
    _crash_file.flush()
    faulthandler.enable(_crash_file)


def main() -> int:
    _setup_logging()
    _log_crashes()
    app = QApplication(sys.argv)
    app.setApplicationName("ScreenTranslator")
    app.setQuitOnLastWindowClosed(False)

    lock = QLockFile(str(app_dir() / "instance.lock"))
    if not lock.tryLock(100):
        QMessageBox.information(None, "螢幕翻譯", "螢幕翻譯已經在執行中（請看系統匣圖示）。")
        return 0
    if not QSystemTrayIcon.isSystemTrayAvailable():
        log.warning("no system tray available")

    log.info("starting screen translator %s", __version__)
    ctl = Controller(app)
    code = app.exec()
    log.info("exiting (code %s)", code)
    ctl.worker.stop()
    lock.unlock()
    return code
