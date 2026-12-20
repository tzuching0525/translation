"""Desktop app: tray icon + overlay + background translator, toggled by a global hotkey."""
from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from typing import Optional

from PySide6.QtCore import QLockFile, QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QGuiApplication
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QSystemTrayIcon

from . import __version__
from .capture import Monitor, capture_area, list_monitors
from .config import Config, app_dir
from .osutil import HotkeyListener, exclude_from_capture
from .overlay import Overlay
from .ui import RegionSelector, SettingsDialog, make_icon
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
        self._status = "啟動中…"

        self.overlay = Overlay(self.monitor)
        self.overlay.start()
        if not self.overlay.excluded:
            log.warning("overlay is not excluded from capture; translations may be re-read")

        self.worker = Worker(self.cfg, capture_area(self.monitor, self.cfg.region))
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
        m.addAction("選擇翻譯範圍…", self.select_region)
        self.act_full = m.addAction("改回翻譯整個螢幕", self.clear_region)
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
        self.act_full.setEnabled(self.cfg.region is not None)
        self.tray.setIcon(self._icons[self.enabled])
        state = self._status if self.enabled else "已暫停"
        self.tray.setToolTip(f"螢幕翻譯 {__version__}\n{state}")

    def _apply_capture(self) -> None:
        self.worker.reconfigure(self.cfg, capture_area(self.monitor, self.cfg.region))

    # ------------------------------------------------------------ actions
    def toggle(self) -> None:
        self.enabled = not self.enabled
        if not self.enabled:
            self.overlay.clear()  # hide right away, don't wait for the worker
        self.worker.set_enabled(self.enabled)
        self.overlay.toast("翻譯：開啟" if self.enabled else "翻譯：關閉")
        self._refresh()

    def select_region(self) -> None:
        if self._selector is not None:
            return
        self._selector = RegionSelector(self.monitor)
        self._selector.selected.connect(self._on_region)
        self._selector.destroyed.connect(lambda: setattr(self, "_selector", None))
        self._selector.begin()

    def _on_region(self, region) -> None:
        self.cfg.region = region
        self.cfg.save()
        self.overlay.clear()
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
            self.overlay.clear()
            self.overlay.place(self.monitor)
        self.overlay.clear()
        self._apply_capture()
        self._refresh()

    def _screens_changed(self) -> None:
        try:
            self.monitors = list_monitors()
        except Exception:  # noqa: BLE001
            log.exception("could not list monitors")
            return
        self.monitor = self._pick_monitor()
        self.overlay.clear()
        self.overlay.place(self.monitor)
        self._apply_capture()
        log.info("screens changed; using %s", self.monitor.rect)

    def quit(self) -> None:
        self.hotkeys.stop()
        self.overlay.hide()
        self.tray.hide()
        self.worker.stop()
        self.app.quit()

    # ------------------------------------------------------------ worker signals
    def _on_items(self, items) -> None:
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


def main() -> int:
    _setup_logging()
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
    ctl.worker.stop()
    lock.unlock()
    return code
