"""Single-window mode: composing a window's frame, and following real windows (Windows only)."""
import sys
import time

import numpy as np
import pytest

from screen_translator.worker import window_frame

SCREEN = (0, 0, 1000, 800)


def _grabber(screen_img):
    """A fake screen: grab(area) returns that part of `screen_img` (absolute coordinates)."""
    calls = []

    def grab(area):
        calls.append(area)
        x0, y0, x1, y1 = area
        return screen_img[y0:y1, x0:x1].copy(), 1.0
    return grab, calls


def test_window_frame_is_in_window_coordinates():
    screen = np.random.default_rng(0).integers(0, 255, (800, 1000, 3), np.uint8)
    grab, calls = _grabber(screen)
    frame, k = window_frame(grab, (100, 50, 400, 250), [SCREEN], [], None)
    assert k == 1.0 and frame.shape == (200, 300, 3)
    assert np.array_equal(frame, screen[50:250, 100:400])
    assert calls == [(100, 50, 400, 250)]


def test_covered_and_offscreen_parts_keep_last_content():
    screen = np.full((800, 1000, 3), 200, np.uint8)
    grab, _ = _grabber(screen)
    client = (900, 100, 1100, 300)          # right half is off screen
    last = np.full((200, 200, 3), 7, np.uint8)
    covered = [(900, 100, 950, 150)]        # another window over the top-left corner
    frame, _ = window_frame(grab, client, [SCREEN], covered, last)
    assert frame.shape == (200, 200, 3)
    assert (frame[60:, 60:100] == 200).all()      # visible part: from the screen
    assert (frame[:50, :50] == 7).all()           # covered: last seen content
    assert (frame[:, 100:] == 7).all()            # off screen: last seen content
    frame2, _ = window_frame(grab, client, [SCREEN], covered, None)
    assert (frame2[:50, :50] == 0).all() and (frame2[:, 100:] == 0).all()   # never seen: blank


def test_hidden_window_gives_no_frame():
    grab, calls = _grabber(np.zeros((800, 1000, 3), np.uint8))
    assert window_frame(grab, (2000, 0, 2300, 200), [SCREEN], [], None) is None       # off every screen
    assert window_frame(grab, (100, 100, 300, 300), [SCREEN], [(0, 0, 1000, 800)], None) is None  # covered
    assert calls == []          # nothing visible: no capture at all


win_only = pytest.mark.skipif(sys.platform != "win32", reason="window tracking is Windows only")


def _settle(app, t=0.25):
    end = time.monotonic() + t
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def _spare_screen(qapp):
    """A screen other than the primary one: tests stay off the screen the user is working on."""
    from PySide6.QtGui import QGuiApplication

    others = [s for s in QGuiApplication.screens() if s != QGuiApplication.primaryScreen()]
    if not others:
        pytest.skip("needs a second monitor (tests don't draw on the primary screen)")
    return others[0].geometry()


@win_only
def test_tracks_real_windows(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget

    from screen_translator import wintrack

    geo = _spare_screen(qapp)
    # Other programs' windows may sit anywhere on this desktop, so only check the windows made here.
    main = QWidget(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
    main.setStyleSheet("background: #3060a0;")
    main.setGeometry(geo.x() + 200, geo.y() + 200, 400, 300)
    main.show()
    _settle(qapp)
    hwnd = int(main.winId())
    st = wintrack.window_state(hwnd)
    assert st is not None and not st.hidden
    cx0, cy0, cx1, cy1 = st.client
    assert (cx1 - cx0, cy1 - cy0) == (400, 300)

    # Our own windows are skipped when picking, but found when asked to include them.
    assert wintrack.window_at(cx0 + 50, cy0 + 50) is None or wintrack.window_at(cx0 + 50, cy0 + 50).hwnd != hwnd
    info = wintrack.window_at(cx0 + 50, cy0 + 50, exclude_pid=-1)
    assert info is not None and info.hwnd == hwnd

    # A popup that belongs to the window does not cover it; an unrelated window does.
    popup = QWidget(main, Qt.Tool | Qt.FramelessWindowHint)
    popup.setGeometry(cx0 + 10, cy0 + 10, 100, 80)
    popup.show()
    other = QWidget(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
    other.setGeometry(cx0 + 300, cy0 + 200, 300, 300)
    other.show()
    _settle(qapp)
    st = wintrack.window_state(hwnd)
    assert (cx0 + 300, cy0 + 200, cx1, cy1) in st.covered
    assert not any(c[0] <= cx0 + 10 and c[1] <= cy0 + 10 and c[2] >= cx0 + 110 and c[3] >= cy0 + 90
                   for c in st.covered)
    popup.close()
    other.close()

    main.showMinimized()
    _settle(qapp, 0.5)
    assert wintrack.window_state(hwnd).hidden
    main.close()
    main.deleteLater()
    _settle(qapp)
    assert wintrack.window_state(hwnd) is None
