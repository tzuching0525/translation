"""Fast tests that need neither OCR models nor the network."""
import numpy as np
import pytest

from screen_translator.osutil import parse_hotkey_pynput, parse_hotkey_win
from screen_translator.textutil import guess_lang, join_lines, should_translate
from screen_translator.worker import CELL, Worker, _touches_cut_edge
from screen_translator.config import Config


@pytest.mark.parametrize("text,lang", [
    ("Settings", "en"),
    ("このままじゃ間に合わない！", "ja"),
    ("設定", "zh"),
    ("HP 120/150", "en"),
    ("120/150", "none"),
    ("X", "none"),
])
def test_guess_lang(text, lang):
    assert guess_lang(text) == lang


def test_should_translate_rules():
    # already in the target language
    assert not should_translate("設定", "zh", "auto", "zh-TW", han_as_japanese=False)
    # kanji-only text on a Japanese screen is Japanese
    assert should_translate("設定", "zh", "auto", "zh-TW", han_as_japanese=True)
    assert should_translate("Apply", "en", "auto", "zh-TW", False)
    assert not should_translate("Apply", "en", "ja", "zh-TW", False)   # only Japanese wanted
    assert should_translate("アリア", "ja", "ja", "zh-TW", False)
    assert not should_translate("123", "none", "auto", "zh-TW", False)
    assert not should_translate("Hello", "en", "auto", "en", False)
    # an abbreviation with numbers reads the same in any language
    assert not should_translate("HP 120/150", "en", "auto", "zh-TW", False)
    assert not should_translate("EXP: 1,500", "en", "auto", "zh-TW", False)
    assert should_translate("Version 2.4.1", "en", "auto", "zh-TW", False)


def test_join_lines():
    assert join_lines(["We have to hur-", "ry! The bridge"], cjk=False) == "We have to hurry! The bridge"
    assert join_lines(["Choose how the", "application looks"], cjk=False) == "Choose how the application looks"
    assert join_lines(["橋が落ちる前に、", "急いで渡ろう。"], cjk=True) == "橋が落ちる前に、急いで渡ろう。"


def test_hotkey_parsing():
    assert parse_hotkey_win("Ctrl+Alt+T") == (0x2 | 0x1, ord("T"))
    assert parse_hotkey_win("Shift+F9") == (0x4, 0x78)
    assert parse_hotkey_pynput("Ctrl+Alt+T") == "<ctrl>+<alt>+t"
    with pytest.raises(ValueError):
        parse_hotkey_win("Ctrl+Hyper+Q")


def test_touches_cut_edge():
    roi = (100, 100, 500, 400)
    assert _touches_cut_edge((101, 150, 300, 170), roi, 1920, 1080)       # cut on the left
    assert not _touches_cut_edge((150, 150, 300, 170), roi, 1920, 1080)
    assert not _touches_cut_edge((0, 150, 300, 170), (0, 100, 500, 400), 1920, 1080)  # frame edge is fine


def _worker_with(shape):
    w = Worker(Config(), (0, 0, shape[1] * 4, shape[0] * 4))
    w._s = 4
    w._prev = np.zeros(shape, np.uint8)
    return w


def test_cells_ignore_tiny_changes():
    w = _worker_with((270, 480))
    m = np.zeros((270, 480), bool)
    m[10, 10] = m[11, 10] = True              # a blinking caret: 2 px
    assert not w._cells(m).any()
    m[100:104, 200:206] = True                # a changed word
    cells = w._cells(m)
    assert cells.sum() >= 1 and cells[100 // CELL, 200 // CELL]


def test_rois_group_and_grow_to_patches():
    w = _worker_with((270, 480))
    H, W = 270 * 4, 480 * 4
    dirty = np.zeros((-(-270 // CELL), -(-480 // CELL)), bool)
    dirty[2, 3] = True
    dirty[10, 20] = True
    rois = w._rois(dirty, (H, W))
    assert len(rois) == 2                      # two separate changes -> two small areas
    assert all(r is not None for r in rois)
    # a change touching the left/top screen edge keeps its first cell
    dirty[:] = False
    dirty[0, 0] = True
    (r,) = w._rois(dirty, (H, W))
    assert r[0] == 0 and r[1] == 0 and r[2] >= CELL * 4
    # most of the screen changed -> one full-frame pass
    dirty[:] = True
    assert w._rois(dirty, (H, W)) == [None]


def test_looks_like_code():
    from screen_translator.textutil import looks_like_code

    for code in ['tracker init --board "Website redesign" --template kanban', "pip install -r requirements.txt",
                 'print("hello");', "$ npm run build", "const myValue = getValue();"]:
        assert looks_like_code(code), code
    for prose in ["We have to hurry! The bridge won't hold", "Use the iPhone and macOS apps.",
                  "Visit https://example.com for details", "Make sure you saved your work.", "well-known e-mail"]:
        assert not looks_like_code(prose), prose


def test_separate_items_and_list_markers():
    from screen_translator.layout import _LIST_MARKER, _separate_items

    assert _separate_items("Why tracking matters", "Before you begin")
    assert not _separate_items("Getting started with", "Lighthouse")
    assert not _separate_items("Privacy &", "Security")
    assert not _separate_items("Choose how the application looks on your device. Changes", "be saved")
    assert all(_LIST_MARKER.match(t) for t in ["• An account", "・項目", "1. First", "(2) Second", "- dash item"])
    assert not any(_LIST_MARKER.match(t) for t in ["-5 degrees", "1.5 million", "A rough list"])


def test_bold_rule():
    from screen_translator.layout import is_bold

    assert not is_bold(1.2, 15.0, soft=True)     # regular UI text
    assert is_bold(1.61, 17.0, soft=True)        # semibold 16 px
    assert is_bold(2.41, 25.5, soft=True)        # semibold 24 px
    assert not is_bold(1.9, 25.5, soft=True)     # regular 24 px


def test_background_estimate_with_no_plain_pixels():
    """A box that is all strokes and edges (no plain background) once crashed the whole frame."""
    from screen_translator.restore import _local_background

    img = np.zeros((60, 80, 3), np.uint8)
    img[:, ::2] = 255                         # 1-px stripes: every pixel is "light" or "dark" detail
    bg = _local_background(img, (10, 10, 66, 43), 33)
    assert bg.shape == (33, 56, 3)
