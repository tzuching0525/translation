from PySide6.QtGui import QFontMetricsF

from screen_translator.render import Renderer


def test_wrap_keeps_punctuation_off_line_start(qapp):
    r = Renderer("zh-TW")
    fm = QFontMetricsF(r._font(20, False))
    text = "我們得快點！橋撐不了多久了，守衛就在我們身後。"
    for width in range(120, 400, 7):
        lines = r._wrap(text, fm, width)
        assert "".join(lines) == text
        assert all(not ln.startswith(("，", "。", "！")) for ln in lines), lines


def test_wrap_keeps_latin_words_whole(qapp):
    r = Renderer("en")
    fm = QFontMetricsF(r._font(16, False))
    lines = r._wrap("The bridge won't hold much longer", fm, 120)
    assert " ".join(lines) == "The bridge won't hold much longer"


def test_avoid_orphan(qapp):
    r = Renderer("zh-TW")
    fm = QFontMetricsF(r._font(20, False))
    text = "我們得快點！橋撐不了多久了，守衛就在我們身後。"
    width = fm.horizontalAdvance(text[:21]) + 1
    greedy = r._wrap(text, fm, width)
    balanced = r._avoid_orphan(text, fm, width, greedy)
    assert len(balanced) == len(greedy)
    assert fm.horizontalAdvance(balanced[-1]) >= 0.35 * fm.horizontalAdvance(balanced[0])
