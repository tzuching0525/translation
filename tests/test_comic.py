"""Speech bubbles: tightly spaced lettering, OCR boxes overlapping the neighbouring lines,
outlines and artwork right next to the text. The translation must stay where the original was."""
import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPen

from screen_translator.datatypes import OcrLine, rect_union
from screen_translator.layout import build_blocks, line_em
from screen_translator.render import Renderer, default_font_family
from screen_translator.restore import analyze_line, block_region

EM = 14


def _canvas(w, h, draw):
    """Paint with QPainter onto a textured background; returns a BGR image."""
    rng = np.random.default_rng(1)
    bg = np.empty((h, w, 4), np.uint8)
    bg[..., :3] = rng.integers(90, 170, (h, w, 3), dtype=np.uint8)  # painted artwork
    bg[..., 3] = 255
    img = QImage(bg.data, w, h, 4 * w, QImage.Format.Format_ARGB32)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    draw(p)
    p.end()
    return np.ascontiguousarray(bg[..., :3])


def _font(family, px, bold=False):
    f = QFont(family)
    f.setPixelSize(px)
    f.setBold(bold)
    return f


def _bubble(p, rect):
    p.setPen(QPen(QColor(20, 20, 20), 2))
    p.setBrush(QColor(255, 255, 255))
    p.drawEllipse(rect)


def _line(text, x0, y0, x1, y1):
    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    return OcrLine(text=text, quad=quad, score=1.0)


def _tight_bubble(qapp, texts, family):
    """Three centred lines, 17 px apart, in an ellipse. The OCR boxes are 22 px tall and sit
    3 px high, like PP-OCR's on small lettering: each overlaps the next line."""
    font = _font(family, EM)
    fm = QFontMetricsF(font)
    cx, top, pitch = 160, 60, 17
    boxes = []

    def draw(p):
        _bubble(p, QRectF(40, 20, 240, 120))
        p.setFont(font)
        p.setPen(QColor(15, 15, 15))
        for i, t in enumerate(texts):
            w = fm.horizontalAdvance(t)
            base = top + i * pitch + fm.ascent()
            p.drawText(QPointF(cx - w / 2, base), t)
            y_mid = base - (fm.ascent() - fm.descent()) / 2
            boxes.append((t, int(cx - w / 2) - 2, int(y_mid - 14), int(cx + w / 2) + 2, int(y_mid + 8)))

    img = _canvas(320, 160, draw)
    return img, [_line(*b) for b in boxes]


def test_overlapping_line_boxes_measure_own_glyphs(qapp):
    img, lines = _tight_bubble(qapp, ["あれ、しまった", "また窓を開けたまま", "寝ちゃったみたい"], default_font_family("ja"))
    for a, b in zip(lines, lines[1:]):
        assert a.rect[3] > b.rect[1]  # the boxes overlap
    for ln in lines:
        st = analyze_line(img, ln)
        assert st is not None
        ink_h = st.ink[3] - st.ink[1]
        assert ink_h <= 1.05 * EM, (ln.text, st.ink)
        assert abs(line_em(ln, st) - EM) <= 0.2 * EM, (ln.text, line_em(ln, st))


def test_tight_bubble_is_one_block(qapp):
    img, lines = _tight_bubble(qapp, ["あれ、しまった", "また窓を開けたまま", "寝ちゃったみたい"], default_font_family("ja"))
    blocks = build_blocks(img, lines)
    assert len(blocks) == 1
    assert blocks[0].style.align == "center"
    assert abs(blocks[0].style.font_px - EM) <= 0.2 * EM


def test_centred_latin_lettering_is_one_block(qapp):
    # "Contest!" starts with a capital and would fit after "The Potion": in a UI that would be
    # two separate items, but centred tight lettering is one sentence broken for the bubble.
    img, lines = _tight_bubble(qapp, ["The Potion", "Contest!"], default_font_family("en"))
    blocks = build_blocks(img, lines)
    assert len(blocks) == 1
    assert blocks[0].text == "The Potion Contest!"


def test_outline_beside_text_is_not_ink(qapp):
    # A bubble outline runs right past the first glyph, through the OCR box's margin.
    font = _font(default_font_family("ja"), 18)
    fm = QFontMetricsF(font)

    def draw(p):
        p.fillRect(0, 0, 300, 120, QColor(255, 255, 255))
        p.setPen(QPen(QColor(20, 20, 20), 2))
        p.drawLine(QPointF(57, 0), QPointF(57, 120))
        p.setFont(font)
        p.setPen(QColor(15, 15, 15))
        p.drawText(QPointF(62, 50 + fm.ascent()), "コンテスト")

    img = _canvas(300, 120, draw)
    w = fm.horizontalAdvance("コンテスト")
    ln = _line("コンテスト", 60, 46, int(62 + w + 2), 50 + 22)
    st = analyze_line(img, ln)
    assert st.ink[0] >= 60, st.ink
    assert st.ink[3] - st.ink[1] <= 20, st.ink


def test_single_line_in_bubble_with_bridge_is_centred(qapp):
    # A bridge to the next bubble leaves the middle row open on the right.
    font = _font(default_font_family("en"), 16)
    fm = QFontMetricsF(font)

    def draw(p):
        _bubble(p, QRectF(40, 20, 150, 60))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255))
        p.drawRect(QRectF(170, 45, 120, 10))
        p.setFont(font)
        p.setPen(QColor(15, 15, 15))
        w = fm.horizontalAdvance("...but?")
        p.drawText(QPointF(115 - w / 2, 50 + (fm.ascent() - fm.descent()) / 2), "...but?")

    img = _canvas(300, 100, draw)
    w = fm.horizontalAdvance("...but?")
    blocks = build_blocks(img, [_line("...but?", int(115 - w / 2) - 2, 38, int(115 + w / 2) + 2, 62)])
    assert blocks[0].style.align == "center"


@pytest.mark.parametrize("translation", ["我們可以看到它", "我覺得我已經睡著了，窗戶還開著，外面的風好大好大，怎麼辦呢？"])
def test_translation_stays_in_the_original_box(qapp, translation):
    img, lines = _tight_bubble(qapp, ["あの魔法薬", "コンテスト！"], default_font_family("ja"))
    blocks = build_blocks(img, lines)
    b = blocks[0]
    b.translation = translation
    Renderer("zh-TW").draw(img, [b])
    box = block_region(b, (img.shape[1], img.shape[0]))
    if b.room is not None:
        box = rect_union(box, b.room)
    d = b.drawn
    assert d is not None
    # Drawn = glyph extents plus a margin for anti-aliasing; it must not leave the block.
    assert d[0] >= box[0] and d[1] >= box[1] and d[2] <= box[2] and d[3] <= box[3], (d, box)
    # The layout itself fits: no line wider than the block, no more height than the original.
    font, fm, out, lh = Renderer("zh-TW")._layout_horizontal(b)
    x0, y0, x1, y1 = b.rect
    assert max(fm.horizontalAdvance(t) for t in out) <= (x1 - x0) + 1
    assert font.pixelSize() + (len(out) - 1) * lh <= (b.ink[3] - b.ink[1]) + 0.6 * b.style.font_px + 1
