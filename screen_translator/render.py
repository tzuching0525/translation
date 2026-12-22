"""Draw translated text into the restored image so it matches the original look.

Uses Qt's text engine (QPainter on a QImage), which works off the GUI thread
and falls back to other installed fonts for missing glyphs.
"""
from __future__ import annotations

import re
import sys
from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QImage, QPainter,
                           QPainterPath, QPen)

from .datatypes import TextBlock, TextStyle, rect_union
from .restore import block_region
from .textutil import lang_family

# Characters that must not start a line / end a line (kinsoku shori).
_NO_START = set("，。、．,.!！?？:：;；)）]］}｝」』】〉》〕…‥ー～%’”ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ")
_NO_END = set("(（[［{｛「『【〈《〔‘“")
# Vertical text: punctuation drawn in the top-right quadrant, and glyphs rotated 90°.
_V_SHIFT = set("，。、．,.")
_V_ROTATE = set("（）()「」『』【】〈〉《》〔〕[]［］{}｛｝…‥—―－-~～ーｰ<>＜＞:：;；")
_TOKEN_RE = re.compile(r"[A-Za-z0-9À-ÿ][A-Za-z0-9À-ÿ'’\-./%+#&]*|\s+|.", re.S)

_FONT_DEFAULTS = {
    "win32": {"zh-TW": "Microsoft JhengHei UI", "zh-CN": "Microsoft YaHei UI", "ja": "Yu Gothic UI",
              "ko": "Malgun Gothic", "*": "Segoe UI"},
    "darwin": {"zh-TW": "PingFang TC", "zh-CN": "PingFang SC", "ja": "Hiragino Sans",
               "ko": "Apple SD Gothic Neo", "*": "Helvetica Neue"},
    "linux": {"zh-TW": "Noto Sans CJK TC", "zh-CN": "Noto Sans CJK SC", "ja": "Noto Sans CJK JP",
              "ko": "Noto Sans CJK KR", "*": "Noto Sans"},
}


def default_font_family(target: str) -> str:
    table = _FONT_DEFAULTS.get(sys.platform, _FONT_DEFAULTS["linux"])
    if target in table:
        return table[target]
    fam = lang_family(target)
    if fam == "zh":
        return table["zh-TW"]
    return table.get(fam, table["*"])


def is_cjk_lang(code: str) -> bool:
    return lang_family(code) in {"zh", "ja", "ko"}


class Renderer:
    def __init__(self, target_lang: str, font_family: Optional[str] = None, min_font_px: float = 9.0):
        self.target = target_lang
        self.family = font_family or default_font_family(target_lang)
        self.cjk = is_cjk_lang(target_lang)
        self.min_px = min_font_px

    # ------------------------------------------------------------ public
    def draw(self, img_bgr: np.ndarray, blocks: list[TextBlock]) -> np.ndarray:
        """Return img with every block's translation drawn on it."""
        h, w = img_bgr.shape[:2]
        bgra = np.empty((h, w, 4), np.uint8)
        bgra[..., :3] = img_bgr
        bgra[..., 3] = 255
        qimg = QImage(bgra.data, w, h, 4 * w, QImage.Format.Format_ARGB32)
        p = QPainter(qimg)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        try:
            for b in blocks:
                if not b.translation or b.style is None:
                    continue
                r = block_region(b, (w, h))
                if b.room is not None:
                    r = rect_union(r, b.room)
                p.save()
                p.setClipRect(QRectF(r[0], r[1], r[2] - r[0], r[3] - r[1]))
                b.drawn = None
                if b.vertical and self.cjk:
                    self._draw_vertical(p, b)
                else:
                    self._draw_horizontal(p, b)
                if b.drawn is not None:  # the overlay patch must cover all of it
                    d = b.drawn
                    b.drawn = (max(d[0], r[0]), max(d[1], r[1]), min(d[2], r[2]), min(d[3], r[3]))
                p.restore()
        finally:
            p.end()
        return bgra[..., :3].copy()

    # ------------------------------------------------------------ fonts
    def _font(self, px: float, bold: bool) -> QFont:
        f = QFont(self.family)
        f.setPixelSize(max(1, int(round(px))))
        f.setWeight(QFont.Weight.Bold if bold else QFont.Weight.Normal)
        f.setHintingPreference(QFont.HintingPreference.PreferVerticalHinting)
        return f

    # ------------------------------------------------------------ horizontal
    def _wrap(self, text: str, fm: QFontMetricsF, width: float) -> list[str]:
        """Greedy line breaking: Latin words stay whole, CJK breaks anywhere, with kinsoku."""
        lines: list[str] = []
        cur: list[str] = []
        for tok in _TOKEN_RE.findall(text):
            if tok.isspace():
                if cur and cur[-1] != " ":
                    cur.append(" ")
                continue
            if cur and fm.horizontalAdvance("".join(cur + [tok]).rstrip()) > width:
                carry: list[str] = []
                while cur and cur[-1] == " ":
                    cur.pop()
                # Punctuation may not start a line and an opening bracket may not end one:
                # push the previous token down together with it.
                if (tok[0] in _NO_START or (cur and cur[-1][-1] in _NO_END)) and len(cur) > 1:
                    carry = [cur.pop()]
                lines.append("".join(cur).strip())
                cur = carry + [tok]
            else:
                cur.append(tok)
        if "".join(cur).strip():
            lines.append("".join(cur).strip())
        return lines or [""]

    def _layout_horizontal(self, b: TextBlock):
        st = b.style
        assert st is not None
        x0, y0, x1, y1 = b.rect
        ix0, iy0, ix1, iy1 = b.ink
        n_orig = len(b.lines)
        width = (x1 - x0) - 2 if st.align == "center" else (x1 - ix0)
        avail_h = (y1 - y0) if n_orig == 1 else (iy1 - iy0) + 0.6 * st.font_px
        start = st.font_px * (0.95 if self.cjk else 1.0)
        hard = min(start, max(6.0, 0.35 * start))  # smallest size; the text stays inside its box
        text = b.translation or ""
        if n_orig == 1 and b.room is not None:
            # A label whose translation is much longer: rather than shrinking it a lot, let it
            # run into the free space to its right. A little longer just gets a bit smaller,
            # so it stays where the original was.
            need = QFontMetricsF(self._font(start, st.bold)).horizontalAdvance(text) + 1
            if 0.8 * need > width:
                free = (b.room[2] - b.room[0] - 2) if st.align == "center" else (b.room[2] - ix0)
                width = max(width, min(need, free))
        px = start
        while True:
            font = self._font(px, st.bold)
            fm = QFontMetricsF(font)
            lines = self._wrap(text, fm, width)
            scale = px / start
            lh = st.pitch * scale if st.pitch > 0 else px * 1.25
            lh = max(lh, px * 1.15)
            # No more lines than the original always fits. Otherwise compare glyph extents
            # (not the font's line box, which is ~1.3 em and taller than an OCR box).
            total = px + (len(lines) - 1) * lh
            widest = max(fm.horizontalAdvance(ln) for ln in lines)  # a long word cannot wrap
            if ((len(lines) <= max(1, n_orig) or total <= avail_h + 1) and widest <= width + 1) or px <= hard:
                break
            px = max(hard, px * 0.92)
        if st.align == "center" and len(lines) < n_orig:
            lines = self._balance(text, fm, width, lines, b)
        return font, fm, self._avoid_orphan(text, fm, width, lines), lh

    def _balance(self, text: str, fm: QFontMetricsF, width: float, lines: list[str], b: TextBlock) -> list[str]:
        """Centred lettering (a speech bubble, a caption) that now needs fewer lines: wrap it to
        lines about as wide as the original ones, so the block keeps the original's shape."""
        widths = [s.ink[2] - s.ink[0] for s in b.styles]
        avg = sum(widths) / len(widths)
        want = min(len(b.lines), max(len(lines), round(fm.horizontalAdvance(text) / max(1.0, avg))))
        if want <= len(lines):
            return lines
        lo, hi, best = 0.3 * width, width, lines
        for _ in range(12):
            mid = (lo + hi) / 2
            trial = self._wrap(text, fm, mid)
            if len(trial) <= want:
                best, hi = trial, mid
            else:
                lo = mid
        return best

    def _avoid_orphan(self, text: str, fm: QFontMetricsF, width: float, lines: list[str]) -> list[str]:
        """Even out the lines, keeping their number: narrow the measure as far as it goes.

        Two or three lines always (a short text reads better balanced: "這場魔藥 / 比賽！",
        not "這場魔藥比 / 賽！"); longer paragraphs only if the last line is a stub."""
        if len(lines) < 2:
            return lines
        if len(lines) > 3 and fm.horizontalAdvance(lines[-1]) >= 0.35 * fm.horizontalAdvance(lines[0]):
            return lines
        lo, hi, best = width * 0.5, width, lines
        for _ in range(10):
            mid = (lo + hi) / 2
            trial = self._wrap(text, fm, mid)
            if len(trial) == len(lines):
                best, hi = trial, mid
            else:
                lo = mid
        return best

    def _draw_horizontal(self, p: QPainter, b: TextBlock) -> None:
        st = b.style
        assert st is not None
        font, fm, lines, lh = self._layout_horizontal(b)
        ix0, iy0, ix1, iy1 = b.ink
        centers = [(s.ink[1] + s.ink[3]) / 2 for s in b.styles]
        if len(lines) == len(centers):
            ys = centers
        elif len(centers) == 1 or st.align == "center":
            mid = (iy0 + iy1) / 2
            first = mid - (len(lines) - 1) * lh / 2
            ys = [first + i * lh for i in range(len(lines))]
        else:
            ys = [centers[0] + i * lh for i in range(len(lines))]
        p.setFont(font)
        box = None
        for line, cy in zip(lines, ys):
            adv = fm.horizontalAdvance(line)
            if st.align == "center":
                x = (ix0 + ix1) / 2 - adv / 2
            elif st.align == "right":
                x = ix1 - adv
            else:
                x = ix0
            baseline = cy + (fm.ascent() - fm.descent()) / 2
            self._text(p, QPointF(x, baseline), line, font, st)
            r = (x, baseline - fm.ascent(), x + adv, baseline + fm.descent())
            box = r if box is None else (min(box[0], r[0]), min(box[1], r[1]), max(box[2], r[2]), max(box[3], r[3]))
        if box is not None:
            b.drawn = self._grow_for_effects(box, st)

    # ------------------------------------------------------------ vertical
    def _columns(self, text: str, per_col: int) -> list[str]:
        cols: list[str] = []
        cur = ""
        for ch in text.replace(" ", ""):
            if len(cur) >= per_col and ch not in _NO_START:
                cols.append(cur)
                cur = ""
            cur += ch
        if cur:
            cols.append(cur)
        return cols

    def _draw_vertical(self, p: QPainter, b: TextBlock) -> None:
        st = b.style
        assert st is not None
        x0, y0, x1, y1 = b.rect
        ix0, iy0, ix1, iy1 = b.ink
        text = b.translation or ""
        start = st.font_px * 0.95
        hard = min(start, max(6.0, 0.35 * start))  # smallest size; the text stays inside its box
        avail_w = x1 - x0
        avail_h = max(iy1, y1) - iy0  # the columns start at the top of the original ink
        px = start
        while True:
            cell = px * 1.04
            per_col = max(1, int(avail_h // cell))
            cols = self._columns(text, per_col)
            pitch = (st.pitch * px / start) if st.pitch > 0 else px * 1.3
            need_w = (len(cols) - 1) * pitch + px
            if need_w <= avail_w * 1.05 or px <= hard:
                break
            px = max(hard, px * 0.92)
        font = self._font(px, st.bold)
        fm = QFontMetricsF(font)
        p.setFont(font)
        # Keep the column group centred where the original columns were.
        group_w = (len(cols) - 1) * pitch
        right_cx = (ix0 + ix1) / 2 + group_w / 2
        # ...but never outside the original box.
        right_cx = max(min(right_cx, max(x1, ix1) - px / 2), min(x0, ix0) + group_w + px / 2)
        top = iy0
        longest = max((len(c) for c in cols), default=0)
        b.drawn = self._grow_for_effects(
            (right_cx - group_w - px / 2, top, right_cx + px / 2, top + longest * cell), st)
        for ci, col in enumerate(cols):
            cx = right_cx - ci * pitch
            for ri, ch in enumerate(col):
                cell_top = top + ri * cell
                cy = cell_top + cell / 2
                adv = fm.horizontalAdvance(ch)
                if ch in _V_ROTATE:
                    # Rotate 90° and centre the glyph's ink in its cell.
                    br = fm.tightBoundingRect(ch)
                    p.save()
                    p.translate(cx, cy)
                    p.rotate(90)
                    self._text(p, QPointF(-br.center().x(), -br.center().y()), ch, font, st)
                    p.restore()
                elif ch in _V_SHIFT:
                    # Comma / full stop sit in the top-right corner of their cell.
                    br = fm.tightBoundingRect(ch)
                    pos = QPointF(cx + 0.12 * px - br.left(), cell_top + 0.08 * px - br.top())
                    self._text(p, pos, ch, font, st)
                else:
                    base = cy + (fm.ascent() - fm.descent()) / 2
                    self._text(p, QPointF(cx - adv / 2, base), ch, font, st)

    # ------------------------------------------------------------ glyphs
    @staticmethod
    def _grow_for_effects(box, st: TextStyle):
        m = 2.0
        if st.outline is not None:
            m += st.outline_px
        if st.shadow is not None:
            m += max(abs(st.shadow_offset[0]), abs(st.shadow_offset[1]))
        return (int(np.floor(box[0] - m)), int(np.floor(box[1] - m)),
                int(np.ceil(box[2] + m)), int(np.ceil(box[3] + m)))

    def _text(self, p: QPainter, pos: QPointF, s: str, font: QFont, st: TextStyle) -> None:
        fg = QColor(*st.fg)
        if st.shadow is not None:
            p.setPen(QColor(*st.shadow))
            dx, dy = st.shadow_offset
            p.drawText(QPointF(pos.x() + dx, pos.y() + dy), s)
        if st.outline is not None and st.outline_px > 0:
            path = QPainterPath()
            path.addText(pos, font, s)
            pen = QPen(QColor(*st.outline), 2 * st.outline_px, Qt.PenStyle.SolidLine,
                       Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            p.strokePath(path, pen)
            p.fillPath(path, fg)
        else:
            p.setPen(fg)
            p.drawText(pos, s)
