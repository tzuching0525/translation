"""Group OCR lines into translation blocks and derive each block's text style."""
from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .datatypes import LineStyle, OcrLine, TextBlock, TextStyle
from .restore import analyze_line
from .textutil import guess_lang, is_cjk_text, join_lines, script_counts

_ASCENDERS = set("bdfhklt0123456789!?/\\|()[]{}'\"#$%&@") | set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_DESCENDERS = set("gjpqy()[]{},;|@$")  # not Q: its tail barely drops below the baseline


def line_em(line: OcrLine, st: LineStyle) -> float:
    """Estimate the font size (em, in px) of a line from the height of its ink."""
    ix0, iy0, ix1, iy1 = st.ink
    halo = 2 * st.outline_px if st.outline is not None else 0.0  # the outline widens the ink
    band = st.band[1] - st.band[0] - halo
    text = line.text
    ink = (ix1 - ix0 if line.vertical else iy1 - iy0) - halo
    if line.vertical or is_cjk_text(text):
        c = script_counts(text)
        ratio = 0.82 if c["han"] == 0 else 0.9  # kana-only text is a little smaller
        em_ink = ink / ratio
        em_max = band / (ratio * 0.8)
    else:
        asc = any(ch in _ASCENDERS for ch in text)
        desc = any(ch in _DESCENDERS for ch in text)
        em_ink = ink / ((0.72 if asc else 0.53) + (0.22 if desc else 0.0))
        # The dense band is at least the x-height (~0.5 em), so it bounds the size from above.
        em_max = band / 0.45
    # Ink extents are exact when clean; the band only guards against stray pixels inflating them.
    return max(4.0, min(em_ink, em_max))


class _Item:
    __slots__ = ("line", "st", "em")

    def __init__(self, line: OcrLine, st: LineStyle):
        self.line, self.st = line, st
        self.em = line_em(line, st)

    @property
    def ink(self):
        return self.st.ink


log = logging.getLogger(__name__)
_POOL = ThreadPoolExecutor(max_workers=max(1, min(4, (os.cpu_count() or 4) // 3)), thread_name_prefix="layout")


def _analyze_safe(img_bgr: np.ndarray, line: OcrLine):
    try:
        return analyze_line(img_bgr, line)
    except Exception:  # noqa: BLE001 - one odd line must not stop the rest of the screen
        log.exception("could not analyse line %r at %s", line.text, line.rect)
        return None


def build_blocks(img_bgr: np.ndarray, lines: list[OcrLine]) -> list[TextBlock]:
    # Lines are analysed independently; OpenCV releases the GIL, so threads help.
    styles = _POOL.map(lambda ln: _analyze_safe(img_bgr, ln), lines) if len(lines) > 3 else \
        [_analyze_safe(img_bgr, ln) for ln in lines]
    items = [_Item(ln, st) for ln, st in zip(lines, styles) if st is not None]
    groups = _group_horizontal([it for it in items if not it.line.vertical])
    groups += _group_vertical([it for it in items if it.line.vertical])
    blocks = [_finalize(img_bgr, g) for g in groups]
    _harmonize_sizes(blocks)
    return blocks


def _harmonize_sizes(blocks: list[TextBlock]) -> None:
    """Give sibling labels one font size.

    Menu entries, list items or tab labels share a style, but each size estimate
    depends on which letters a label happens to contain (descenders, capitals). Blocks
    with the same colour and weight, close in size, lined up in a column or a row,
    get the median size of their group.
    """
    hs = [b for b in blocks if not b.vertical and b.style is not None]
    parent = list(range(len(hs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(hs):
        for j in range(i + 1, len(hs)):
            b = hs[j]
            sa, sb = a.style, b.style
            if (sa.bold != sb.bold or (sa.outline is None) != (sb.outline is None)
                    or (sa.shadow is None) != (sb.shadow is None)
                    or min(sa.font_px, sb.font_px) / max(sa.font_px, sb.font_px) < 0.85
                    or _color_dist(sa.fg, sb.fg) > 24):
                continue
            em = (sa.font_px + sb.font_px) / 2
            ai, bi = a.ink, b.ink
            column = abs(ai[0] - bi[0]) <= max(3.0, 0.15 * em) and abs(ai[1] - bi[1]) < 6 * em
            row = abs((ai[1] + ai[3]) / 2 - (bi[1] + bi[3]) / 2) <= 0.3 * em and \
                min(abs(ai[0] - bi[2]), abs(bi[0] - ai[2])) < 6 * em
            if column or row:
                parent[find(i)] = find(j)
    groups: dict[int, list[TextBlock]] = {}
    for i, b in enumerate(hs):
        groups.setdefault(find(i), []).append(b)
    for g in groups.values():
        if len(g) > 1:
            em = float(np.median([b.style.font_px for b in g]))
            for b in g:
                b.style.font_px = em


def _color_dist(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


def _similar_style(a: _Item, b: _Item) -> bool:
    if min(a.em, b.em) / max(a.em, b.em) < 0.75:
        return False
    if _color_dist(a.st.fg, b.st.fg) > 70:
        return False
    sa, sb = a.st.stroke_px, b.st.stroke_px
    if max(sa, sb) >= 2.5 and min(sa, sb) / max(sa, sb) < 0.6:
        return False
    return True


def _group_horizontal(items: list[_Item]) -> list[list[_Item]]:
    items = sorted(items, key=lambda it: (it.line.rect[1], it.line.rect[0]))
    blocks: list[list[_Item]] = []
    for it in items:
        best, best_gap = None, None
        for blk in blocks:
            last = blk[-1]
            if not _can_follow(blk, last, it):
                continue
            gap = it.line.rect[1] - last.line.rect[3]
            if best is None or gap < best_gap:
                best, best_gap = blk, gap
        if best is None:
            blocks.append([it])
        else:
            best.append(it)
    return blocks


def _can_follow(blk: list[_Item], a: _Item, b: _Item) -> bool:
    """Can line b continue the paragraph whose last line is a?"""
    ha, hb = a.line.height, b.line.height
    if min(ha, hb) / max(ha, hb) < 0.7:
        return False
    h = (ha + hb) / 2
    acy = (a.ink[1] + a.ink[3]) / 2
    bcy = (b.ink[1] + b.ink[3]) / 2
    pitch = bcy - acy
    if pitch < 0.5 * h or pitch > 1.5 * h:
        return False
    tol = 0.8 * h
    left = abs(a.ink[0] - b.ink[0]) <= tol
    center = abs((a.ink[0] + a.ink[2]) / 2 - (b.ink[0] + b.ink[2]) / 2) <= tol
    right = abs(a.ink[2] - b.ink[2]) <= tol
    if not (left or center or right):
        return False
    if not _similar_style(a, b):
        return False
    la, lb = guess_lang(a.line.text), guess_lang(b.line.text)
    if la != lb and "none" not in (la, lb) and {la, lb} != {"ja", "zh"}:
        return False  # e.g. "HP 120/150" above a Japanese quest line
    if _LIST_MARKER.match(b.line.text):
        return False  # a new list item
    em = (a.em + b.em) / 2
    dc = abs((a.ink[0] + a.ink[2]) - (b.ink[0] + b.ink[2])) / 2
    centred = dc <= 0.5 * em and dc < abs(a.ink[0] - b.ink[0]) and dc < abs(a.ink[2] - b.ink[2])
    if pitch <= 1.4 * em and centred:
        # Centred and tightly stacked: lettering in a speech bubble or a caption, broken
        # to fit its shape, not after each item. (Menus and lists are spaced further apart.)
        return True
    if not (is_cjk_text(a.line.text) or is_cjk_text(b.line.text)) and _separate_items(a.line.text, b.line.text):
        return False
    wa = a.ink[2] - a.ink[0]
    wb = b.ink[2] - b.ink[0]
    container = max(max(x.ink[2] - x.ink[0] for x in blk), wb)
    if is_cjk_text(a.line.text) or is_cjk_text(b.line.text):
        # Hard breaks in CJK text leave the upper line clearly short.
        return wa >= 0.5 * container
    # Latin: if b's first word would have fitted at the end of a, the break was intentional.
    words = b.line.text.split()
    if not words:
        return False
    first_w = wb * len(words[0]) / max(1, len(b.line.text))
    return wa + 0.3 * a.em + first_w >= 0.97 * container


_LIST_MARKER = re.compile(r"^\s*(?:[•・●○■□◆◇▪▫▶►✓✔※]\s*\S|[*\-–—]\s+\S|\(?\d{1,2}[.)．）]\s|\(?[a-zA-Z][.)]\s|[①-⑳])")
# Words a wrapped sentence can end a line with; the next line then continues the sentence.
_CONT_WORDS = {"a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "but", "with", "by", "at",
               "from", "as", "your", "our", "their", "its", "my", "is", "are", "was", "be", "that",
               "this", "which", "into", "than", "not", "no", "if", "when", "while", "so", "you", "we"}
_CONT_END = set(".,;:!?…-–—\"'”’)]}&+/")


def _separate_items(a: str, b: str) -> bool:
    """Short Latin lines stacked as separate items (menu entries, links, titles),
    told apart from a wrapped sentence: the upper line neither ends with punctuation
    nor with a word that needs continuing, and the lower one starts a new capitalised
    phrase."""
    a, b = a.rstrip(), b.lstrip()
    words = a.split()
    if not words or not b or len(words) > 5:
        return False
    return a[-1] not in _CONT_END and b[0].isupper() and words[-1].lower() not in _CONT_WORDS


def _group_vertical(items: list[_Item]) -> list[list[_Item]]:
    items = sorted(items, key=lambda it: -it.line.rect[2])  # right to left
    blocks: list[list[_Item]] = []
    for it in items:
        target = None
        for blk in blocks:
            a = blk[-1]
            wa, wb = a.line.width, it.line.width
            if min(wa, wb) / max(wa, wb) < 0.6:
                continue
            w = (wa + wb) / 2
            gap = a.line.rect[0] - it.line.rect[2]
            if gap < -0.3 * w or gap > 0.8 * w:
                continue
            ay0, ay1 = a.line.rect[1], a.line.rect[3]
            by0, by1 = it.line.rect[1], it.line.rect[3]
            overlap = min(ay1, by1) - max(ay0, by0)
            if overlap < 0.3 * min(ay1 - ay0, by1 - by0):
                continue
            if not _similar_style(a, it):
                continue
            target = blk
            break
        if target is None:
            blocks.append([it])
        else:
            target.append(it)
    return blocks


def _finalize(img_bgr: np.ndarray, items: list[_Item]) -> TextBlock:
    lines = [it.line for it in items]
    styles = [it.st for it in items]
    vertical = lines[0].vertical
    raw = " ".join(ln.text for ln in lines)
    cjk = is_cjk_text(raw)
    text = join_lines([ln.text for ln in lines], cjk)
    weights = np.array([max(1, len(ln.text)) for ln in lines], float)

    fg = tuple(int(v) for v in _weighted_median(np.array([s.fg for s in styles], float), weights))
    outlined = [s for s in styles if s.outline is not None]
    outline, outline_px = None, 0.0
    if len(outlined) * 2 >= len(styles):
        outline = tuple(int(v) for v in np.median(np.array([s.outline for s in outlined], float), axis=0))
        outline_px = float(np.median([s.outline_px for s in outlined]))
    shadowed = [s for s in styles if s.shadow is not None]
    shadow, shadow_off = None, (0.0, 0.0)
    if outline is None and len(shadowed) * 2 >= len(styles):
        shadow = tuple(int(v) for v in np.median(np.array([s.shadow for s in shadowed], float), axis=0))
        shadow_off = tuple(float(v) for v in np.median(np.array([s.shadow_offset for s in shadowed], float), axis=0))
    em = float(np.median([it.em for it in items]))
    stroke = float(np.median([s.stroke_px for s in styles]))
    bold = is_bold(stroke, em, sum(s.stroke_soft for s in styles) * 2 >= len(styles))

    if vertical:
        centers = [(s.ink[0] + s.ink[2]) / 2 for s in styles]
        pitch = float(np.median(np.abs(np.diff(centers)))) if len(centers) > 1 else 0.0
        align = "top"
    else:
        centers = [(s.ink[1] + s.ink[3]) / 2 for s in styles]
        pitch = float(np.median(np.diff(centers))) if len(centers) > 1 else 0.0
        align = _alignment(img_bgr, items, em)

    style = TextStyle(fg=fg, outline=outline, outline_px=outline_px, shadow=shadow,
                      shadow_offset=shadow_off, font_px=em, bold=bold, align=align, pitch=pitch)
    return TextBlock(lines=lines, styles=styles, vertical=vertical, text=text,
                     lang=guess_lang(text), style=style)


def is_bold(stroke: float, em: float, soft: bool) -> bool:
    if soft:
        # Hinting snaps regular stems to ~1.0-1.25 px at UI sizes and ~0.075 em above them;
        # semibold measures 1.14-1.3x that, bold 1.6x.
        return stroke / max(1.25, 0.075 * em) >= 1.12
    # Whole-pixel estimate (outlined or shadowed text): regular 0.04-0.072 em, bold 0.083-0.12.
    return stroke / em > 0.08 and stroke >= 1.8


def _weighted_median(vals: np.ndarray, w: np.ndarray) -> np.ndarray:
    out = []
    for c in range(vals.shape[1]):
        order = np.argsort(vals[:, c])
        cw = np.cumsum(w[order])
        out.append(vals[order[np.searchsorted(cw, cw[-1] / 2)], c])
    return np.array(out)


def _alignment(img_bgr: np.ndarray, items: list[_Item], em: float) -> str:
    if len(items) > 1:
        lefts = [it.ink[0] for it in items]
        rights = [it.ink[2] for it in items]
        mids = [(it.ink[0] + it.ink[2]) / 2 for it in items]
        spread = {"left": np.ptp(lefts), "center": np.ptp(mids), "right": np.ptp(rights)}
        best = min(spread.values())
        for k in ("left", "center", "right"):
            if spread[k] <= best + 2:
                return k
    return "center" if _inside_symmetric_container(img_bgr, items[0], em) else "left"


def _inside_symmetric_container(img_bgr: np.ndarray, it: _Item, em: float) -> bool:
    """A single line with equal free space on both sides up to an edge (a button, a tab, a title bar)."""
    H, W = img_bgr.shape[:2]
    x0, y0, x1, y1 = it.ink
    bg = np.array(it.st.bg[::-1], np.int16)
    limit = int(5 * em)

    def scan(row: np.ndarray, start: int, step: int):
        x, n = start, 0
        while 0 <= x < W and n < limit:
            if np.abs(row[x] - bg).max() > 30:
                return n
            x += step
            n += 1
        return None

    # Rows across the line vote. A speech bubble's tail or a bridge to the next bubble leaves
    # some rows open on one side; those have no say.
    votes = []
    for f in (0.1, 0.3, 0.5, 0.7, 0.9):
        y = int(y0 + f * (y1 - y0))
        if not 0 <= y < H:
            continue
        row = img_bgr[y].astype(np.int16)
        left, right = scan(row, x0 - 2, -1), scan(row, x1 + 1, 1)
        if left is None or right is None or left + right < 4:
            continue
        votes.append(abs(left - right) <= max(3.0, 0.2 * (left + right)))
    return bool(votes) and 2 * sum(votes) > len(votes)
