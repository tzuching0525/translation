"""Plain data structures shared by the pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# (x0, y0, x1, y1) in pixels, x1/y1 exclusive.
Rect = tuple[int, int, int, int]
Color = tuple[int, int, int]  # RGB


def rect_union(a: Rect, b: Rect) -> Rect:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def rect_intersects(a: Rect, b: Rect) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def rect_pad(r: Rect, pad: int, bounds: Optional[tuple[int, int]] = None) -> Rect:
    x0, y0, x1, y1 = r[0] - pad, r[1] - pad, r[2] + pad, r[3] + pad
    if bounds is not None:
        w, h = bounds
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    return (x0, y0, x1, y1)


@dataclass
class OcrLine:
    """One text line (or one vertical column) found by OCR."""

    text: str
    quad: np.ndarray  # (4, 2) float32 corners, clockwise from top-left
    score: float

    @property
    def rect(self) -> Rect:
        xs, ys = self.quad[:, 0], self.quad[:, 1]
        return (int(np.floor(xs.min())), int(np.floor(ys.min())),
                int(np.ceil(xs.max())), int(np.ceil(ys.max())))

    @property
    def width(self) -> int:
        r = self.rect
        return r[2] - r[0]

    @property
    def height(self) -> int:
        r = self.rect
        return r[3] - r[1]

    @property
    def vertical(self) -> bool:
        # A column of top-to-bottom text: clearly taller than wide and more than one glyph.
        return self.height > 1.5 * self.width and len(self.text.strip()) > 1

    @property
    def thickness(self) -> int:
        """Size across the reading direction (line height, or column width)."""
        return self.width if self.vertical else self.height


@dataclass
class LineStyle:
    """Appearance of one OCR line measured from its pixels."""

    mask: np.ndarray            # bool mask of text pixels, shape of `rect`
    rect: Rect                  # region the mask covers
    fg: Color                   # glyph fill colour
    bg: Color                   # dominant background colour around the line
    outline: Optional[Color]    # stroke colour if the glyphs are outlined
    outline_px: float
    shadow: Optional[Color]     # drop-shadow colour, if any
    shadow_offset: tuple[int, int]
    ink: Rect                   # tight bounds of the glyph pixels
    band: tuple[int, int]       # dense core of the line across the reading direction
                                # (x-height zone for Latin; y-range, or x-range if vertical)
    stroke_px: float            # typical glyph stroke width
    bg_flat: bool               # background around the line is a single colour
    stroke_soft: bool = False   # stroke_px is a sub-pixel estimate from anti-aliased coverage


@dataclass
class TextStyle:
    """Appearance chosen for drawing a translated block."""

    fg: Color
    outline: Optional[Color] = None
    outline_px: float = 0.0
    shadow: Optional[Color] = None
    shadow_offset: tuple[float, float] = (0.0, 0.0)
    font_px: float = 16.0
    bold: bool = False
    align: str = "left"          # left | center | right
    pitch: float = 0.0           # distance between line centres (columns for vertical text)


@dataclass
class TextBlock:
    """A group of lines that is translated as one unit (a paragraph, a label, a speech bubble)."""

    lines: list[OcrLine]
    styles: list[LineStyle]
    vertical: bool = False
    text: str = ""
    lang: str = "none"
    translation: Optional[str] = None
    style: Optional[TextStyle] = None
    room: Optional[Rect] = None     # free area the translation may grow into (set by the pipeline)
    drawn: Optional[Rect] = None    # where the renderer actually drew (set by the renderer)

    @property
    def rect(self) -> Rect:
        r = self.lines[0].rect
        for ln in self.lines[1:]:
            r = rect_union(r, ln.rect)
        return r

    @property
    def ink(self) -> Rect:
        r = self.styles[0].ink
        for st in self.styles[1:]:
            r = rect_union(r, st.ink)
        return r


@dataclass
class Patch:
    """A rectangle of the screen to cover, already containing restored background and new text."""

    rect: Rect                   # where it goes, in capture-image pixels
    rgba: np.ndarray             # (h, w, 4) uint8, RGBA
    source: str = ""
    translation: str = ""
    key: str = field(default="")
    text_rect: Optional[Rect] = None  # the original text's box (inside rect)
