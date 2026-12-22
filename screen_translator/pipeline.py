"""One pass over a captured frame: OCR -> blocks -> translate -> erase -> redraw -> patches."""
from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

from .datatypes import Patch, Rect, TextBlock, rect_union
from .layout import build_blocks
from .ocr import OcrEngine
from .render import Renderer
from .restore import block_region, build_text_mask, erase_blocks
from .textutil import should_translate
from .translate import CachedTranslator

log = logging.getLogger(__name__)

PARTIAL_EVERY_S = 0.15  # while a screen is being translated, show what is done this often at most


@dataclass
class PipelineResult:
    blocks: list[TextBlock]
    patches: list[Patch]
    roi: Optional[Rect]
    composite: Optional[np.ndarray] = None
    timings: dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None


class Pipeline:
    def __init__(self, ocr: OcrEngine, translator: CachedTranslator, renderer: Renderer,
                 source: str = "auto", target: str = "zh-TW"):
        self.ocr = ocr
        self.translator = translator
        self.renderer = renderer
        self.source = source
        self.target = target

    def _engine_source(self, lang: str) -> str:
        if self.source != "auto":
            return self.source
        return lang if lang in ("en", "ja", "ko", "zh") else "auto"

    def run(self, frame_bgr: np.ndarray, roi: Optional[Rect] = None, keep_composite: bool = False,
            on_partial: Optional[Callable[[list[Patch]], None]] = None) -> PipelineResult:
        """OCR, translate and redraw a frame (or the roi of it).

        on_partial(patches) is called with the blocks translated so far while the rest are
        still being translated, so they can be shown at once. The result has all of them.
        """
        t = {"start": time.perf_counter()}
        lines = self.ocr.recognize(frame_bgr, roi)
        t["ocr"] = time.perf_counter()
        blocks = build_blocks(frame_bgr, lines)
        t["layout"] = time.perf_counter()

        n_ja = sum(1 for b in blocks if b.lang == "ja")
        n_zh = sum(1 for b in blocks if b.lang == "zh")
        han_as_ja = n_ja > 0 and n_ja >= 0.3 * (n_ja + n_zh)
        todo = [b for b in blocks if should_translate(b.text, b.lang, self.source, self.target, han_as_ja)]
        items = [(b.text, self._engine_source("ja" if (b.lang == "zh" and han_as_ja) else b.lang)) for b in todo]
        text_mask: list[np.ndarray] = []   # every glyph on screen, built once when first needed

        def render(shown: list[TextBlock]) -> tuple[list[Patch], np.ndarray]:
            if not text_mask:
                text_mask.append(build_text_mask(frame_bgr.shape[:2], [s for b in blocks for s in b.styles]))
            return self._render(frame_bgr, shown, blocks, text_mask[0])

        ready: dict[int, str] = {}
        seen: set[int] = set()
        last_partial = [0.0]

        def on_ready(idx: list[int], res: list[Optional[str]]) -> None:
            seen.update(idx)
            for i, tr in zip(idx, res):
                if tr and _norm(tr) != _norm(todo[i].text):
                    ready[i] = tr
            now = time.perf_counter()
            # When the last ones are in, the full result follows at once: no preview needed.
            # Otherwise show what is ready, a few times a second.
            if len(seen) >= len(todo) or now - last_partial[0] < PARTIAL_EVERY_S or not ready:
                return
            last_partial[0] = now
            shown = []
            for i, tr in sorted(ready.items()):
                todo[i].translation = tr
                shown.append(todo[i])
            on_partial(render(shown)[0])

        results = self.translator.translate(items, self.target, on_ready if on_partial else None) if items else []
        t["translate"] = time.perf_counter()

        shown: list[TextBlock] = []
        for b, tr in zip(todo, results):
            b.translation = None
            if tr and _norm(tr) != _norm(b.text):
                b.translation = tr
                shown.append(b)

        patches: list[Patch] = []
        composite = None
        if shown or keep_composite:
            patches, composite = render(shown)
        t["render"] = time.perf_counter()

        timings = {
            "ocr": t["ocr"] - t["start"],
            "layout": t["layout"] - t["ocr"],
            "translate": t["translate"] - t["layout"],
            "render": t["render"] - t["translate"],
            "total": t["render"] - t["start"],
        }
        return PipelineResult(blocks=blocks, patches=patches, roi=roi,
                              composite=composite if keep_composite else None,
                              timings=timings, error=self.translator.last_error if items else None)

    def _render(self, frame_bgr: np.ndarray, shown: list[TextBlock], blocks: list[TextBlock],
                all_text: np.ndarray) -> tuple[list[Patch], np.ndarray]:
        """Erase the shown blocks, draw their translations and cut out one patch per block."""
        H, W = frame_bgr.shape[:2]
        for b in shown:
            b.room = _free_room(b, blocks, frame_bgr)
        restored = erase_blocks(frame_bgr, shown, all_text)
        composite = self.renderer.draw(restored, shown)
        patches: list[Patch] = []
        for b in shown:
            region = block_region(b, (W, H))
            if b.drawn is not None:
                region = rect_union(region, b.drawn)
            x0, y0, x1, y1 = region
            rgba = cv2.cvtColor(composite[y0:y1, x0:x1], cv2.COLOR_BGR2RGBA)
            key = hashlib.md5(f"{x0},{y0},{x1},{y1}|{b.text}|{b.translation}".encode()).hexdigest()
            patches.append(Patch(rect=(x0, y0, x1, y1), rgba=rgba, source=b.text,
                                 translation=b.translation or "", key=key, text_rect=b.rect))
        return patches, composite


def _norm(s: str) -> str:
    return "".join(s.split()).lower()


def _free_room(b: TextBlock, blocks: list[TextBlock], img: np.ndarray) -> Optional[Rect]:
    """Space a one-line label may grow into, up to the next text, a border or a change of
    background (a box edge, a button, a speech bubble's outline): to the right of a
    left-aligned label, equally on both sides of a centred one."""
    if b.vertical or len(b.lines) != 1 or b.style is None or b.style.align not in ("left", "center"):
        return None
    x0, y0, x1, y1 = b.rect
    em = b.style.font_px
    reach = max(0.8 * (x1 - x0), 3 * em)
    right = _free_run(img, (y0, y1), x1, min(img.shape[1], x1 + reach), em)
    left = _free_run(img, (y0, y1), x0, max(0, x0 - reach), em) if b.style.align == "center" else 0.0
    for o in blocks:
        if o is b:
            continue
        ox0, oy0, ox1, oy1 = o.rect
        if oy0 < y1 and oy1 > y0:  # on the same row
            if ox0 >= x1 - 2:
                right = min(right, ox0 - 0.5 * em - x1)
            elif ox1 <= x0 + 2:
                left = min(left, x0 - ox1 - 0.5 * em)
    if b.style.align == "center":
        g = int(min(left, right))
        return (x0 - g, y0, x1 + g, y1) if g > 0 else None
    r = int(right)
    return (x0, y0, x1 + r, y1) if r > 0 else None


def _free_run(img: np.ndarray, rows: tuple[int, int], start: int, stop: float, em: float) -> float:
    """How far the background beside a line stays unchanged, scanning from x=start towards stop."""
    y0, y1 = rows
    stop = int(stop)
    if abs(stop - start) <= 3 or y1 <= y0:
        return 0.0
    strip = img[y0:y1, start:stop] if stop > start else img[y0:y1, stop:start][:, ::-1]
    strip = strip.astype(np.int16)
    ref = np.median(strip[:, :3].reshape(-1, 3), axis=0)
    changed = (np.abs(strip - ref).max(axis=2) > 40).mean(axis=0) > 0.5
    hit = np.flatnonzero(changed)
    free = float(abs(stop - start))
    if hit.size:
        free = min(free, hit[0] - 0.3 * em)
    return max(0.0, free)
