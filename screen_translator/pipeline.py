"""One pass over a captured frame: OCR -> blocks -> translate -> erase -> redraw -> patches."""
from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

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

    def run(self, frame_bgr: np.ndarray, roi: Optional[Rect] = None, keep_composite: bool = False) -> PipelineResult:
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
        results = self.translator.translate(items, self.target) if items else []
        t["translate"] = time.perf_counter()

        shown: list[TextBlock] = []
        for b, tr in zip(todo, results):
            if tr and _norm(tr) != _norm(b.text):
                b.translation = tr
                shown.append(b)

        patches: list[Patch] = []
        composite = None
        if shown or keep_composite:
            H, W = frame_bgr.shape[:2]
            for b in shown:
                b.room = _free_room(b, blocks, frame_bgr)
            all_text = build_text_mask(frame_bgr.shape[:2], [s for b in blocks for s in b.styles])
            restored = erase_blocks(frame_bgr, shown, all_text)
            composite = self.renderer.draw(restored, shown)
            for b in shown:
                region = block_region(b, (W, H))
                if b.drawn is not None:
                    region = rect_union(region, b.drawn)
                x0, y0, x1, y1 = region
                rgba = cv2.cvtColor(composite[y0:y1, x0:x1], cv2.COLOR_BGR2RGBA)
                key = hashlib.md5(f"{x0},{y0},{x1},{y1}|{b.text}|{b.translation}".encode()).hexdigest()
                patches.append(Patch(rect=(x0, y0, x1, y1), rgba=rgba, source=b.text,
                                     translation=b.translation or "", key=key, text_rect=b.rect))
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


def _norm(s: str) -> str:
    return "".join(s.split()).lower()


def _free_room(b: TextBlock, blocks: list[TextBlock], img: np.ndarray) -> Optional[Rect]:
    """Space a one-line, left-aligned label may grow into: to its right, up to the next text,
    a border or a change of background (a box edge, a button)."""
    if b.vertical or len(b.lines) != 1 or b.style is None or b.style.align != "left":
        return None
    x0, y0, x1, y1 = b.rect
    em = b.style.font_px
    width = img.shape[1]
    limit = min(width, x1 + max(0.8 * (x1 - x0), 3 * em))
    if int(limit) > x1 + 3 and y1 > y0:
        strip = img[y0:y1, x1:int(limit)].astype(np.int16)
        ref = np.median(strip[:, :3].reshape(-1, 3), axis=0)
        changed = (np.abs(strip - ref).max(axis=2) > 40).mean(axis=0) > 0.5
        hit = np.flatnonzero(changed)
        if hit.size:
            limit = min(limit, x1 + hit[0] - 0.3 * em)
    for o in blocks:
        if o is b:
            continue
        ox0, oy0, ox1, oy1 = o.rect
        if oy0 < y1 and oy1 > y0 and ox0 >= x1 - 2:  # on the same row, further right
            limit = min(limit, ox0 - 0.5 * em)
    limit = int(limit)
    return (x0, y0, limit, y1) if limit > x1 else None
