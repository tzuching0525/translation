"""OCR backend: RapidOCR (PaddleOCR PP-OCRv6 models on onnxruntime).

Detection uses the PP-OCRv6 "tiny" detector (half the cost of "small", same
boxes on screen text, including vertical Japanese). Recognition uses the
"small" multilingual recogniser, which reads English, Japanese and Chinese.

Recognition is the expensive step, and on a live screen most lines have been
seen before (after scrolling, moving a window, toggling the overlay). Results
are therefore cached by the exact pixels of each line's ink, so only new lines
are recognised. New lines are recognised one at a time on a few threads: batching
pads every line to the widest one in the batch, which on pages with long lines
costs more than it saves.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import cv2
import numpy as np

from .datatypes import OcrLine, Rect
from .textutil import normalize_ocr_text

log = logging.getLogger(__name__)


class OcrEngine:
    def __init__(self, det_model: str = "tiny", rec_model: str = "small", min_score: float = 0.6,
                 threads: int = 0, cache_size: int = 4000, rec_workers: int = 0):
        from rapidocr import ModelType, RapidOCR
        from rapidocr.utils.process_img import get_rotate_crop_image

        base = {
            "Global.log_level": "warning",
            "Global.use_cls": False,          # screen text is never upside down
            "Global.text_score": min_score,
            "Det.model_type": ModelType(det_model),
            "Rec.model_type": ModelType(rec_model),
            "Rec.rec_batch_num": 1,
        }
        det_params = dict(base)
        if threads > 0:
            det_params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
        # RapidOCR loads each model on first use: _det only ever detects, _rec only recognises.
        self._engine = RapidOCR(params=det_params)
        self._rec = RapidOCR(params={**base, "EngineConfig.onnxruntime.intra_op_num_threads": 1})
        self._workers = rec_workers or max(1, min(4, (os.cpu_count() or 4) // 3))
        self._pool = ThreadPoolExecutor(self._workers, thread_name_prefix="ocr-rec")
        self._crop = get_rotate_crop_image
        self._lock = threading.Lock()
        self._cache: OrderedDict[bytes, tuple[str, float]] = OrderedDict()
        self._cache_size = cache_size
        self.min_score = min_score
        self.stats = {"lines": 0, "recognised": 0}

    def recognize(self, img_bgr: np.ndarray, roi: Optional[Rect] = None) -> list[OcrLine]:
        """OCR an image (or a region of it). Returned coordinates are in full-image pixels."""
        ox = oy = 0
        if roi is not None:
            x0, y0, x1, y1 = roi
            img_bgr = img_bgr[y0:y1, x0:x1]
            ox, oy = x0, y0
        if img_bgr.size == 0 or min(img_bgr.shape[:2]) < 8:
            return []
        img = np.ascontiguousarray(img_bgr)
        with self._lock:
            det = self._engine(img, use_det=True, use_cls=False, use_rec=False)
            boxes = getattr(det, "boxes", None)
            if boxes is None or len(boxes) == 0:
                return []
            quads = [np.asarray(b, dtype=np.float32).reshape(4, 2) for b in boxes]
            keys = [_ink_key(img, q) for q in quads]
            results: list[Optional[tuple[str, float]]] = []
            todo: list[int] = []
            for i, k in enumerate(keys):
                hit = self._cache.get(k) if k is not None else None
                if hit is not None:
                    self._cache.move_to_end(k)
                else:
                    todo.append(i)
                results.append(hit)
            if todo:
                crops = {i: self._crop(img, quads[i].copy()) for i in todo}
                order = sorted(todo, key=lambda i: -crops[i].shape[1] / max(1, crops[i].shape[0]))
                for i, res in zip(order, self._pool.map(lambda i: self._recognize_one(crops[i]), order)):
                    results[i] = res
                    if keys[i] is not None:
                        self._cache[keys[i]] = res
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
            self.stats["lines"] += len(quads)
            self.stats["recognised"] += len(todo)

        return self._lines(quads, results, ox, oy)

    def _recognize_one(self, crop: np.ndarray) -> tuple[str, float]:
        try:
            rec = self._rec.recognize_txt([crop])
        except Exception as e:  # noqa: BLE001  (RapidOCR raises when nothing is read)
            log.debug("recognition failed: %s", e)
            return "", 0.0
        if not rec.txts:
            return "", 0.0
        return rec.txts[0], float(rec.scores[0])

    def _lines(self, quads, results, ox: int, oy: int) -> list[OcrLine]:
        lines: list[OcrLine] = []
        for quad, res in zip(quads, results):
            if res is None:
                continue
            txt, score = res
            text = normalize_ocr_text(txt)
            if not text or score < self.min_score:
                continue
            quad = quad.copy()
            quad[:, 0] += ox
            quad[:, 1] += oy
            lines.append(OcrLine(text=text, quad=quad, score=score))
        return lines


def _ink_key(img: np.ndarray, quad: np.ndarray) -> Optional[bytes]:
    """Hash of the pixels of a line's ink, trimmed of background margin.

    Detector boxes jitter by a pixel or two between frames; trimming to the ink
    makes the key depend only on the text's own pixels, so a line that merely
    moved (scrolling) is recognised from the cache.
    """
    h, w = img.shape[:2]
    x0, y0 = np.floor(quad.min(axis=0)).astype(int)
    x1, y1 = np.ceil(quad.max(axis=0)).astype(int)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    crop = img[y0:y1, x0:x1]
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.int16)
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    ys, xs = np.nonzero(np.abs(g - int(np.median(border))) > 40)
    if len(xs) == 0:
        return None
    tight = np.ascontiguousarray(crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    # the box's aspect decides horizontal vs vertical reading, so keep it in the key
    tag = f"{tight.shape}|{(y1 - y0) > 1.5 * (x1 - x0)}".encode()
    return hashlib.blake2b(tight.tobytes() + tag, digest_size=16).digest()
