"""OCR backend: RapidOCR (PaddleOCR PP-OCRv6 models on onnxruntime).

The PP-OCRv6 "small" multilingual model is bundled with the rapidocr wheel and
reads English, Japanese (including vertical columns) and Chinese with one model.
"""
from __future__ import annotations

import logging
import threading
from typing import Optional

import numpy as np

from .datatypes import OcrLine, Rect
from .textutil import normalize_ocr_text

log = logging.getLogger(__name__)


class OcrEngine:
    def __init__(self, model_size: str = "small", min_score: float = 0.6, threads: int = 0):
        from rapidocr import RapidOCR

        params = {
            "Global.log_level": "warning",
            "Global.use_cls": False,          # screen text is never upside down
            "Global.text_score": min_score,
            "Rec.rec_batch_num": 16,
        }
        if model_size and model_size != "small":
            params["Det.model_type"] = model_size
            params["Rec.model_type"] = model_size
        if threads > 0:
            params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
        self._engine = RapidOCR(params=params)
        self._lock = threading.Lock()
        self.min_score = min_score

    def recognize(self, img_bgr: np.ndarray, roi: Optional[Rect] = None) -> list[OcrLine]:
        """OCR an image (or a region of it). Returned coordinates are in full-image pixels."""
        ox = oy = 0
        if roi is not None:
            x0, y0, x1, y1 = roi
            img_bgr = img_bgr[y0:y1, x0:x1]
            ox, oy = x0, y0
        if img_bgr.size == 0 or min(img_bgr.shape[:2]) < 8:
            return []
        with self._lock:
            res = self._engine(np.ascontiguousarray(img_bgr), use_cls=False)
        if res.boxes is None or res.txts is None:
            return []
        lines: list[OcrLine] = []
        for box, txt, score in zip(res.boxes, res.txts, res.scores):
            text = normalize_ocr_text(txt)
            if not text or score < self.min_score:
                continue
            quad = np.asarray(box, dtype=np.float32).reshape(4, 2)
            quad[:, 0] += ox
            quad[:, 1] += oy
            lines.append(OcrLine(text=text, quad=quad, score=float(score)))
        return lines
