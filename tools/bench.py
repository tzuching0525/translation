"""Measure pipeline speed on a sample: cold start, warm repeat, and after a simulated scroll.

Usage:  python tools/bench.py [samples/web_en.png] [--engine echo|offline] [--model NAME]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtGui import QGuiApplication  # noqa: E402

from screen_translator.models import MODELS, spec_for  # noqa: E402
from screen_translator.ocr import OcrEngine  # noqa: E402
from screen_translator.offline import OfflineTranslator  # noqa: E402
from screen_translator.pipeline import Pipeline  # noqa: E402
from screen_translator.render import Renderer  # noqa: E402
from screen_translator.translate import CachedTranslator, EchoTranslator, TranslationCache  # noqa: E402


def scrolled(img: np.ndarray, dy: int) -> np.ndarray:
    """Scroll the area below the first 60 rows (a fixed header stays put)."""
    out = img.copy()
    body = img[60:]
    out[60:] = 255
    out[60:60 + body.shape[0] - dy] = body[dy:]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", default="samples/web_en.png")
    ap.add_argument("--engine", choices=["echo", "offline"], default="echo")
    ap.add_argument("--model", choices=sorted(MODELS), default="")
    args = ap.parse_args()
    app = QGuiApplication.instance() or QGuiApplication(sys.argv)  # noqa: F841

    img = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
    t = time.perf_counter()
    ocr = OcrEngine()
    print(f"load models: {1000 * (time.perf_counter() - t):.0f} ms")
    engine = EchoTranslator() if args.engine == "echo" else OfflineTranslator(spec_for(args.model))
    if isinstance(engine, OfflineTranslator):
        t = time.perf_counter()
        engine.load()
        print(f"load translation model: {1000 * (time.perf_counter() - t):.0f} ms")
    pipe = Pipeline(ocr, CachedTranslator(engine, TranslationCache(None)), Renderer("zh-TW"), "auto", "zh-TW")

    def run(label: str, frame: np.ndarray) -> None:
        before = dict(ocr.stats)
        res = pipe.run(frame)
        rec = ocr.stats["recognised"] - before["recognised"]
        lines = ocr.stats["lines"] - before["lines"]
        tm = "  ".join(f"{k}={1000 * v:.0f}" for k, v in res.timings.items())
        print(f"{label:22s} {tm}   lines={lines} recognised={rec} patches={len(res.patches)}")

    run("cold", img)
    run("warm (same frame)", img)
    for dy in (90, 200):
        run(f"scrolled {dy}px", scrolled(img, dy))


if __name__ == "__main__":
    main()
