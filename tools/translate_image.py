"""Run the full pipeline on image files and save what the overlay would show.

Usage:
  python tools/translate_image.py samples/*.png --out out/ [--engine offline|echo] [--model NAME] [--target zh-TW]

For each input it writes <name>.translated.png (the screen as the user would see it)
and prints the detected blocks and stage timings.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtGui import QGuiApplication  # noqa: E402

from screen_translator.models import MODELS, download, is_installed, spec_for  # noqa: E402
from screen_translator.ocr import OcrEngine  # noqa: E402
from screen_translator.offline import OfflineTranslator  # noqa: E402
from screen_translator.pipeline import Pipeline  # noqa: E402
from screen_translator.render import Renderer  # noqa: E402
from screen_translator.translate import CachedTranslator, EchoTranslator, TranslationCache  # noqa: E402


def imread(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def imwrite(path: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    assert ok
    buf.tofile(str(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--engine", choices=["offline", "echo"], default="offline")
    ap.add_argument("--model", choices=sorted(MODELS), default="", help="offline model (default: the app default)")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--target", default="zh-TW")
    ap.add_argument("--font", default=None)
    ap.add_argument("--debug", action="store_true", help="also write <name>.debug.png with text masks and boxes")
    args = ap.parse_args()

    app = QGuiApplication.instance() or QGuiApplication(sys.argv)  # noqa: F841  (fonts need it)
    if args.engine == "offline":
        spec = spec_for(args.model)
        if not is_installed(spec):
            print(f"downloading {spec.name} ({spec.size / 1e9:.1f} GB)...")
            download(spec)
        engine = OfflineTranslator(spec)
    else:
        engine = EchoTranslator()
    translator = CachedTranslator(engine, TranslationCache(None))
    pipe = Pipeline(OcrEngine(), translator, Renderer(args.target, args.font), args.source, args.target)
    args.out.mkdir(parents=True, exist_ok=True)

    for path in args.images:
        img = imread(path)
        res = pipe.run(img, keep_composite=True)
        tm = " ".join(f"{k}={v * 1000:.0f}ms" for k, v in res.timings.items())
        print(f"== {path.name}  {img.shape[1]}x{img.shape[0]}  {tm}")
        if res.error:
            print("   translation error:", res.error)
        for b in res.blocks:
            st = b.style
            sw = float(np.median([s.stroke_px for s in b.styles])) / st.font_px
            flags = f"{'V' if b.vertical else 'H'} {b.lang} em={st.font_px:.1f} sw={sw:.3f} {st.align}" \
                    f"{' bold' if st.bold else ''}{' outline' if st.outline else ''}" \
                    f"{f' shadow{st.shadow_offset}' if st.shadow else ''} fg={st.fg}"
            print(f"   [{flags}] {b.text!r} -> {b.translation!r}")
        imwrite(args.out / f"{path.stem}.translated.png", res.composite)
        if args.debug:
            imwrite(args.out / f"{path.stem}.debug.png", debug_view(img, res.blocks))


def debug_view(img: np.ndarray, blocks) -> np.ndarray:
    """Dim the image, paint glyph masks red (outlined text: yellow), ink boxes green, blocks blue."""
    vis = (img.astype(np.float32) * 0.45).astype(np.uint8)
    for b in blocks:
        for st in b.styles:
            x0, y0, x1, y1 = st.rect
            color = (0, 220, 255) if st.outline else (0, 0, 255)
            vis[y0:y1, x0:x1][st.mask] = color
            cv2.rectangle(vis, st.ink[:2], (st.ink[2] - 1, st.ink[3] - 1), (0, 200, 0), 1)
        r = b.rect
        cv2.rectangle(vis, r[:2], (r[2] - 1, r[3] - 1), (255, 120, 0), 1)
    return vis


if __name__ == "__main__":
    main()
