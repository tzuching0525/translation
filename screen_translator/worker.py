"""Background loop: watch the screen, translate what changed, keep the overlay in sync.

Each tick grabs the capture area (the overlay is excluded from capture, so we
always see the real screen) and compares a downscaled grey copy with:
  * the previous tick, to know what is still moving (scrolling, typing effects);
  * the state we last translated, to know what needs translating.
Patches whose underlying text changed are dropped at once, so stale
translations never linger. Changed areas are translated once they stop moving
(or after `settle_ms`), and only those areas are OCR'd.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage

from .capture import Grabber
from .config import Config, app_dir
from .datatypes import Rect, rect_intersects, rect_union
from .ocr import OcrEngine
from .overlay import OverlayItem
from .pipeline import Pipeline
from .render import Renderer
from .translate import CachedTranslator, EchoTranslator, GoogleFreeTranslator, TranslationCache

log = logging.getLogger(__name__)

DIFF_T = 12          # grey-level change (on the downscaled image) that counts as "changed"
INVALID_T = 18       # stronger change threshold used to drop a shown patch
INVALID_FRAC = 0.08  # share of a patch's text box that must change to drop it
CELL = 16            # change-detection cell, in downscaled pixels
CELL_MIN_PX = 3      # changed pixels a cell needs (ignores blinking carets and noise)
ROI_PAD = 24         # frame pixels added around changed cells
FULL_FRAME_SHARE = 0.5


@dataclass
class LivePatch:
    rect: Rect          # frame pixels
    text_rect: Rect
    image: QImage
    ref: np.ndarray     # downscaled grey of the text box when translated
    key: str


class Worker(QObject):
    items_changed = Signal(object)   # list[OverlayItem]
    status_changed = Signal(str)
    notice = Signal(str)

    def __init__(self, cfg: Config, area: Rect):
        super().__init__()
        self._cfg = cfg.copy()
        self._area = area
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending: Optional[tuple[Config, Rect]] = None
        self._want_enabled = False
        self._enabled = False
        self._stop = False
        self._clear_cache = False
        self._thread: Optional[threading.Thread] = None
        self._failing = False
        self._reset()

    # ------------------------------------------------------------ GUI-thread API
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="translator", daemon=True)
        self._thread.start()

    def set_enabled(self, on: bool) -> None:
        with self._lock:
            self._want_enabled = on
        self._wake.set()

    def reconfigure(self, cfg: Config, area: Rect) -> None:
        with self._lock:
            self._pending = (cfg.copy(), area)
        self._wake.set()

    def clear_cache(self) -> None:
        with self._lock:
            self._clear_cache = True
        self._wake.set()

    def stop(self) -> None:
        self._stop = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join(5.0)

    # ------------------------------------------------------------ thread
    def _reset(self) -> None:
        self._ref: Optional[np.ndarray] = None
        self._prev: Optional[np.ndarray] = None
        self._patches: list[LivePatch] = []
        self._pending_since: Optional[float] = None
        self._forced_runs = 0
        self._hold_until = 0.0
        self._k = 1.0

    def _run(self) -> None:
        try:
            self.status_changed.emit("正在載入 OCR 模型…")
            self._ocr = OcrEngine(min_score=self._cfg.min_score, threads=self._cfg.ocr_threads)
            # SCREEN_TRANSLATOR_ENGINE=echo: offline test mode that redraws the original text
            # in 〔〕 instead of translating it, to check erasing and layout without Google.
            if os.environ.get("SCREEN_TRANSLATOR_ENGINE") == "echo":
                self._engine = EchoTranslator()
            else:
                self._engine = GoogleFreeTranslator()
            self._cache = TranslationCache(app_dir() / "translations.sqlite3")
            self._translator = CachedTranslator(self._engine, self._cache)
            self._pipeline = self._make_pipeline(self._cfg)
            self._grabber = Grabber()
        except Exception as e:  # noqa: BLE001
            log.exception("initialisation failed")
            self.status_changed.emit(f"初始化失敗：{e}")
            return
        threading.Thread(target=self._warm_up, daemon=True).start()
        log.info("worker ready, area %s", self._area)

        while not self._stop:
            t0 = time.monotonic()
            self._apply_requests()
            if not self._enabled:
                self.status_changed.emit("已暫停")
                self._wake.wait()
                self._wake.clear()
                continue
            try:
                self._tick()
            except Exception:  # noqa: BLE001
                log.exception("tick failed")
                time.sleep(1.0)
            wait = self._cfg.interval_ms / 1000.0 - (time.monotonic() - t0)
            if self._wake.wait(max(0.02, wait)):
                self._wake.clear()
        self._grabber.close()

    def _warm_up(self) -> None:
        """Open the HTTPS connection early so the first real translation is fast."""
        try:
            self._engine.translate_batch(["OK"], "en", self._cfg.target)
        except Exception as e:  # noqa: BLE001
            log.info("warm-up request failed: %s", e)

    def _make_pipeline(self, cfg: Config) -> Pipeline:
        renderer = Renderer(cfg.target, cfg.font_family or None)
        return Pipeline(self._ocr, self._translator, renderer, cfg.source, cfg.target)

    def _apply_requests(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, None
            want = self._want_enabled
            clear_cache, self._clear_cache = self._clear_cache, False
        reset = False
        if pending is not None:
            cfg, area = pending
            old = self._cfg
            if (cfg.min_score, cfg.ocr_threads) != (old.min_score, old.ocr_threads):
                self._ocr = OcrEngine(min_score=cfg.min_score, threads=cfg.ocr_threads)
            if (cfg.source, cfg.target, cfg.font_family, cfg.min_score, cfg.ocr_threads) != (
                    old.source, old.target, old.font_family, old.min_score, old.ocr_threads):
                self._cfg = cfg
                self._pipeline = self._make_pipeline(cfg)
                reset = True
            if area != self._area:
                self._area = area
                reset = True
            self._cfg = cfg
        if clear_cache:
            self._cache.clear()
            reset = True
        if want != self._enabled:
            self._enabled = want
            reset = True
        if reset:
            had = bool(self._patches)
            self._reset()
            if had:
                self.items_changed.emit([])

    # ------------------------------------------------------------ one tick
    def _small(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        s = 4 if min(h, w) >= 600 else 2
        self._s = s
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(grey, (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_AREA)

    def _tick(self) -> None:
        frame, k = self._grabber.grab(self._area)
        self._k = k
        small = self._small(frame)
        now = time.monotonic()

        if self._ref is None or self._ref.shape != small.shape:
            self._ref = np.zeros_like(small)
            self._prev = small
            self._process(frame, small, [None])
            return

        moving = cv2.absdiff(small, self._prev) > DIFF_T
        self._prev = small

        kept = [p for p in self._patches if not self._patch_changed(p, small)]
        if len(kept) != len(self._patches):
            self._patches = kept
            self._emit()

        dirty = self._cells(cv2.absdiff(small, self._ref) > DIFF_T)
        if not dirty.any():
            self._pending_since = None
            self._forced_runs = 0
            return
        if now < self._hold_until:
            return  # translation service is cooling down; retry these areas afterwards
        if self._pending_since is None:
            self._pending_since = now
        busy = self._cells(moving) & cv2.dilate(dirty.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if busy.any():
            # Content is still changing (typing effect, scrolling, animation): wait for it to settle,
            # but not forever, and back off for areas that never stop moving.
            limit = self._cfg.settle_ms / 1000.0 * min(4, 1 + self._forced_runs)
            if now - self._pending_since < limit:
                return
            self._forced_runs += 1
        else:
            self._forced_runs = 0
        self._process(frame, small, self._rois(dirty, frame.shape))
        self._pending_since = None

    def _cells(self, mask: np.ndarray) -> np.ndarray:
        h, w = mask.shape
        hc, wc = -(-h // CELL), -(-w // CELL)
        padded = np.zeros((hc * CELL, wc * CELL), np.uint16)
        padded[:h, :w] = mask
        counts = padded.reshape(hc, CELL, wc, CELL).sum(axis=(1, 3))
        return counts >= CELL_MIN_PX

    def _rois(self, dirty: np.ndarray, shape) -> list[Optional[Rect]]:
        H, W = shape[:2]
        step = CELL * self._s
        # group changed cells that are at most one cell apart
        n, labels = cv2.connectedComponents(
            cv2.dilate(dirty.astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
        rects: list[Rect] = []
        for i in range(1, n):
            ys, xs = np.nonzero((labels == i) & dirty)
            if len(xs) == 0:
                continue
            x0, y0 = xs.min() * step - ROI_PAD, ys.min() * step - ROI_PAD
            x1, y1 = (xs.max() + 1) * step + ROI_PAD, (ys.max() + 1) * step + ROI_PAD
            rects.append((max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))))
        # include every shown patch an area touches, so blocks are re-read whole
        changed = True
        while changed:
            changed = False
            for i, r in enumerate(rects):
                for p in self._patches:
                    if rect_intersects(r, p.rect) and rect_union(r, p.rect) != r:
                        rects[i] = r = rect_union(r, p.rect)
                        changed = True
            merged: list[Rect] = []
            for r in rects:
                for j, m in enumerate(merged):
                    if rect_intersects(r, m):
                        merged[j] = rect_union(r, m)
                        changed = True
                        break
                else:
                    merged.append(r)
            rects = merged
        area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in rects)
        if not rects or area > FULL_FRAME_SHARE * W * H:
            return [None]
        return rects

    def _small_rect(self, r: Rect, pad: int = 0) -> tuple[slice, slice]:
        s = self._s
        h, w = self._prev.shape
        return (slice(max(0, r[1] // s - pad), min(h, -(-r[3] // s) + pad)),
                slice(max(0, r[0] // s - pad), min(w, -(-r[2] // s) + pad)))

    def _patch_changed(self, p: LivePatch, small: np.ndarray) -> bool:
        ys, xs = self._small_rect(p.text_rect, 1)
        cur = small[ys, xs]
        if cur.shape != p.ref.shape or cur.size == 0:
            return True
        d = cv2.absdiff(cur, p.ref)
        return float((d > INVALID_T).mean()) > INVALID_FRAC or float(d.mean()) > 10

    # ------------------------------------------------------------ translate an area
    def _process(self, frame: np.ndarray, small: np.ndarray, rois: list[Optional[Rect]]) -> None:
        H, W = frame.shape[:2]
        new: list[LivePatch] = []
        timings: dict[str, float] = {}
        error = None
        for roi in rois:
            res = self._pipeline.run(frame, roi)
            for k_, v in res.timings.items():
                timings[k_] = timings.get(k_, 0.0) + v
            error = error or res.error
            for p in res.patches:
                tr = p.text_rect or p.rect
                if roi is not None and _touches_cut_edge(tr, roi, W, H):
                    continue  # a line cut by the area edge: it will be read whole later
                ys, xs = self._small_rect(tr, 1)
                h, w = p.rgba.shape[:2]
                img = QImage(p.rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).convertToFormat(
                    QImage.Format_ARGB32_Premultiplied)
                new.append(LivePatch(p.rect, tr, img, small[ys, xs].copy(), p.key))
            if res.error is None:
                # Mark the area as done. After a failure it stays "changed" and is retried later.
                ys, xs = self._small_rect(roi or (0, 0, W, H))
                self._ref[ys, xs] = small[ys, xs]

        # The screen may have moved on while we were busy: only show what still matches.
        if new:
            fresh, _ = self._grabber.grab(self._area)
            fresh_small = self._small(fresh)
            if fresh_small.shape == small.shape:
                new = [p for p in new if not self._patch_changed(p, fresh_small)]
                self._prev = fresh_small

        if None in rois:
            self._patches = new
        else:
            self._patches = [p for p in self._patches
                             if not any(rect_intersects(p.rect, r) for r in rois)] + new
        self._emit()

        if timings:
            log.debug("rois=%s timings=%s patches=%d", rois, {k_: round(v * 1000) for k_, v in timings.items()},
                      len(new))
            self.status_changed.emit(
                f"翻譯中｜辨識 {timings.get('ocr', 0):.2f}s・翻譯 {timings.get('translate', 0):.2f}s")
        if error:
            log.warning("translation error: %s", error)
            wait = max(5.0, getattr(self._engine, "cooldown_remaining", lambda: 0.0)())
            self._hold_until = time.monotonic() + wait
            throttled = "429" in error or "throttled" in error or "rate limited" in error
            reason = "Google 暫時限制了翻譯請求" if throttled else "翻譯服務連線失敗"
            self.status_changed.emit(f"{reason}，約 {max(1, round(wait / 60))} 分鐘後自動重試")
            if not self._failing:  # tell the user once, not on every retry
                self._failing = True
                self.notice.emit(f"{reason}，原文會先保留，稍後自動重試")
        elif timings and self._failing:
            self._failing = False
            self.notice.emit("翻譯服務已恢復")

    def _emit(self) -> None:
        ax, ay = self._area[0], self._area[1]
        k = self._k
        items = [OverlayItem(ax + p.rect[0] / k, ay + p.rect[1] / k, p.image, k, p.key) for p in self._patches]
        self.items_changed.emit(items)


def _touches_cut_edge(r: Rect, roi: Rect, W: int, H: int, tol: int = 3) -> bool:
    x0, y0, x1, y1 = r
    rx0, ry0, rx1, ry1 = roi
    return ((rx0 > 0 and x0 - rx0 <= tol) or (ry0 > 0 and y0 - ry0 <= tol)
            or (rx1 < W and rx1 - x1 <= tol) or (ry1 < H and ry1 - y1 <= tol))
