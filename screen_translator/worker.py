"""Background loop: watch the screen, translate what changed, keep the overlay in sync.

Each tick grabs the capture area (the overlay is excluded from capture, so we
always see the real screen) and compares a downscaled grey copy with:
  * the previous tick, to know what is still moving (scrolling, typing effects);
  * the state we last translated, to know what needs translating.
Patches whose underlying text changed are dropped at once, so stale
translations never linger. Changed areas are translated once they stop moving
(or after `settle_ms`), and only those areas are OCR'd.

The target is either a fixed area of the screen or one window. A window is
captured in its own coordinates wherever it is, so moving it does not count as
a change; parts of it that are covered or off screen keep what was last seen there.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Union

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
from .models import download, spec_for
from .offline import OfflineTranslator
from .translate import CachedTranslator, EchoTranslator, TranslationCache, Translator
from .wintrack import WindowTarget, intersect, window_state

log = logging.getLogger(__name__)

DIFF_T = 12          # grey-level change (on the downscaled image) that counts as "changed"
INVALID_T = 18       # stronger change threshold used to drop a shown patch
INVALID_FRAC = 0.08  # share of a patch's text box that must change to drop it
CELL = 16            # change-detection cell, in downscaled pixels
CELL_MIN_PX = 3      # changed pixels a cell needs (ignores blinking carets and noise)
ROI_PAD = 24         # frame pixels added around changed cells
FULL_FRAME_SHARE = 0.5
WINDOW_STILL_S = 0.35  # a window must hold still this long before it is captured (moves, restore animation)

Target = Union[Rect, WindowTarget]


@dataclass
class LivePatch:
    rect: Rect          # frame pixels
    text_rect: Rect
    image: QImage
    ref: np.ndarray     # downscaled grey of the text box when translated
    key: str


class Worker(QObject):
    items_changed = Signal(object)   # (generation, list[OverlayItem])
    status_changed = Signal(str)
    notice = Signal(str)

    def __init__(self, cfg: Config, target: Target, gen: int = 0):
        super().__init__()
        self._cfg = cfg.copy()
        self._target = target
        self._area: Rect = target if not isinstance(target, WindowTarget) else (0, 0, 0, 0)
        self._gen = gen
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending: Optional[tuple[Config, Target, int]] = None
        self._want_enabled = False
        self._enabled = False
        self._stop = False
        self._clear_cache = False
        self._thread: Optional[threading.Thread] = None
        self._failing = False
        self._model_ready = False
        self._next_model_try = 0.0
        self._reset()

    # ------------------------------------------------------------ GUI-thread API
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="translator", daemon=True)
        self._thread.start()

    def set_enabled(self, on: bool) -> None:
        with self._lock:
            self._want_enabled = on
        self._wake.set()

    def reconfigure(self, cfg: Config, target: Target, gen: int) -> None:
        """New settings or capture target. Items are tagged with `gen` so stale ones can be ignored."""
        with self._lock:
            self._pending = (cfg.copy(), target, gen)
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
        self._last_frame: Optional[np.ndarray] = None
        self._force: Optional[np.ndarray] = None   # cells to re-read even if they look unchanged
        self._client: Optional[Rect] = None
        self._still_since = 0.0

    def _run(self) -> None:
        try:
            self.status_changed.emit("正在載入 OCR 模型…")
            self._ocr = OcrEngine(min_score=self._cfg.min_score, threads=self._cfg.ocr_threads)
            self._engine = self._make_engine(self._cfg)
            self._cache = TranslationCache(app_dir() / "translations.sqlite3")
            self._translator = CachedTranslator(self._engine, self._cache)
            self._pipeline = self._make_pipeline(self._cfg)
            self._grabber = Grabber()
        except Exception as e:  # noqa: BLE001
            log.exception("initialisation failed")
            self.status_changed.emit(f"初始化失敗：{e}")
            return
        log.info("worker ready, target %s", self._target)

        while not self._stop:
            t0 = time.monotonic()
            self._apply_requests()
            if not self._model_ready:
                if t0 >= self._next_model_try:
                    self._model_ready = self._prepare_model()
                    self._next_model_try = time.monotonic() + 30.0
                if not self._model_ready:
                    self._wake.wait(1.0)
                    self._wake.clear()
                    continue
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

    @staticmethod
    def _make_engine(cfg: Config) -> Translator:
        # SCREEN_TRANSLATOR_ENGINE=echo: test mode that redraws the original text in 〔〕
        # instead of translating it, to check erasing and layout without a translation model.
        if os.environ.get("SCREEN_TRANSLATOR_ENGINE") == "echo":
            return EchoTranslator()
        return OfflineTranslator(spec_for(cfg.model, cfg.source, cfg.target))

    def _prepare_model(self) -> bool:
        """Download the translation model the first time, then load it. False: try again later."""
        eng = self._engine
        if not isinstance(eng, OfflineTranslator):
            return True
        if not eng.installed:
            spec = eng.spec
            size = f"約 {spec.size / 1e9:.1f} GB，只需要下載一次"
            self.notice.emit(f"第一次使用，正在下載翻譯模型（{size}）")
            last = [time.monotonic()]

            def progress(done: int, total: int) -> None:
                now = time.monotonic()
                if now - last[0] >= 2.0:
                    last[0] = now
                    pct = done * 100 // max(1, total)
                    self.status_changed.emit(f"正在下載翻譯模型 {pct}%")
                    self.notice.emit(f"正在下載翻譯模型 {pct}%（{size}）")

            try:
                download(spec, progress, cancelled=lambda: self._stop)
            except Exception as e:  # noqa: BLE001 - network, disk or verification problems
                if self._stop:
                    return False
                log.warning("model download failed: %s", e)
                self.status_changed.emit("翻譯模型下載失敗，30 秒後重試")
                self.notice.emit("翻譯模型下載失敗，請確認網路連線，稍後會自動重試")
                return False
            self.notice.emit("翻譯模型下載完成，開始翻譯")
        self.status_changed.emit("正在載入翻譯模型…")
        try:
            eng.load()
        except Exception as e:  # noqa: BLE001
            log.exception("could not load the translation model")
            self.status_changed.emit(f"翻譯模型載入失敗：{e}")
            return False
        self.status_changed.emit("翻譯中")
        return True

    def _make_pipeline(self, cfg: Config) -> Pipeline:
        renderer = Renderer(cfg.target, cfg.font_family or None)
        return Pipeline(self._ocr, self._translator, renderer, cfg.source, cfg.target)

    def _apply_requests(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, None
            want = self._want_enabled
            clear_cache, self._clear_cache = self._clear_cache, False
        reset = False
        regen = False
        if pending is not None:
            cfg, target, gen = pending
            old = self._cfg
            if (cfg.min_score, cfg.ocr_threads) != (old.min_score, old.ocr_threads):
                self._ocr = OcrEngine(min_score=cfg.min_score, threads=cfg.ocr_threads)
            model_changed = (spec_for(cfg.model, cfg.source, cfg.target)
                             != spec_for(old.model, old.source, old.target))
            if model_changed:
                self._engine = self._make_engine(cfg)
                self._translator = CachedTranslator(self._engine, self._cache)
                self._model_ready = False
                self._next_model_try = 0.0
            if model_changed or (cfg.source, cfg.target, cfg.font_family, cfg.min_score, cfg.ocr_threads) != (
                    old.source, old.target, old.font_family, old.min_score, old.ocr_threads):
                self._cfg = cfg
                self._pipeline = self._make_pipeline(cfg)
                reset = True
            if target != self._target:
                self._target = target
                if not isinstance(target, WindowTarget):
                    self._area = target
                reset = True
            regen = gen != self._gen
            self._gen = gen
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
            if had or regen:
                self._emit()
        elif regen:
            self._emit()  # the GUI cleared the overlay for the new generation: show what we have again

    # ------------------------------------------------------------ one tick
    def _small(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        s = 4 if min(h, w) >= 600 else 2
        self._s = s
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(grey, (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_AREA)

    def _grab(self) -> Optional[tuple[np.ndarray, float]]:
        t = self._target
        if not isinstance(t, WindowTarget):
            return self._grabber.grab(t)
        st = window_state(t.hwnd)
        now = time.monotonic()
        if st is None or st.hidden:
            self._client = None
            return None  # closed (the GUI switches back) or minimized: keep the patches for later
        if st.client != self._client:
            self._client = st.client
            self._still_since = now
        if now - self._still_since < WINDOW_STILL_S:
            return None  # moving, resizing or being restored: the screen may not show it in place yet
        got = window_frame(self._grabber.grab, st.client, t.screens, st.covered, self._last_frame)
        if got is None:
            return None
        self._area = st.client
        self._last_frame = got[0]
        return got

    def _tick(self) -> None:
        got = self._grab()
        if got is None:
            return
        frame, k = got
        self._k = k
        small = self._small(frame)
        now = time.monotonic()

        if self._ref is None or self._ref.shape != small.shape:
            if self._ref is not None or self._prev is None or self._prev.shape != small.shape:
                # First frame, or the window is being resized: wait until the size holds for a tick.
                if self._patches:
                    self._patches = []
                    self._emit()
                self._ref = None
                self._force = None
                self._prev = small
                return
            self._ref = np.zeros_like(small)
            self._prev = small
            self._process(frame, small, [None])
            return

        moving = cv2.absdiff(small, self._prev) > DIFF_T
        self._prev = small

        kept = [p for p in self._patches if not self._patch_changed(p, small)]
        if len(kept) != len(self._patches):
            kept_ids = {id(p) for p in kept}
            for p in self._patches:
                if id(p) not in kept_ids:
                    # Re-read this spot once it settles, even if it goes back to how it was
                    # (a tooltip or flash over the text would otherwise leave it untranslated).
                    self._mark_force(p.text_rect)
            self._patches = kept
            self._emit()

        dirty = self._cells(cv2.absdiff(small, self._ref) > DIFF_T)
        if self._force is not None and self._force.shape == dirty.shape:
            dirty |= self._force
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

    def _cell_range(self, r: Rect) -> tuple[slice, slice]:
        ys, xs = self._small_rect(r)
        return (slice(ys.start // CELL, -(-ys.stop // CELL)), slice(xs.start // CELL, -(-xs.stop // CELL)))

    def _mark_force(self, r: Rect) -> None:
        h, w = self._prev.shape
        shape = (-(-h // CELL), -(-w // CELL))
        if self._force is None or self._force.shape != shape:
            self._force = np.zeros(shape, bool)
        self._force[self._cell_range(r)] = True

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
    def _live(self, patches: list, roi: Optional[Rect], small: np.ndarray, W: int, H: int,
              suffix: str = "") -> list[LivePatch]:
        out = []
        for p in patches:
            tr = p.text_rect or p.rect
            if roi is not None and _touches_cut_edge(tr, roi, W, H):
                continue  # a line cut by the area edge: it will be read whole later
            ys, xs = self._small_rect(tr, 1)
            h, w = p.rgba.shape[:2]
            img = QImage(p.rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).convertToFormat(
                QImage.Format_ARGB32_Premultiplied)
            out.append(LivePatch(p.rect, tr, img, small[ys, xs].copy(), p.key + suffix))
        return out

    def _still_valid(self, patches: list[LivePatch], small: np.ndarray) -> list[LivePatch]:
        """The patches whose text is still on screen as it was when it was read."""
        fresh = self._grab() if patches else None
        if fresh is None:
            return patches
        fresh_small = self._small(fresh[0])
        if fresh_small.shape != small.shape:
            return patches
        self._prev = fresh_small
        return [p for p in patches if not self._patch_changed(p, fresh_small)]

    def _process(self, frame: np.ndarray, small: np.ndarray, rois: list[Optional[Rect]]) -> None:
        H, W = frame.shape[:2]
        new: list[LivePatch] = []
        timings: dict[str, float] = {}
        error = None
        before = list(self._patches)
        for roi in rois:
            def partial(patches, roi=roi) -> None:
                # Show the blocks translated so far; earlier translations stay until replaced.
                # (Keys differ from the final patches', so those replace these.)
                live = self._still_valid(self._live(patches, roi, small, W, H, ":partial"), small)
                if not live:
                    return
                shown = live + new
                self._patches = [p for p in before if not any(rect_intersects(p.rect, q.rect) for q in shown)] + shown
                self._emit()

            res = self._pipeline.run(frame, roi, on_partial=partial)
            for k_, v in res.timings.items():
                timings[k_] = timings.get(k_, 0.0) + v
            error = error or res.error
            new += self._live(res.patches, roi, small, W, H)
            if res.error is None:
                # Mark the area as done. After a failure it stays "changed" and is retried later.
                ys, xs = self._small_rect(roi or (0, 0, W, H))
                self._ref[ys, xs] = small[ys, xs]
                if self._force is not None:
                    self._force[self._cell_range(roi or (0, 0, W, H))] = False

        # The screen may have moved on while we were busy: only show what still matches.
        new = self._still_valid(new, small)

        if None in rois:
            self._patches = new
        else:
            self._patches = [p for p in before if not any(rect_intersects(p.rect, r) for r in rois)] + new
        self._emit()

        if timings:
            log.debug("rois=%s timings=%s patches=%d", rois, {k_: round(v * 1000) for k_, v in timings.items()},
                      len(new))
            self.status_changed.emit(
                f"翻譯中｜辨識 {timings.get('ocr', 0):.2f}s・翻譯 {timings.get('translate', 0):.2f}s")
        if error:
            log.warning("translation error: %s", error)
            self._hold_until = time.monotonic() + 10.0
            self.status_changed.emit("翻譯失敗，10 秒後重試")
            if not self._failing:  # tell the user once, not on every retry
                self._failing = True
                self.notice.emit("翻譯失敗，原文會先保留，稍後自動重試")
        elif timings and self._failing:
            self._failing = False
            self.notice.emit("翻譯已恢復")

    def _emit(self) -> None:
        ax, ay = self._area[0], self._area[1]
        k = self._k
        items = [OverlayItem(ax + p.rect[0] / k, ay + p.rect[1] / k, p.image, k, p.key, ax, ay)
                 for p in self._patches]
        self.items_changed.emit((self._gen, items))


def window_frame(grab: Callable[[Rect], tuple[np.ndarray, float]], client: Rect, screens, covered: list[Rect],
                 last: Optional[np.ndarray]) -> Optional[tuple[np.ndarray, float]]:
    """Capture a window's client area as a frame in the window's own coordinates.

    Parts we can't see (off every screen, or under another window) keep what was last seen
    there, so they don't count as changes and their translations come back when uncovered.
    Returns None when nothing of the window is visible.
    """
    client = tuple(client)
    vis = [r for r in (intersect(client, tuple(s)) for s in screens) if r] if screens else [client]
    cov = [r for r in (intersect(client, tuple(c)) for c in covered) if r]
    if not vis:
        return None
    cx, cy = client[0], client[1]
    cw, ch = client[2] - cx, client[3] - cy

    def local(r: Rect, f: float = 1.0) -> tuple[slice, slice]:
        return (slice(round((r[1] - cy) * f), round((r[3] - cy) * f)),
                slice(round((r[0] - cx) * f), round((r[2] - cx) * f)))

    valid = None
    if not (len(vis) == 1 and vis[0] == client and not cov):
        valid = np.zeros((ch, cw), bool)           # in capture units
        for r in vis:
            valid[local(r)] = True
        for r in cov:
            valid[local(r)] = False
        if not valid.any():
            return None
    box = (min(r[0] for r in vis), min(r[1] for r in vis), max(r[2] for r in vis), max(r[3] for r in vis))
    shot, k = grab(box)
    frame = np.zeros((round(ch * k), round(cw * k), 3), np.uint8)
    sub = frame[local(box, k)]
    hh, ww = min(sub.shape[0], shot.shape[0]), min(sub.shape[1], shot.shape[1])
    sub[:hh, :ww] = shot[:hh, :ww]
    if valid is None:
        return frame, k
    if valid.shape != frame.shape[:2]:
        valid = cv2.resize(valid.astype(np.uint8), (frame.shape[1], frame.shape[0]),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
    hidden = ~valid
    if last is not None and last.shape == frame.shape:
        frame[hidden] = last[hidden]
    else:
        frame[hidden] = 0
    return frame, k


def _touches_cut_edge(r: Rect, roi: Rect, W: int, H: int, tol: int = 3) -> bool:
    x0, y0, x1, y1 = r
    rx0, ry0, rx1, ry1 = roi
    return ((rx0 > 0 and x0 - rx0 <= tol) or (ry0 > 0 and y0 - ry0 <= tol)
            or (rx1 < W and rx1 - x1 <= tol) or (ry1 < H and ry1 - y1 <= tol))
