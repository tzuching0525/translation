"""Measure how each text line looks and erase it by restoring the background.

Finding the glyphs: a morphological opening/closing wider than a glyph stroke
removes the text but keeps everything large (panels, name plates, gradients,
scenery), giving a per-pixel estimate of the local background. Pixels that
differ strongly from it are text; weaker neighbours connected to them are
anti-aliasing. Pixels of the opposite lightness polarity are an outline (if they
wrap the glyphs) or a drop shadow (if they are the glyphs shifted). We also
measure colours, ink bounds and stroke width. That drives both the erasing and
the restyled redraw.

Erasing picks the cheapest method that is exact for the background:
  flat colour  -> fill with that colour (typical app UI)
  smooth       -> least-squares quadratic surface (gradients, vignettes)
  textured     -> OpenCV Telea inpainting of only the glyph pixels (games, manga)
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .datatypes import LineStyle, OcrLine, Rect, TextBlock, rect_pad

_RNG = np.random.default_rng(0)
_K3 = np.ones((3, 3), np.uint8)


def _bgr_to_rgb(c) -> tuple[int, int, int]:
    return (int(c[2]), int(c[1]), int(c[0]))


def _odd(v: float, lo: int = 3, hi: int = 255) -> int:
    k = int(np.clip(round(v), lo, hi))
    return k if k % 2 else k + 1


def _local_background(img_bgr: np.ndarray, rect: Rect, thickness: int) -> np.ndarray:
    """Estimate the background under a text line.

    1. White top-hat (image - opening) finds light structures thinner than the
       kernel, black top-hat (closing - image) dark ones. Shapes larger than the
       kernel - a name plate barely taller than its text, a button, a gradient -
       never show up, so their edges are untouched.
    2. The more plentiful polarity is the glyph body. The other polarity counts
       only where it hugs the body and differs from the surrounding background:
       that is an outline or a drop shadow. A strip of plain background between
       glyphs and an edge (descenders above a button border, counters inside
       dark glyphs) has the background's colour and is rejected.
    3. Inpaint those pixels from the nearest background (Telea), which does not
       reach across edges the way a blur would.
    It runs on the rect plus a margin so shapes cut by the box edge are judged whole.
    """
    H, W = img_bgr.shape[:2]
    k = _odd(0.3 * thickness, 3, 101)
    cx0, cy0, cx1, cy1 = rect_pad(rect, max(k, thickness // 2) + 2, (W, H))
    region = np.ascontiguousarray(img_bgr[cy0:cy1, cx0:cx1])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    r16 = region.astype(np.int16)
    light = (r16 - cv2.morphologyEx(region, cv2.MORPH_OPEN, kernel)).max(axis=2) > 12
    dark = (cv2.morphologyEx(region, cv2.MORPH_CLOSE, kernel).astype(np.int16) - r16).max(axis=2) > 12

    x0, y0, x1, y1 = rect
    inner = (slice(y0 - cy0, y1 - cy0), slice(x0 - cx0, x1 - cx0))
    plain = ~(light | dark)
    ref = (np.median(region[inner][plain[inner]], axis=0) if plain[inner].any()
           else np.median(region[inner].reshape(-1, 3), axis=0))
    distinct = np.abs(r16 - ref.astype(np.int16)).max(axis=2) > 20
    hole = cv2.dilate(((light | dark) & distinct).astype(np.uint8), _K3)
    # The background is smooth, so inpaint at reduced resolution: much faster, same result.
    s = 2 if thickness >= 24 else 1
    h, w = region.shape[:2]
    if s > 1:
        small = cv2.resize(region, (w // s, h // s), interpolation=cv2.INTER_AREA)
        # Any coverage counts, so thin strokes survive the downscale.
        small_hole = (cv2.resize(hole * 255, (w // s, h // s), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        small_hole = cv2.dilate(small_hole, _K3)
        filled = cv2.resize(cv2.inpaint(small, small_hole * 255, 3, cv2.INPAINT_TELEA), (w, h), interpolation=cv2.INTER_LINEAR)
        bg = region.copy()
        bg[hole.astype(bool)] = filled[hole.astype(bool)]
    else:
        bg = cv2.inpaint(region, hole * 255, 3, cv2.INPAINT_TELEA)
    return bg[inner]


def analyze_line(img_bgr: np.ndarray, line: OcrLine) -> Optional[LineStyle]:
    H, W = img_bgr.shape[:2]
    # A margin beyond the OCR box catches drop shadows and outlines that stick out of it.
    x0, y0, x1, y1 = rect_pad(line.rect, max(2, int(round(0.15 * line.thickness))), (W, H))
    crop = img_bgr[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    if h < 5 or w < 5:
        return None

    bg_est = _local_background(img_bgr, (x0, y0, x1, y1), min(h, w))
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_bg = cv2.cvtColor(bg_est, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.linalg.norm(lab - lab_bg, axis=2)
    peak = float(np.percentile(diff, 99.5))
    if peak < 15:
        return None
    core = diff > max(12.0, 0.35 * peak)
    loose = diff > max(6.0, 0.12 * peak)
    # Hysteresis: keep weak (anti-aliased) pixels only where they touch a strong one.
    n, cc = cv2.connectedComponents(loose.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(cc[core])] = True
    keep[0] = False
    mask = keep[cc]
    lx0, ly0, lx1, ly1 = line.rect
    clutter = _clutter(mask, line.vertical, (lx0 - x0, ly0 - y0, lx1 - x0, ly1 - y0))
    if clutter.any():
        mask, core = mask & ~clutter, core & ~clutter
    own = _own_rows(core, mask, line.vertical, (ly0 - y0, ly1 - y0) if not line.vertical else (lx0 - x0, lx1 - x0))
    if own is not None:
        mask, core = _limit_rows(mask, own, line.vertical), _limit_rows(core, own, line.vertical)
    if core.sum() < 6:
        return None

    # ---- glyph colours: one fill colour, optionally an outline around it or a drop shadow
    fill = core.copy()
    outline = np.zeros_like(core)
    shadow = np.zeros_like(core)
    shadow_off = (0, 0)
    if line.thickness >= 18:
        # Outlines and shadows have the opposite polarity to the glyph fill: white text gets a
        # black outline/shadow. Anti-aliasing and ClearType fringes lie between fill and
        # background in lightness, so they never count as opposite.
        dL = lab[..., 0] - lab_bg[..., 0]
        strongest = core & (diff >= np.quantile(diff[core], 0.5))
        pol = 1.0 if np.median(dL[strongest]) >= 0 else -1.0
        opp = mask & (pol * dL < -20)
        body = core & ~opp
        if body.sum() >= 10 and opp.sum() >= max(10, 0.12 * body.sum()):
            edge = body & ~cv2.erode(body.astype(np.uint8), _K3).astype(bool)
            near_opp = cv2.dilate(opp.astype(np.uint8), _K3).astype(bool)
            wrap = near_opp[edge].mean() if edge.any() else 0.0
            # Outlines touch ~70-100% of the glyph edge; a diagonal drop shadow at most ~50%.
            if wrap >= 0.6:
                fill, outline = body, opp
            else:
                off = _shadow_offset(body, opp, max(2, int(round(0.15 * line.thickness))))
                if off is not None:
                    fill, shadow, shadow_off = body, opp, off

    # Rank by lightness contrast: ClearType fringes are colourful (large Lab distance) but
    # only partly cover the pixel, so the true glyph colour is where lightness differs most.
    dl = np.abs(lab[..., 0] - lab_bg[..., 0])
    strong = fill & (dl >= np.quantile(dl[fill], 0.6))
    if strong.sum() < 3:
        strong = fill
    fg_bgr = _text_color(crop[strong], lab[strong], float(np.median(lab_bg[..., 0][fill])), lab[fill])

    outline_rgb = None
    outline_px = 0.0
    if outline.any():
        outline_rgb = _bgr_to_rgb(_dominant_color(crop[outline])[0])
        er = cv2.erode(fill.astype(np.uint8), _K3).astype(bool)
        perim = max(1, int((fill & ~er).sum()))
        outline_px = float(np.clip(outline.sum() / perim, 1.0, 0.2 * min(h, w)))
    shadow_rgb = _bgr_to_rgb(_dominant_color(crop[shadow])[0]) if shadow.any() else None

    non_text = ~cv2.dilate(mask.astype(np.uint8), _K3).astype(bool)
    bg_pix = crop[non_text]
    if len(bg_pix) < 4:
        bg_pix = bg_est.reshape(-1, 3)
    bg_bgr = np.median(bg_pix, axis=0)
    bg_lab = lab[non_text]
    bg_flat = bool(len(bg_lab) > 3 and float(bg_lab.std(axis=0).max()) < 4.0)

    # Ink bounds from the confident pixels: faint outlines and halos would inflate them.
    ink_src = (fill | outline) if outline.any() else (fill if shadow.any() else core)
    found = _ink_bounds(ink_src, line.vertical)
    if found is None:
        return None
    (ix0, iy0, ix1, iy1), (b0, b1) = found
    off = x0 if line.vertical else y0

    stroke, soft = None, False
    if not outline.any() and not shadow.any():
        stroke = _soft_stroke(crop, bg_est, fg_bgr, mask)
        soft = stroke is not None
    if stroke is None:
        dt = cv2.distanceTransform(fill.astype(np.uint8), cv2.DIST_L2, 3)
        ridge = (dt > 0) & (dt >= cv2.dilate(dt, _K3))
        stroke = float(max(1.0, 2.0 * np.median(dt[ridge]) - 1.0)) if ridge.any() else 1.0

    return LineStyle(
        mask=mask,
        rect=(x0, y0, x1, y1),
        fg=_bgr_to_rgb(fg_bgr),
        bg=_bgr_to_rgb(bg_bgr),
        outline=outline_rgb,
        outline_px=outline_px,
        shadow=shadow_rgb,
        shadow_offset=shadow_off,
        ink=(x0 + ix0, y0 + iy0, x0 + ix1, y0 + iy1),
        band=(off + b0, off + b1),
        stroke_px=stroke,
        bg_flat=bg_flat,
        stroke_soft=soft,
    )


def _clutter(mask: np.ndarray, vertical: bool, box: Rect) -> np.ndarray:
    """Shapes in the crop that are not glyphs of this line.

    The crop has a margin around the OCR box (box, in crop coordinates), so a glyph never
    reaches the crop edge with most of itself outside the box, nor spans the crop from top
    to bottom (left to right for vertical text). What does is a speech bubble's outline,
    the artwork around a bubble, or a panel border passing by.
    """
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    h, w = mask.shape
    left, top = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
    right, bottom = left + stats[:, cv2.CC_STAT_WIDTH], top + stats[:, cv2.CC_STAT_HEIGHT]
    if vertical:
        crossing = (left == 0) & (right == w)
    else:
        crossing = (top == 0) & (bottom == h)
    touching = (left == 0) | (top == 0) | (right == w) | (bottom == h)
    bx0, by0, bx1, by1 = (max(0, v) for v in box)
    inside = np.bincount(cc[by0:by1, bx0:bx1].ravel(), minlength=n)
    hit = crossing | (touching & (inside < 0.5 * stats[:, cv2.CC_STAT_AREA]))
    hit[0] = False
    return hit[cc]


def _own_rows(core: np.ndarray, mask: np.ndarray, vertical: bool, box: tuple[int, int]) -> Optional[tuple[int, int]]:
    """The rows (columns, for vertical text) of the crop that hold this line's own glyphs.

    With tight line spacing the OCR box is taller than the text and overlaps the lines
    above and below; a speech bubble's outline can cut through it too. Those show up as
    separate runs of strong ink rows, set apart by a gap. Keep the run with the most ink
    inside the OCR box (box = its rows in crop coordinates), plus runs hugging it (accents,
    dots, an underline: closer than a fifth of the glyph height). A run that is further
    away, or that runs (through faint ink, in `mask`) into the crop edge, belongs to
    another line. None when there is nothing to cut.
    """
    prof = (core.T if vertical else core).sum(axis=1)
    faint = (mask.T if vertical else mask).sum(axis=1) > 0
    on = np.r_[0, (prof > 0).astype(np.int8), 0]
    edges = np.flatnonzero(np.diff(on))
    runs = list(zip(edges[::2], edges[1::2]))  # [start, end)
    if len(runs) < 2:
        return None
    b0, b1 = max(0, box[0]), min(len(prof), box[1])
    inside = [prof[max(s, b0):min(e, b1)].sum() for s, e in runs]
    main = int(np.argmax(inside))
    lo, hi = runs[main]
    near = 0.2 * (hi - lo) + 1
    n = len(prof)
    cut = False
    for i, (s, e) in enumerate(runs):
        if i == main:
            continue
        gap = s - runs[main][1] if s >= runs[main][1] else runs[main][0] - e
        while s > 0 and faint[s - 1]:
            s -= 1
        while e < n and faint[e]:
            e += 1
        if s == 0 or e == n or gap > near:
            cut = True  # sticks out of the crop, or stands apart: another line's
        else:
            lo, hi = min(lo, s), max(hi, e)
    return (int(lo), int(hi)) if cut else None


def _limit_rows(m: np.ndarray, rows: tuple[int, int], vertical: bool) -> np.ndarray:
    """m with everything outside rows [lo, hi) (columns if vertical) cleared, keeping a 1 px fringe."""
    lo, hi = max(0, rows[0] - 1), rows[1] + 1
    out = np.zeros_like(m)
    if vertical:
        out[:, lo:hi] = m[:, lo:hi]
    else:
        out[lo:hi] = m[lo:hi]
    return out


def _soft_stroke(crop: np.ndarray, bg: np.ndarray, fg_bgr: np.ndarray, mask: np.ndarray) -> Optional[float]:
    """Mean stroke width with sub-pixel precision: 2 x ink area / outline length.

    The ink area counts anti-aliased edge pixels by how much of the text colour they
    hold (in sRGB, where fonts are blended), so regular and semibold weights, which
    differ by a fraction of a pixel, can be told apart.
    """
    d = np.asarray(fg_bgr, np.float32) - bg.astype(np.float32)
    n2 = (d * d).sum(axis=2)
    ok = n2 > 30.0 ** 2
    if ok.mean() < 0.5:
        return None  # text barely differs from its background: coverage is unreliable
    alpha = ((crop.astype(np.float32) - bg) * d).sum(axis=2) / np.where(ok, n2, 1.0)
    region = cv2.dilate(mask.astype(np.uint8), _K3).astype(bool) & ok
    alpha = np.clip(alpha, 0.0, 1.0) * region
    solid = (alpha >= 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(solid, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    if perimeter < 8:
        return None
    return float(2.0 * alpha.sum() / perimeter)


def _shift(m: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(m)
    h, w = m.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        m[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
    return out


def _shadow_offset(fill: np.ndarray, other: np.ndarray, max_shift: int) -> Optional[tuple[int, int]]:
    """Find (dx, dy) such that `other` is the part of `fill` shifted by it that fill does not cover."""
    n_other = int(other.sum())
    if n_other < 10:
        return None
    best, best_score = None, 0.0
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            if dx == 0 and dy == 0:
                continue
            expected = _shift(fill, dx, dy) & ~fill
            n_exp = int(expected.sum())
            if n_exp == 0:
                continue
            hit = int((expected & other).sum())
            score = min(hit / n_other, hit / n_exp)
            if score > best_score:
                best, best_score = (dx, dy), score
    return best if best_score >= 0.5 else None


def _text_color(pix_bgr: np.ndarray, pix_lab: np.ndarray, bg_L: float, all_lab: np.ndarray) -> np.ndarray:
    """Glyph colour, robust to ClearType sub-pixel tinting.

    Text big enough to have solid stroke cores: the most common pixel colour is exact.
    Small ClearType text has no untinted pixel at all; then take the lightness from the
    extreme end (darkest pixels of dark text, lightest of light text) and, since the
    red/blue tints roughly cancel, snap to grey unless the text is clearly coloured.
    """
    dom, share = _dominant_color(pix_bgr)
    # Average chroma over every glyph pixel: red and blue fringes sit on opposite stroke
    # edges in equal numbers, but differ in lightness, so a lightness-ranked subset is biased.
    a, b = float(all_lab[:, 1].mean()), float(all_lab[:, 2].mean())
    grey_on_average = np.hypot(a - 128, b - 128) < 16
    dom_lab = cv2.cvtColor(dom.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    dom_is_fringe = grey_on_average and np.hypot(dom_lab[1] - 128, dom_lab[2] - 128) >= 16
    if share >= 0.3 and not dom_is_fringe:
        return dom
    Ls = pix_lab[:, 0]
    L = float(np.percentile(Ls, 15) if Ls.mean() < bg_L else np.percentile(Ls, 85))
    if grey_on_average:
        a = b = 128.0
    lab = np.array([[[L, a, b]]], np.float32).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0].astype(np.float32)


def _dominant_color(pix_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Most frequent colour (quantised) and the share of pixels that have it."""
    q = (pix_bgr // 8).astype(np.int32)
    keys = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    top = counts.argmax()
    return pix_bgr[keys == vals[top]].mean(axis=0), float(counts[top]) / len(keys)


def _ink_bounds(mask: np.ndarray, vertical: bool):
    """Tight glyph bounds, ignoring specks of background texture that slipped into the mask.

    Returns ((x0, y0, x1, y1), (band0, band1)) where the band is the dense core of
    the line across the reading direction (the x-height zone for Latin text).
    """
    m = mask.T if vertical else mask
    rows = m.sum(axis=1)
    if rows.max() == 0:
        return None
    band = np.flatnonzero(rows >= 0.3 * rows.max())
    c0, c1 = int(band[0]), int(band[-1]) + 1
    core_h = c1 - c0
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        top, hh = stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_HEIGHT]
        if top < c1 and top + hh > c0 and hh <= 2.4 * core_h + 2:
            keep[i] = True
    kept = keep[cc]
    r_idx = np.flatnonzero(kept.any(axis=1))
    c_idx = np.flatnonzero(kept.any(axis=0))
    if len(r_idx) == 0:
        return None
    if vertical:  # undo the transpose
        return (int(r_idx[0]), int(c_idx[0]), int(r_idx[-1]) + 1, int(c_idx[-1]) + 1), (c0, c1)
    return (int(c_idx[0]), int(r_idx[0]), int(c_idx[-1]) + 1, int(r_idx[-1]) + 1), (c0, c1)


# ---------------------------------------------------------------- erasing

def build_text_mask(shape: tuple[int, int], styles: list[LineStyle]) -> np.ndarray:
    m = np.zeros(shape, bool)
    for st in styles:
        x0, y0, x1, y1 = st.rect
        m[y0:y1, x0:x1] |= st.mask
    return m


def block_region(b: TextBlock, size: tuple[int, int]) -> Rect:
    """The rectangle a block's erasing and redrawing may touch (size = (width, height))."""
    em = b.style.font_px if b.style else 16.0
    return rect_pad(_union(st.rect for st in b.styles), max(2, int(round(0.25 * em))), size)


def erase_blocks(img_bgr: np.ndarray, blocks: list[TextBlock], all_text: np.ndarray) -> np.ndarray:
    """Return a copy of img with the glyphs of `blocks` replaced by reconstructed background.

    all_text marks every detected glyph (also of blocks left untouched) so it is never
    used as a background sample.
    """
    out = img_bgr.copy()
    H, W = img_bgr.shape[:2]
    for b in blocks:
        em = b.style.font_px if b.style else 16.0
        x0, y0, x1, y1 = block_region(b, (W, H))
        m = np.zeros((y1 - y0, x1 - x0), bool)
        for st in b.styles:
            sx0, sy0, sx1, sy1 = st.rect
            m[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] |= st.mask
        flat = all(st.bg_flat for st in b.styles)
        # On textured backgrounds leave no half-erased edge pixels: inpainting would smear them.
        grow = max(1, int(round(0.06 * em))) if flat else max(2, int(round(0.12 * em)))
        m_u8 = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
        fill = m_u8.astype(bool)
        known = ~fill & ~all_text[y0:y1, x0:x1]
        crop = out[y0:y1, x0:x1]
        _restore_region(crop, fill, known, flat_hint=flat, em=em)
    return out


def _restore_region(crop: np.ndarray, fill: np.ndarray, known: np.ndarray, flat_hint: bool, em: float) -> None:
    if not fill.any():
        return
    # Judge the background from a thin ring right around the glyphs, so icons or
    # borders elsewhere in the region do not spoil an otherwise flat background.
    rw = max(2, int(round(0.15 * em)))
    ring = cv2.dilate(fill.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rw + 1, 2 * rw + 1))).astype(bool) & known
    samples = ring if ring.sum() >= 12 else known
    kpx = crop[samples].astype(np.float32)
    if len(kpx) < 12:
        _inpaint(crop, fill, em)
        return
    med = np.median(kpx, axis=0)
    spread = np.median(np.abs(kpx - med), axis=0).max() * 1.4826
    if spread < 2.0 or (flat_hint and spread < 3.0):
        crop[fill] = med.astype(np.uint8)
        return
    if _fill_smooth(crop, fill, samples):
        return
    _inpaint(crop, fill, em)


def _fill_smooth(crop: np.ndarray, fill: np.ndarray, known: np.ndarray, max_rms: float = 4.0) -> bool:
    """Fit a quadratic colour surface to the known pixels; use it if it explains them well."""
    h, w = known.shape
    ys, xs = np.nonzero(known)
    if len(xs) < 30:
        return False
    if len(xs) > 6000:
        sel = _RNG.choice(len(xs), 6000, replace=False)
        ys, xs = ys[sel], xs[sel]
    sx, sy = max(1, w - 1), max(1, h - 1)

    def basis(xx, yy):
        u, v = xx / sx, yy / sy
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)

    A = basis(xs.astype(np.float32), ys.astype(np.float32))
    Y = crop[ys, xs].astype(np.float32)
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    rms = float(np.sqrt(np.mean((A @ coef - Y) ** 2)))
    if rms > max_rms:
        return False
    fy, fx = np.nonzero(fill)
    vals = basis(fx.astype(np.float32), fy.astype(np.float32)) @ coef
    crop[fy, fx] = np.clip(vals + 0.5, 0, 255).astype(np.uint8)
    return True


def _inpaint(crop: np.ndarray, fill: np.ndarray, em: float) -> None:
    radius = max(3, int(round(0.25 * em)))
    res = cv2.inpaint(np.ascontiguousarray(crop), fill.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)
    crop[fill] = res[fill]


def _union(rects) -> Rect:
    rects = list(rects)
    x0 = min(r[0] for r in rects)
    y0 = min(r[1] for r in rects)
    x1 = max(r[2] for r in rects)
    y1 = max(r[3] for r in rects)
    return (x0, y0, x1, y1)
