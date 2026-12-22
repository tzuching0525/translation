"""Pipeline tests on the bundled sample screenshots (offline: uses the echo translator)."""
import numpy as np
import pytest

from conftest import load_sample
from screen_translator.datatypes import rect_intersects
from screen_translator.layout import build_blocks
from screen_translator.restore import build_text_mask, erase_blocks


def _block(blocks, needle):
    for b in blocks:
        if needle in b.text:
            return b
    raise AssertionError(f"{needle!r} not found in {[b.text for b in blocks]}")


def test_ui_light_blocks_and_colours(ocr):
    img = load_sample("ui_light.png")
    blocks = build_blocks(img, ocr.recognize(img))
    title = _block(blocks, "Appearance")
    assert max(title.style.fg) < 60                       # near-black heading
    apply_ = _block(blocks, "Apply")
    assert min(apply_.style.fg) > 220                     # white text on the blue button
    para = _block(blocks, "Choose how the application")
    assert "saved automatically" in para.text             # two OCR lines merged into one paragraph
    version = _block(blocks, "Version")
    assert not version.style.bold


def test_game_styles(ocr):
    img = load_sample("game_en.png")
    blocks = build_blocks(img, ocr.recognize(img))
    dialog = _block(blocks, "hurry")
    assert dialog.style.outline is not None
    name = _block(blocks, "Aria")
    r, g, b = name.style.fg
    assert r > 230 and 190 < g < 250 and b < 170          # yellow name
    hud = _block(blocks, "HP")
    assert hud.style.shadow is not None and hud.style.shadow_offset == (2, 2)


def test_manga_vertical(ocr):
    img = load_sample("manga_ja.png")
    blocks = build_blocks(img, ocr.recognize(img))
    vertical = [b for b in blocks if b.vertical and b.lang == "ja"]
    assert vertical, [b.text for b in blocks]
    assert any(len(b.lines) >= 2 for b in vertical)       # columns of one bubble grouped


@pytest.mark.parametrize("name", ["ui_light.png", "ui_dark.png", "game_en.png", "game_ja.png", "manga_ja.png"])
def test_erased_text_is_gone(ocr, name):
    """After restoring the background, OCR must not find the original text there any more."""
    img = load_sample(name)
    blocks = [b for b in build_blocks(img, ocr.recognize(img)) if b.lang != "none"]
    mask = build_text_mask(img.shape[:2], [s for b in blocks for s in b.styles])
    restored = erase_blocks(img, blocks, mask)
    def inside_share(r, b):
        ix = max(0, min(r[2], b[2]) - max(r[0], b[0]))
        iy = max(0, min(r[3], b[3]) - max(r[1], b[1]))
        return ix * iy / max(1, (r[2] - r[0]) * (r[3] - r[1]))

    # Only detections lying mostly inside an erased block count (OCR occasionally "reads"
    # scenery such as rain streaks, which has nothing to do with erasing).
    left = [ln for ln in ocr.recognize(restored)
            if len(ln.text) >= 2 and any(rect_intersects(ln.rect, b.rect) and inside_share(ln.rect, b.rect) > 0.5
                                         for b in blocks)]
    assert not left, [ln.text for ln in left]


def test_full_pipeline_offline(ocr, qapp):
    from screen_translator.pipeline import Pipeline
    from screen_translator.render import Renderer
    from screen_translator.translate import CachedTranslator, EchoTranslator, TranslationCache

    img = load_sample("game_ja.png")
    pipe = Pipeline(ocr, CachedTranslator(EchoTranslator(), TranslationCache(None)), Renderer("zh-TW"),
                    "auto", "zh-TW")
    res = pipe.run(img, keep_composite=True)
    assert res.patches
    H, W = img.shape[:2]
    for p in res.patches:
        x0, y0, x1, y1 = p.rect
        assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
        assert p.rgba.shape == (y1 - y0, x1 - x0, 4)
        assert p.translation.startswith("〔")
    # outside the patches the composite is the untouched screen
    covered = np.zeros((H, W), bool)
    for p in res.patches:
        x0, y0, x1, y1 = p.rect
        covered[y0:y1, x0:x1] = True
    assert np.array_equal(res.composite[~covered], img[~covered])


def test_partial_results_are_shown_early(ocr, qapp):
    """Blocks whose translation is done are handed out while the others are still running."""
    import time

    from screen_translator.pipeline import Pipeline
    from screen_translator.render import Renderer
    from screen_translator.translate import CachedTranslator, TranslationCache, Translator

    class Slow(Translator):
        name = "slow"

        def translate_batch(self, texts, source, target, on_ready=None):
            res = [f"〔{t}〕" for t in texts]
            half = max(1, len(texts) // 2)
            on_ready(list(range(half)), res[:half])
            time.sleep(0.3)
            on_ready(list(range(half, len(texts))), res[half:])
            return res

    img = load_sample("web_en.png")
    pipe = Pipeline(ocr, CachedTranslator(Slow(), TranslationCache(None)), Renderer("zh-TW"), "auto", "zh-TW")
    seen = []
    res = pipe.run(img, on_partial=lambda patches: seen.append(patches))
    assert len(seen) == 1                                       # one preview, then the full result
    assert 0 < len(seen[0]) < len(res.patches)
    final = {p.source: p for p in res.patches}
    for p in seen[0]:
        assert p.source in final and p.translation == final[p.source].translation


def test_dense_page_structure(ocr):
    """Documentation page: weights, list items, links, code, consistent menu sizes."""
    from screen_translator.textutil import should_translate

    img = load_sample("web_en.png")
    blocks = build_blocks(img, ocr.recognize(img))
    for heading in ("Why tracking matters", "Before you begin", "Create your first board"):
        b = next(b for b in blocks if b.text == heading and b.style.font_px > 20)
        assert b.style.bold, heading                       # semibold H2s, all of them
    assert _block(blocks, "GETTING STARTED").style.bold
    assert not _block(blocks, "Most small teams").style.bold
    assert not _block(blocks, "Product").style.bold
    # stacked links and bullet items stay separate blocks
    links = [b for b in blocks if b.text in ("Why tracking matters", "Before you begin") and b.style.font_px < 20]
    assert len(links) == 2
    bullets = [b for b in blocks if b.text.startswith("•")]
    assert len(bullets) == 3
    # commands are left alone
    code = _block(blocks, "tracker init")
    assert not should_translate(code.text, code.lang, "auto", "zh-TW", False)
    # the left menu is one size, whatever letters each entry contains
    menu = [_block(blocks, t) for t in ("Introduction", "Quick start", "Invite your team", "Reminders",
                                        "Keyboard shortcuts", "Frequently asked questions")]
    sizes = {round(b.style.font_px, 1) for b in menu}
    assert len(sizes) == 1, sizes


def test_ocr_cache_after_scroll(ocr):
    img = load_sample("web_en.png")
    ocr.recognize(img)
    before = dict(ocr.stats)
    scrolled = img.copy()
    scrolled[60:-90] = img[150:]
    scrolled[-90:] = 255
    lines = ocr.recognize(scrolled)
    recognised = ocr.stats["recognised"] - before["recognised"]
    assert lines and recognised <= 0.2 * len(lines)   # moved lines come from the cache
