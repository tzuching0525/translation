"""Script detection and text joining helpers (no network, no models)."""
from __future__ import annotations

import re
import unicodedata

_LATIN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž]")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž]{2,}")

CJK_TARGETS = {"zh-TW", "zh-CN", "zh", "ja", "ko"}


def _is_kana(ch: str) -> bool:
    o = ord(ch)
    return 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9D


def _is_han(ch: str) -> bool:
    o = ord(ch)
    return 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2FA1F


def _is_hangul(ch: str) -> bool:
    o = ord(ch)
    return 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F


def script_counts(text: str) -> dict[str, int]:
    c = {"latin": 0, "kana": 0, "han": 0, "hangul": 0, "digit": 0}
    for ch in text:
        if ch.isdigit():
            c["digit"] += 1
        elif _is_kana(ch):
            c["kana"] += 1
        elif _is_han(ch):
            c["han"] += 1
        elif _is_hangul(ch):
            c["hangul"] += 1
        elif _LATIN_RE.match(ch):
            c["latin"] += 1
    return c


def guess_lang(text: str) -> str:
    """Rough language from the writing system: ja, ko, zh, en (any Latin) or none."""
    c = script_counts(text)
    if c["kana"] > 0:
        return "ja"
    if c["hangul"] > 0:
        return "ko"
    if c["han"] > 0 and c["han"] >= c["latin"]:
        return "zh"
    if _WORD_RE.search(text):
        return "en"
    return "none"


def is_cjk_text(text: str) -> bool:
    c = script_counts(text)
    return c["kana"] + c["han"] + c["hangul"] >= max(1, c["latin"])


def lang_family(code: str) -> str:
    code = (code or "").lower()
    if code.startswith("zh"):
        return "zh"
    return code.split("-")[0]


def should_translate(text: str, lang: str, source: str, target: str, han_as_japanese: bool) -> bool:
    """Decide locally, without a network call, whether a block needs translating.

    lang:   result of guess_lang for this block
    source: configured source language ("auto" or a code)
    han_as_japanese: the screen is mostly Japanese, so kanji-only text is Japanese too
    """
    if lang == "none":
        return False
    if lang == "zh" and han_as_japanese:
        lang = "ja"
    if lang == lang_family(target):
        return False  # already in the target language (e.g. Chinese UI text when translating to zh-TW)
    if source == "auto":
        return True
    sfam = lang_family(source)
    if lang == "en":
        # guess_lang reports every Latin-script language as "en".
        return sfam not in {"ja", "zh", "ko"}
    return lang == sfam


def join_lines(lines: list[str], cjk: bool) -> str:
    """Join OCR lines of one paragraph into a single string for translation."""
    out = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if not out:
            out = ln
        elif cjk:
            out += ln
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and ln[:1].islower():
            out = out[:-1] + ln  # re-join a hyphenated word
        else:
            out += " " + ln
    return out


def normalize_ocr_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text) if _needs_nfkc(text) else text
    return re.sub(r"\s+", " ", text).strip()


def _needs_nfkc(text: str) -> bool:
    # Full-width Latin letters/digits from OCR ("ＨＰ") read better normalized; keep CJK punctuation.
    return any(0xFF10 <= ord(ch) <= 0xFF5A for ch in text)
