"""Offline translation: NLLB-200 run by CTranslate2 on the CPU.

Free, no limits, and nothing leaves the computer. Texts are translated one
sentence at a time (given several, NLLB tends to drop some of them), except
that a tiny sentence such as "Wait!" stays with the next one: alone, it is
easily mistranslated. Everything is translated in one batch.
Traditional Chinese is produced by translating to Simplified Chinese, which
NLLB has far more training data for, and converting with OpenCC's Taiwan
profile (s2twp), which also switches to Taiwanese wording (软件 -> 軟體).
"""
from __future__ import annotations

import logging
import os
import re
import threading

from . import glossary
from .models import ModelSpec, is_installed, model_dir
from .translate import TranslateError, Translator

log = logging.getLogger(__name__)

NLLB = {"en": "eng_Latn", "ja": "jpn_Jpan", "ko": "kor_Hang", "zh-CN": "zho_Hans", "zh-TW": "zho_Hant"}

_SENT_LATIN = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[\"'(\[]?[A-Z0-9])")
_SENT_CJK = re.compile(r"[^。！？!?]*[。！？!?]+[」』）)\"']*|[^。！？!?]+$")
_ENDS_SENTENCE = re.compile(r"[.!?。！？…:：]['\")」』）]*\s*$")
_CJK = "\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff"
_PUNCT_ZH = {",": "，", ".": "。", "!": "！", "?": "？", ":": "：", ";": "；"}
_PUNCT_JA = dict(_PUNCT_ZH, **{",": "、"})
# ASCII punctuation right after a CJK character (not a decimal point or version number).
_ASCII_PUNCT = re.compile(rf"(?<=[{_CJK}])\s*(\.{{3}}|[,.!?:;])(?![\d.])\s*")


def cjk_punctuation(text: str, target: str) -> str:
    """NLLB writes Chinese and Japanese with ASCII punctuation; use the full-width forms."""
    table = _PUNCT_JA if target == "ja" else _PUNCT_ZH
    return _ASCII_PUNCT.sub(lambda m: "…" if m.group(1) == "..." else table[m.group(1)], text)


TINY_CHARS = {"en": 12, "ja": 6, "zh": 6}   # sentences shorter than this are kept with a neighbour
SHORT_TOKENS = 6                            # an output much longer than such a short input is suspect


def chunk_text(text: str, lang: str) -> list[str]:
    """The text's sentences, with tiny ones joined to the next (or, at the end, the previous)."""
    tiny = TINY_CHARS.get(lang, 12)
    sep = "" if lang in ("ja", "zh") else " "
    chunks: list[str] = []
    for sent in split_sentences(text, lang):
        if chunks and len(chunks[-1]) < tiny:
            chunks[-1] += sep + sent
        else:
            chunks.append(sent)
    if len(chunks) > 1 and len(chunks[-1]) < tiny:
        last = chunks.pop()
        chunks[-1] += sep + last
    return chunks


def split_sentences(text: str, lang: str) -> list[str]:
    text = " ".join(text.split()) if lang not in ("ja", "zh") else text.replace("\n", "")
    if lang in ("ja", "zh"):
        parts = [p.strip() for p in _SENT_CJK.findall(text)]
    else:
        parts = [p.strip() for p in _SENT_LATIN.split(text)]
    return [p for p in parts if p] or [text]


class OfflineTranslator(Translator):
    def __init__(self, spec: ModelSpec, threads: int = 0, beam_size: int = 2):
        self.spec = spec
        self.name = f"offline:{spec.name}"
        cpus = threads or os.cpu_count() or 4
        # A few batches in parallel, each on a few threads, finishes a page sooner than one
        # batch on all threads (measured on a 6-core CPU: 5.6 s instead of 7.2 s).
        self.parallel = 3 if cpus >= 8 else 1
        self.threads = max(1, min(8, cpus // self.parallel))
        self.beam_size = beam_size
        self._lock = threading.Lock()
        self._tr = None
        self._sp = None
        self._cc: dict[str, object] = {}

    @property
    def installed(self) -> bool:
        return is_installed(self.spec)

    def load(self) -> None:
        with self._lock:
            if self._tr is not None:
                return
            if not self.installed:
                raise TranslateError("offline model not downloaded")
            import ctranslate2
            import sentencepiece

            d = model_dir(self.spec)
            # From bytes: SentencePiece can't open paths with non-ASCII characters (a Chinese user name).
            self._sp = sentencepiece.SentencePieceProcessor(
                model_proto=(d / "sentencepiece.bpe.model").read_bytes())
            self._tr = ctranslate2.Translator(str(d), device="cpu", compute_type="int8",
                                              inter_threads=self.parallel, intra_threads=self.threads)
            log.info("offline model %s loaded (%d x %d threads)", self.spec.name, self.parallel, self.threads)

    def _convert(self, text: str, profile: str) -> str:
        cc = self._cc.get(profile)
        if cc is None:
            import opencc

            cc = self._cc[profile] = opencc.OpenCC(profile)
        return cc.convert(text)

    def _source_code(self, text: str, source: str) -> str:
        if source in ("zh", "zh-TW", "zh-CN"):
            # Traditional input reads better as zho_Hant: tell them apart by what OpenCC would change.
            return "zho_Hant" if self._convert(text, "t2s") != text else "zho_Hans"
        return NLLB.get(source) or ("jpn_Jpan" if re.search(r"[\u3040-\u30ff]", text) else "eng_Latn")

    def _run(self, batch: list[list[str]], tgt: str, limit: int) -> list[list[str]]:
        res = self._tr.translate_batch(
            batch, target_prefix=[[tgt]] * len(batch), beam_size=self.beam_size,
            max_batch_size=256, batch_type="tokens", max_input_length=256,
            max_decoding_length=limit, repetition_penalty=1.1)
        return [r.hypotheses[0] for r in res]

    def translate_batch(self, texts: list[str], source: str, target: str) -> list[str]:
        fixed = [glossary.lookup(t, source, target, self._convert) for t in texts]
        todo = [i for i, f in enumerate(fixed) if f is None]
        if todo:
            for i, r in zip(todo, self._translate([texts[i] for i in todo], source, target)):
                fixed[i] = r
        return [f or "" for f in fixed]

    def _translate(self, texts: list[str], source: str, target: str) -> list[str]:
        self.load()
        tgt = "zho_Hans" if target in ("zh-TW", "zh-CN") else NLLB.get(target)
        if tgt is None:
            raise TranslateError(f"unsupported target language {target}")
        lang = "ja" if source == "ja" else "zh" if source.startswith("zh") else "en"
        pieces: list[tuple[int, str, str]] = []   # (text index, chunk, source code)
        for i, t in enumerate(texts):
            for c in chunk_text(t, lang):
                pieces.append((i, c, self._source_code(c, source)))
        batch = [[code] + self._sp.encode(c, out_type=str) + ["</s>"] for _, c, code in pieces]
        try:
            hyps = self._run(batch, tgt, 256)
            # Given room, NLLB sometimes invents a whole sentence for a one-word input
            # ("General", a name). Translate those again with a tight length limit.
            odd = [j for j, b in enumerate(batch)
                   if len(b) - 2 <= SHORT_TOKENS and len(hyps[j]) > 3 * (len(b) - 2) + 6]
            if odd:
                for j, h in zip(odd, self._run([batch[j] for j in odd], tgt, 2 * SHORT_TOKENS + 4)):
                    hyps[j] = h
        except Exception as e:  # noqa: BLE001
            raise TranslateError(f"offline translation failed: {e}") from e
        out: list[list[str]] = [[] for _ in texts]
        for (i, _, _), h in zip(pieces, hyps):
            toks = [t for t in h if t != "<unk>"]   # would print as "⁇"
            if toks and toks[0] == tgt:
                toks = toks[1:]
            out[i].append(self._sp.decode(toks).strip())
        cjk = target in ("zh-TW", "zh-CN", "ja")
        res = [("" if cjk else " ").join(p for p in parts if p) for parts in out]
        # NLLB ends most outputs with a full stop; a label without one ("Reduce motion") keeps none.
        res = [r if _ENDS_SENTENCE.search(t) else r.rstrip("。.") or r for t, r in zip(texts, res)]
        if cjk:
            res = [cjk_punctuation(r, target) for r in res]
        if target == "zh-TW":
            res = [self._convert(r, "s2twp") for r in res]
        return res
