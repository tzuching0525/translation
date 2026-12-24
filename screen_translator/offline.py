"""Offline translation: NLLB-200 run by CTranslate2 on the CPU.

Free, no limits, and nothing leaves the computer. Texts are translated one
sentence at a time (given several, NLLB tends to drop some of them), except
that a tiny sentence such as "Wait!" stays with the next one: alone, it is
easily mistranslated. Everything is translated in one batch.
Traditional Chinese is produced by translating to Simplified Chinese, which
NLLB has far more training data for, and converting with OpenCC's Taiwan
profile (s2twp), which also switches to Taiwanese wording (软件 -> 軟體).
A model that writes Taiwan Traditional itself (ModelSpec.zh_code "zho_Hant")
is not converted for zh-TW.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import Callable, Optional

from . import glossary
from .models import ModelSpec, is_installed, model_dir
from .translate import TranslateError, Translator

log = logging.getLogger(__name__)

NLLB = {"en": "eng_Latn", "ja": "jpn_Jpan", "ko": "kor_Hang", "zh-CN": "zho_Hans", "zh-TW": "zho_Hant"}

_SENT_LATIN = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[\"'(\[]?[A-Z0-9])")
_SENT_CJK = re.compile(r"[^。！？!?]*[。！？!?]+[」』）)\"']*|[^。！？!?]+$")
_ENDS_SENTENCE = re.compile(r"[.!?。！？…:：]['\")」』）]*\s*$")
_LEADING_PUNCT = re.compile(r"^[\s,.;:，。、；：]+")
_CJK = "\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff"
_PUNCT_ZH = {",": "，", ".": "。", "!": "！", "?": "？", ":": "：", ";": "；"}
_PUNCT_JA = dict(_PUNCT_ZH, **{",": "、"})
# ASCII punctuation right after a CJK character (not a decimal point or version number).
_ASCII_PUNCT = re.compile(rf"(?<=[{_CJK}])\s*(\.{{3}}|[,.!?:;])(?![\d.])\s*")
# The tokenizer reads "……" as six dots, so a model taught to write it (a distilled student) gives
# "......", anywhere in the line ("......那為什麼").
_SIX_DOTS = re.compile(r"(?<![.\d])\.{6}(?![.\d])")


def cjk_punctuation(text: str, target: str) -> str:
    """NLLB writes Chinese and Japanese with ASCII punctuation; use the full-width forms."""
    table = _PUNCT_JA if target == "ja" else _PUNCT_ZH
    text = _SIX_DOTS.sub("……", text)
    return _ASCII_PUNCT.sub(lambda m: "…" if m.group(1) == "..." else table[m.group(1)], text)


TINY_CHARS = {"en": 12, "ja": 6, "zh": 6}   # sentences shorter than this are kept with a neighbour
SHORT_TOKENS = 6                            # an output much longer than such a short input is suspect
# Model score (mean log-probability per token) below which the translation of a short text is
# most likely invented: "待って！" -> "現在我們要做些什麼？" scores -1.28, "KOMONA!" -1.33, while
# right ones score -0.55 ("Where am I ?!?") to -1.16 ("WHAT?!!"). Those keep the original text.
GUARD_SCORE = -1.2
# Bump when translations change, so cached results of an older version are not reused.
LOGIC_VERSION = 2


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
        self.name = f"offline:{spec.name}:v{LOGIC_VERSION}"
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

    def _options(self, n: int, tgt: str, limit: int) -> dict:
        return dict(target_prefix=[[tgt]] * n, beam_size=self.beam_size, max_batch_size=256,
                    batch_type="tokens", max_input_length=256, max_decoding_length=limit,
                    repetition_penalty=1.1, return_scores=True)

    def _run(self, batch: list[list[str]], tgt: str, limit: int) -> tuple[list[list[str]], list[float]]:
        res = self._tr.translate_batch(batch, **self._options(len(batch), tgt, limit))
        return [r.hypotheses[0] for r in res], [r.scores[0] for r in res]

    def translate_batch(self, texts: list[str], source: str, target: str,
                        on_ready: Optional[Callable[[list[int], list[str]], None]] = None) -> list[str]:
        """Translate texts; on_ready(indices, results) hears about each one as soon as it is done."""
        fixed = [glossary.lookup(t, source, target, self._convert) for t in texts]
        done = [i for i, f in enumerate(fixed) if f is not None]
        if on_ready and done:
            on_ready(done, [fixed[i] for i in done])
        todo = [i for i, f in enumerate(fixed) if f is None]
        if todo:
            def ready(idx: list[int], res: list[str]) -> None:
                for j, r in zip(idx, res):
                    fixed[todo[j]] = r
                if on_ready:
                    on_ready([todo[j] for j in idx], res)
            self._translate([texts[i] for i in todo], source, target, ready)
        return [f or "" for f in fixed]

    def _translate(self, texts: list[str], source: str, target: str,
                   on_ready: Callable[[list[int], list[str]], None]) -> None:
        self.load()
        tgt = self.spec.zh_code if target in ("zh-TW", "zh-CN") else NLLB.get(target)
        if tgt is None:
            raise TranslateError(f"unsupported target language {target}")
        lang = "ja" if source == "ja" else "zh" if source.startswith("zh") else "en"
        owner: list[int] = []                         # text index of each piece
        batch: list[list[str]] = []
        for i, t in enumerate(texts):
            for c in chunk_text(t, lang):
                owner.append(i)
                batch.append([self._source_code(c, source)] + self._sp.encode(c, out_type=str) + ["</s>"])
        parts: list[list[int]] = [[] for _ in texts]
        for j, i in enumerate(owner):
            parts[i].append(j)
        try:
            # Asynchronous, so each text can be shown as soon as its pieces are done: the batch
            # runs on several threads and short texts finish long before a long paragraph.
            pending = self._tr.translate_batch(batch, asynchronous=True, **self._options(len(batch), tgt, 256))
            left = set(range(len(texts)))
            while left:
                ready = [i for i in sorted(left) if all(pending[j].done() for j in parts[i])]
                if not ready:
                    time.sleep(0.01)
                    continue
                left.difference_update(ready)
                on_ready(ready, [self._finish(texts[i], [pending[j].result() for j in parts[i]],
                                              [batch[j] for j in parts[i]], tgt, target) for i in ready])
        except TranslateError:
            raise
        except Exception as e:  # noqa: BLE001
            raise TranslateError(f"offline translation failed: {e}") from e

    def _finish(self, text: str, results: list, inputs: list[list[str]], tgt: str, target: str) -> str:
        """One text's translation from its pieces' results."""
        hyps = [r.hypotheses[0] for r in results]
        scores = [r.scores[0] for r in results]
        # Given room, NLLB sometimes invents a whole sentence for a one-word input
        # ("General", a name). Translate those again with a tight length limit.
        odd = [j for j, b in enumerate(inputs) if len(b) - 2 <= SHORT_TOKENS and len(hyps[j]) > 3 * (len(b) - 2) + 6]
        if odd:
            h2, s2 = self._run([inputs[j] for j in odd], tgt, 2 * SHORT_TOKENS + 4)
            for j, h, sc in zip(odd, h2, s2):
                hyps[j], scores[j] = h, sc
        # A short text on its own (an exclamation, a name) that the model is unsure about:
        # better to leave the original than to show an invented sentence.
        if len(inputs) == 1 and len(inputs[0]) - 2 <= SHORT_TOKENS and scores[0] < GUARD_SCORE:
            return text
        out = []
        for h in hyps:
            toks = [t for t in h if t != "<unk>"]   # would print as "⁇"
            if toks and toks[0] == tgt:
                toks = toks[1:]
            out.append(self._sp.decode(toks).strip())
        cjk = target in ("zh-TW", "zh-CN", "ja")
        r = ("" if cjk else " ").join(p for p in out if p)
        # NLLB ends most outputs with a full stop; a label without one ("Reduce motion") keeps none.
        if not _ENDS_SENTENCE.search(text):
            r = r.rstrip("。.") or r
        # ...and when it drops a leading interjection ("Oh shoot, I fell asleep"), its comma stays.
        if not _LEADING_PUNCT.match(text):
            r = _LEADING_PUNCT.sub("", r) or r
        if cjk:
            r = cjk_punctuation(r, target)
        if target == "zh-TW" and tgt == "zho_Hans":
            r = self._convert(r, "s2twp")
        elif target == "zh-CN" and tgt == "zho_Hant":
            r = self._convert(r, "tw2sp")
        return r
