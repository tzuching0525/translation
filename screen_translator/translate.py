"""Translation engines and a persistent cache.

The default engine is the keyless Google Translate web endpoint
(translate.googleapis.com, client=gtx). It needs no account, API key or
billing, so it cannot incur charges. It is unofficial: Google may throttle it
(HTTP 429) or change it, so failures put the engine on a short cooldown and the
original text simply stays visible. Everything is cached so repeated screen text
is only ever sent once.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import requests
import requests.adapters

log = logging.getLogger(__name__)


class TranslateError(RuntimeError):
    pass


class PartialTranslation(TranslateError):
    """Some texts were translated before a request failed. `results` has "" for the missing ones."""

    def __init__(self, message: str, results: list[str]):
        super().__init__(message)
        self.results = results


class Translator:
    name = "base"

    def translate_batch(self, texts: list[str], source: str, target: str) -> list[str]:
        raise NotImplementedError


class GoogleFreeTranslator(Translator):
    """Free, keyless Google Translate endpoint. Batches texts as newline-separated lines."""

    name = "google_free"
    URL = "https://translate.googleapis.com/translate_a/single"
    CHUNK_CHARS = 600
    MAX_PARALLEL = 4

    def __init__(self, timeout: float = 8.0):
        self.timeout = timeout
        # One pooled session for all threads, so the connection opened by a warm-up
        # request (or a previous batch) is reused instead of a fresh TLS handshake.
        self._http = requests.Session()
        self._http.headers["User-Agent"] = "Mozilla/5.0"
        adapter = requests.adapters.HTTPAdapter(pool_connections=2, pool_maxsize=8)
        self._http.mount("https://", adapter)
        self._cooldown_until = 0.0
        self._failures = 0
        self._lock = threading.Lock()

    def _session(self) -> requests.Session:
        return self._http

    def _request(self, text: str, source: str, target: str) -> str:
        now = time.monotonic()
        if now < self._cooldown_until:
            raise TranslateError(f"rate limited, retry in {self._cooldown_until - now:.0f}s")
        try:
            r = self._session().post(
                self.URL,
                params={"client": "gtx", "sl": source or "auto", "tl": target, "dt": "t"},
                data={"q": text},
                timeout=self.timeout,
            )
        except requests.RequestException as e:
            self._note_failure(5.0)
            raise TranslateError(f"network error: {e}") from e
        if r.status_code in (429, 503):
            self._note_failure(30.0)
            raise TranslateError(f"HTTP {r.status_code} (throttled by Google)")
        if r.status_code != 200:
            self._note_failure(5.0)
            raise TranslateError(f"HTTP {r.status_code}")
        with self._lock:
            self._failures = 0
        data = r.json()
        return "".join(seg[0] for seg in (data[0] or []) if seg and seg[0])

    def cooldown_remaining(self) -> float:
        """Seconds until requests are attempted again after a failure (0 if not cooling down)."""
        return max(0.0, self._cooldown_until - time.monotonic())

    def _note_failure(self, base: float) -> None:
        with self._lock:
            self._failures += 1
            self._cooldown_until = time.monotonic() + min(300.0, base * 2 ** (self._failures - 1))

    def translate_batch(self, texts: list[str], source: str, target: str) -> list[str]:
        """Translate many texts in a few requests, sent in parallel.

        Texts are packed one per line into chunks of about CHUNK_CHARS; the server's
        latency grows with request size, so a few medium requests in parallel return
        much sooner than one large one.
        """
        out: list[Optional[str]] = [None] * len(texts)
        chunks: list[list[int]] = []
        chunk: list[int] = []
        size = 0
        for i, t in enumerate(texts):
            if chunk and size + len(t) + 1 > self.CHUNK_CHARS:
                chunks.append(chunk)
                chunk, size = [], 0
            chunk.append(i)
            size += len(t) + 1
        if chunk:
            chunks.append(chunk)

        def run(ids: list[int]) -> None:
            joined = "\n".join(texts[i].replace("\n", " ") for i in ids)
            result = self._request(joined, source, target).split("\n")
            if len(result) == len(ids):
                for i, r in zip(ids, result):
                    out[i] = r.strip()
                return
            # Google merged or split lines: fall back to one request per text.
            log.debug("batch line mismatch (%d vs %d); translating individually", len(result), len(ids))
            for i in ids:
                out[i] = self._request(texts[i], source, target).strip()

        errors: list[TranslateError] = []
        if len(chunks) == 1:
            try:
                run(chunks[0])
            except TranslateError as e:
                errors.append(e)
        else:
            with ThreadPoolExecutor(max_workers=min(self.MAX_PARALLEL, len(chunks))) as ex:
                for f in [ex.submit(run, ids) for ids in chunks]:
                    try:
                        f.result()
                    except TranslateError as e:
                        errors.append(e)
        results = [o or "" for o in out]
        if errors:
            if any(results):
                raise PartialTranslation(str(errors[0]), results)
            raise errors[0]
        return results


class EchoTranslator(Translator):
    """Offline stand-in for tests: marks text instead of translating it."""

    name = "echo"

    def translate_batch(self, texts: list[str], source: str, target: str) -> list[str]:
        return [f"〔{t}〕" for t in texts]


class TranslationCache:
    """In-memory dict backed by SQLite so translations survive restarts."""

    def __init__(self, path: Optional[Path]):
        self._mem: dict[tuple, str] = {}
        self._lock = threading.Lock()
        self._db: Optional[sqlite3.Connection] = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(path), check_same_thread=False)
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS tr (engine TEXT, src TEXT, tgt TEXT, text TEXT, result TEXT,"
                " PRIMARY KEY (engine, src, tgt, text))")
            self._db.commit()

    def get(self, key: tuple) -> Optional[str]:
        with self._lock:
            if key in self._mem:
                return self._mem[key]
            if self._db is None:
                return None
            row = self._db.execute(
                "SELECT result FROM tr WHERE engine=? AND src=? AND tgt=? AND text=?", key).fetchone()
            if row is not None:
                self._mem[key] = row[0]
                return row[0]
            return None

    def put_many(self, items: list[tuple[tuple, str]]) -> None:
        with self._lock:
            for k, v in items:
                self._mem[k] = v
            if self._db is not None and items:
                self._db.executemany("INSERT OR REPLACE INTO tr VALUES (?,?,?,?,?)",
                                     [(*k, v) for k, v in items])
                self._db.commit()

    def clear(self) -> None:
        with self._lock:
            self._mem.clear()
            if self._db is not None:
                self._db.execute("DELETE FROM tr")
                self._db.commit()


class CachedTranslator:
    def __init__(self, engine: Translator, cache: TranslationCache):
        self.engine = engine
        self.cache = cache
        self.last_error: Optional[str] = None

    def translate(self, items: list[tuple[str, str]], target: str) -> list[Optional[str]]:
        """items: (text, source_lang). Returns translations, None where the engine failed."""
        out: list[Optional[str]] = [None] * len(items)
        misses: dict[str, list[int]] = {}
        for i, (text, src) in enumerate(items):
            hit = self.cache.get((self.engine.name, src, target, text))
            if hit is not None:
                out[i] = hit
            else:
                misses.setdefault(src, []).append(i)
        self.last_error = None
        for src, ids in misses.items():
            texts = list(dict.fromkeys(items[i][0] for i in ids))
            try:
                res = self.engine.translate_batch(texts, src, target)
            except PartialTranslation as e:
                self.last_error = str(e)
                log.warning("translation partly failed: %s", e)
                res = e.results
            except TranslateError as e:
                self.last_error = str(e)
                log.warning("translation failed: %s", e)
                continue
            got = dict(zip(texts, res))
            self.cache.put_many([((self.engine.name, src, target, t), r) for t, r in got.items() if r])
            for i in ids:
                out[i] = got.get(items[i][0]) or None
        return out
