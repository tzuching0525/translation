"""Translation engine interface and a persistent cache.

The app translates offline (see offline.py). Everything is cached, so text that
was translated once, on any screen, is never translated again.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger(__name__)


class TranslateError(RuntimeError):
    pass


class PartialTranslation(TranslateError):
    """Some texts were translated before a request failed. `results` has "" for the missing ones."""

    def __init__(self, message: str, results: list[str]):
        super().__init__(message)
        self.results = results


# on_ready(indices, results): some of the texts are translated (indices into the request).
OnReady = Callable[[list[int], list[str]], None]


class Translator:
    name = "base"

    def translate_batch(self, texts: list[str], source: str, target: str,
                        on_ready: Optional[OnReady] = None) -> list[str]:
        raise NotImplementedError


class EchoTranslator(Translator):
    """Offline stand-in for tests: marks text instead of translating it."""

    name = "echo"

    def translate_batch(self, texts: list[str], source: str, target: str,
                        on_ready: Optional[OnReady] = None) -> list[str]:
        res = [f"〔{t}〕" for t in texts]
        if on_ready:
            on_ready(list(range(len(texts))), res)
        return res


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

    def translate(self, items: list[tuple[str, str]], target: str,
                  on_ready: Optional[Callable[[list[int], list[Optional[str]]], None]] = None) -> list[Optional[str]]:
        """items: (text, source_lang). Returns translations, None where the engine failed.

        on_ready(indices, results) hears about items as they are done: cached ones at once.
        """
        out: list[Optional[str]] = [None] * len(items)
        misses: dict[str, list[int]] = {}
        for i, (text, src) in enumerate(items):
            hit = self.cache.get((self.engine.name, src, target, text))
            if hit is not None:
                out[i] = hit
            else:
                misses.setdefault(src, []).append(i)
        if on_ready:
            hits = [i for i, v in enumerate(out) if v is not None]
            if hits:
                on_ready(hits, [out[i] for i in hits])
        self.last_error = None
        for src, ids in misses.items():
            texts = list(dict.fromkeys(items[i][0] for i in ids))
            users: dict[str, list[int]] = {}
            for i in ids:
                users.setdefault(items[i][0], []).append(i)

            def ready(idx: list[int], res: list[str], texts=texts, users=users) -> None:
                if on_ready is None:
                    return
                done = [(i, r) for j, r in zip(idx, res) if r for i in users[texts[j]]]
                if done:
                    on_ready([i for i, _ in done], [r for _, r in done])

            try:
                res = self.engine.translate_batch(texts, src, target, on_ready=ready)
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
