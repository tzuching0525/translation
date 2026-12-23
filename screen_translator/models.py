"""Offline translation models: where they live and how they are downloaded.

Models are NLLB-200 (Meta, CC-BY-NC 4.0: free for non-commercial use) converted
to CTranslate2 int8. Each download is pinned to a repository revision and
checked against its size and SHA-256, and is resumed if interrupted.
They are stored outside OneDrive, under the local (not roaming) app data.
"""
from __future__ import annotations

import hashlib
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import requests

log = logging.getLogger(__name__)

HF = "https://huggingface.co"


@dataclass(frozen=True)
class ModelFile:
    url_repo: str
    revision: str
    path: str
    size: int
    sha256: Optional[str] = None   # LFS files; small text files are checked by size only


@dataclass(frozen=True)
class ModelSpec:
    name: str          # folder name and translation-cache key
    label: str
    files: tuple[ModelFile, ...]
    # The language code the model writes Chinese in. NLLB writes Simplified best (then converted to
    # Taiwan Traditional); a model trained on Taiwan Traditional writes zho_Hant and is not converted.
    zh_code: str = "zho_Hans"

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)


_FB = ("facebook/nllb-200-distilled-600M", "f8d333a098d19b4fd9a8b18f94170487ad3f821d")
_SPM = ModelFile(*_FB, "sentencepiece.bpe.model", 4852054,
                 "14bb8dfb35c0ffdea7bc01e56cea38b9e3d5efcdcb9c251d6b40538e1aab555a")

_R13 = ("OpenNMT/nllb-200-distilled-1.3B-ct2-int8", "70f572adafa4794890ce7826156a4209717855af")
NLLB_13B = ModelSpec("nllb-200-distilled-1.3B-int8", "NLLB-200 1.3B（品質較好）", (
    ModelFile(*_R13, "model.bin", 1377755738, "89dc4b9eb7f4dcd3ff36023c9b1c55fcecb47ddc0df97ab31b068ef9cf194940"),
    ModelFile(*_R13, "config.json", 1071),
    ModelFile(*_R13, "shared_vocabulary.json", 5921176),
    _SPM,
))

_R06 = ("JustFrederik/nllb-200-distilled-600M-ct2-int8", "302d78f00e6fdb50a1064059df7c392b735e9d05")
NLLB_600M = ModelSpec("nllb-200-distilled-600M-int8", "NLLB-200 600M（速度較快）", (
    ModelFile(*_R06, "model.bin", 622595991, "ed1beaf75134de7505315a5223162f56acff397eff6b50638a500d3936fe707b"),
    ModelFile(*_R06, "config.json", 159),
    ModelFile(*_R06, "shared_vocabulary.txt", 2568098),
    _SPM,
))

MODELS = {m.name: m for m in (NLLB_13B, NLLB_600M)}
DEFAULT = NLLB_13B


def spec_for(name: str) -> ModelSpec:
    return MODELS.get(name) or DEFAULT


def models_root() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "ScreenTranslator" / "models"


def model_dir(spec: ModelSpec) -> Path:
    return models_root() / spec.name


def is_installed(spec: ModelSpec) -> bool:
    d = model_dir(spec)
    return all((d / f.path).is_file() and (d / f.path).stat().st_size == f.size for f in spec.files)


class DownloadError(RuntimeError):
    pass


def download(spec: ModelSpec, progress: Optional[Callable[[int, int], None]] = None,
             cancelled: Callable[[], bool] = lambda: False) -> Path:
    """Fetch every missing file of `spec`. progress(done_bytes, total_bytes) is called as it goes."""
    d = model_dir(spec)
    d.mkdir(parents=True, exist_ok=True)
    total = spec.size
    done = sum(f.size for f in spec.files if (d / f.path).is_file() and (d / f.path).stat().st_size == f.size)
    with requests.Session() as s:
        for f in spec.files:
            dest = d / f.path
            if dest.is_file() and dest.stat().st_size == f.size:
                continue
            done = _fetch(s, f, dest, done, total, progress, cancelled)
    if not is_installed(spec):
        raise DownloadError("模型檔案不完整")
    return d


def _fetch(s: requests.Session, f: ModelFile, dest: Path, done: int, total: int,
           progress, cancelled) -> int:
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > f.size:
        part.unlink()
        have = 0
    url = f"{HF}/{f.url_repo}/resolve/{f.revision}/{f.path}"
    headers = {"Range": f"bytes={have}-"} if have else {}
    log.info("downloading %s (%d of %d bytes already here)", url, have, f.size)
    with s.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
        if have and r.status_code == 200:   # the server ignored the range: start over
            have = 0
        elif r.status_code not in (200, 206):
            raise DownloadError(f"下載失敗（HTTP {r.status_code}）：{f.path}")
        with open(part, "ab" if have else "wb") as out:
            got = have
            for chunk in r.iter_content(1 << 20):
                if cancelled():
                    raise DownloadError("已取消下載")
                out.write(chunk)
                got += len(chunk)
                if progress:
                    progress(done + got, total)
    if part.stat().st_size != f.size:
        raise DownloadError(f"下載不完整：{f.path}")
    if f.sha256 and _sha256(part) != f.sha256:
        part.unlink()
        raise DownloadError(f"檔案驗證失敗，請重新下載：{f.path}")
    part.replace(dest)
    return done + f.size


def main() -> int:
    """`python -m screen_translator.models [name]`: download a model ahead of time (setup.bat does this)."""
    import time

    spec = spec_for(sys.argv[1] if len(sys.argv) > 1 else "")
    if is_installed(spec):
        print(f"翻譯模型已下載：{spec.name}")
        return 0
    print(f"下載翻譯模型 {spec.name}（約 {spec.size / 1e9:.1f} GB）到 {model_dir(spec)}")
    last = [0.0]

    def progress(done: int, total: int) -> None:
        now = time.monotonic()
        if now - last[0] >= 0.5 or done == total:
            last[0] = now
            pct = done * 100 // max(1, total)
            bar = "#" * (pct // 4)
            print(f"\r  [{bar:<25}] {pct:3d}%  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)

    try:
        download(spec, progress)
    except (DownloadError, requests.RequestException, OSError) as e:
        print(f"\n下載失敗：{e}\n可以稍後再執行一次（會從中斷處繼續），或直接開啟程式，程式會自動下載。")
        return 1
    print("\n完成")
    return 0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
