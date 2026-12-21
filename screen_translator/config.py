"""User settings (JSON) and the per-user data folder."""
from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

APP_NAME = "ScreenTranslator"

# Shown in the settings dialog: (code, label). "auto" reads English and Japanese.
SOURCE_LANGS = [("auto", "自動偵測（英文／日文）"), ("en", "英文"), ("ja", "日文"), ("zh", "中文")]
TARGET_LANGS = [("zh-TW", "繁體中文"), ("zh-CN", "簡體中文"), ("en", "英文"), ("ja", "日文")]


def app_dir() -> Path:
    """Where settings, the translation cache and the log live."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    d = base / APP_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class Config:
    source: str = "auto"
    target: str = "zh-TW"
    hotkey: str = "Ctrl+Alt+T"
    start_enabled: bool = True          # translate as soon as the app starts
    monitor: int = 0                    # 0 = primary screen, then the others left to right
    region: Optional[list[int]] = None  # [x0, y0, x1, y1] inside that screen (capture pixels); None = whole screen
    interval_ms: int = 250              # how often the screen is checked for changes
    settle_ms: int = 1500               # longest wait for changing content to settle before translating anyway
    font_family: str = ""               # "" = pick a native UI font for the target language
    model: str = ""                     # offline translation model (models.MODELS); "" = the default
    min_score: float = 0.6              # OCR confidence below which a line is ignored
    ocr_threads: int = 0                # 0 = onnxruntime default
    extra: dict = field(default_factory=dict)

    @classmethod
    def path(cls) -> Path:
        return app_dir() / "config.json"

    @classmethod
    def load(cls) -> "Config":
        p = cls.path()
        if not p.exists():
            return cls()
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            log.warning("could not read %s (%s); using defaults", p, e)
            return cls()
        known = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in raw.items() if k in known})
        if cfg.region is not None and (len(cfg.region) != 4 or cfg.region[2] <= cfg.region[0]
                                       or cfg.region[3] <= cfg.region[1]):
            cfg.region = None
        cfg.interval_ms = int(min(max(cfg.interval_ms, 100), 5000))
        return cfg

    def save(self) -> None:
        p = self.path()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)

    def copy(self) -> "Config":
        return Config(**json.loads(json.dumps(asdict(self))))
