"""Translate the evaluation set with the app's current offline engine (NLLB + phrase list + guards).

Usage: python -I baseline_nllb.py REPO WORK   ->  WORK/phase0/nllb_<model>.json
"""
import json
import sys
import time
from pathlib import Path

repo, work = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo))
from screen_translator import models  # noqa: E402
from screen_translator.offline import OfflineTranslator  # noqa: E402

items = json.loads((work / "phase0" / "eval_set.json").read_text(encoding="utf-8"))
for spec in (models.NLLB_13B, models.NLLB_600M):
    tr = OfflineTranslator(spec)
    tr.load()
    out, t = {}, time.perf_counter()
    for lang in ("en", "ja"):
        sel = [x for x in items if x["src"] == lang]
        for x, r in zip(sel, tr.translate_batch([x["text"] for x in sel], lang, "zh-TW")):
            out[x["id"]] = r
    dt = time.perf_counter() - t
    (work / "phase0" / f"nllb_{spec.name}.json").write_text(
        json.dumps({"seconds": round(dt, 1), "out": out}, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{spec.name}: {len(out)} texts in {dt:.1f} s")
    del tr
