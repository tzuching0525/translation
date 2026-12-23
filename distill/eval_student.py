"""Compare a student with the app's NLLB engines and the teacher, through the app's own pipeline.

Usage: python -I eval_student.py REPO WORK STUDENT_DIR [LABEL]
  STUDENT_DIR is a downloaded student-ct2 folder. Every engine runs in the app's OfflineTranslator
  (sentence splitting, phrase list, guards) on this computer's CPU, at below-normal priority, on:
    - the 1,000 held-out Tatoeba test sentences (human references; the teacher's translations too)
    - phase 0's evaluation set (the app's sample screens, comic pages, 120 Tatoeba sentences)
  NLLB's translations are cached in WORK/phase2/nllb_<model>.json. Prints chrF, problems and time,
  and writes WORK/phase2/eval_<LABEL>.json and eval_<LABEL>.html (side by side).
"""
import ctypes
import html
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import opencc

repo, work, student_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
label = sys.argv[4] if len(sys.argv) > 4 else student_dir.parent.name
sys.path.insert(0, str(repo))
from screen_translator import models, offline  # noqa: E402

if sys.platform == "win32":     # leave the computer usable while this runs
    # The process pseudo-handle is -1: declared as a HANDLE, or ctypes passes it as a 32-bit int
    # and the call fails.
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.GetCurrentProcess.restype = ctypes.c_void_p
    _k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    if not _k32.SetPriorityClass(_k32.GetCurrentProcess(), 0x4000):     # BELOW_NORMAL_PRIORITY_CLASS
        print("could not lower the priority, error", ctypes.get_last_error())

p2 = work / "phase2"
test = [json.loads(line) for line in open(p2 / "data" / "test.jsonl", encoding="utf-8")]
evalset = json.loads((work / "phase0" / "eval_set.json").read_text(encoding="utf-8"))
teacher_eval = {e["id"]: e.get("out") or "" for e in json.loads(
    (work / "phase0" / "kaggle_out4" / "result.json").read_text(encoding="utf-8"))["teachers"]["Qwen4-35B-A3B"]["eval"]}
items = [dict(x, set="test", teacher=x["zh"]) for x in test] + [
    dict(x, set="phase0", teacher=teacher_eval.get(x["id"], "")) for x in evalset]

STUDENT = models.ModelSpec(f"student:{label}", f"Student {label}", (), zh_code="zho_Hant")
_model_dir, _installed = offline.model_dir, offline.is_installed
offline.model_dir = lambda spec: student_dir if spec is STUDENT else _model_dir(spec)
offline.is_installed = lambda spec: spec is STUDENT or _installed(spec)


def run(spec, sets=("test", "phase0")):
    tr = offline.OfflineTranslator(spec)
    t0 = time.perf_counter()
    tr.load()
    load_s = time.perf_counter() - t0
    out, secs = {}, {}
    for s in sets:
        t0 = time.perf_counter()
        for lang in ("ja", "en"):
            sel = [x for x in items if x["set"] == s and x["src"] == lang]
            for x, r in zip(sel, tr.translate_batch([x["text"] for x in sel], lang, "zh-TW")):
                out[x["id"]] = r
        secs[s] = round(time.perf_counter() - t0, 1)
    return {"out": out, "seconds": secs, "load_s": round(load_s, 1)}


systems = {}
for spec in (models.NLLB_13B, models.NLLB_600M):
    cache = p2 / f"nllb_{spec.name}.json"
    if cache.exists():
        # The test set's translations come from the cache; phase 0's small set runs again, so every
        # engine's phase-0 time is measured in this run, under the same load.
        print("timing", spec.name, "on phase 0", flush=True)
        systems[spec.label] = res = json.loads(cache.read_text(encoding="utf-8"))
        again = run(spec, ("phase0",))
        res["out"].update(again["out"])
        res["seconds"] = {"test": f"({res['seconds']['test']})", "phase0": again["seconds"]["phase0"]}
    elif offline.is_installed(spec):
        print("translating with", spec.name, flush=True)
        systems[spec.label] = run(spec)
        cache.write_text(json.dumps(systems[spec.label], ensure_ascii=False), encoding="utf-8")
print("translating with the student", flush=True)
systems["Student " + label] = run(STUDENT)
systems["Teacher Qwen4"] = {"out": {x["id"]: x["teacher"] for x in items}, "seconds": {}, "load_s": None}

t2s = opencc.OpenCC("t2s")
s2t = opencc.OpenCC("s2t")


def simplified_char(c):
    """A character that only Simplified Chinese uses (not in Big5)."""
    if s2t.convert(c) == c or t2s.convert(c) != c:
        return False
    try:
        c.encode("big5")
        return c in "么体于复几"
    except UnicodeEncodeError:
        return True


def chrf(hyps, refs, n=6, beta=2.0):
    match, hyp_tot, ref_tot = [0] * n, [0] * n, [0] * n
    for h, r in zip(hyps, refs):
        h, r = "".join(t2s.convert(h).split()), "".join(t2s.convert(r).split())
        for k in range(1, n + 1):
            hc = Counter(h[i:i + k] for i in range(len(h) - k + 1))
            rc = Counter(r[i:i + k] for i in range(len(r) - k + 1))
            match[k - 1] += sum((hc & rc).values())
            hyp_tot[k - 1] += sum(hc.values())
            ref_tot[k - 1] += sum(rc.values())
    p = sum(m / t for m, t in zip(match, hyp_tot) if t) / n
    r = sum(m / t for m, t in zip(match, ref_tot) if t) / n
    return round(0.0 if p + r == 0 else 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r), 1)


def problems(x, out):
    found = []
    if not out.strip():
        found.append("empty")
    if set(re.findall(r"\b[a-z]{4,}\b", out)) - set(re.findall(r"\b[a-z]{4,}\b", x["text"].lower())):
        found.append("english left")
    if x["src"] == "ja" and re.search(r"[\u3040-\u309f\u30a0-\u30fa]", out):
        found.append("kana left")
    if len(out) > (3 if x["src"] == "ja" else 1.5) * len(x["text"]) + 15:
        found.append("too long")
    if any(simplified_char(c) for c in out):
        found.append("simplified")
    return found


report = {"label": label, "systems": {}}
print(f"\nchrF ({label})          test ja  test en | vs teacher ja  en | phase0 refs ja en | "
      "seconds test/phase0 ((cached) = an earlier run)")
for name, res in systems.items():
    out = res["out"]
    row = {}
    for s, key in (("test", "ref"), ("test", "teacher")):
        for lang in ("ja", "en"):
            sel = [x for x in items if x["set"] == s and x["src"] == lang]
            row[f"{s}_{key}_{lang}"] = chrf([out.get(x["id"], "") for x in sel], [x[key] for x in sel])
    for lang in ("ja", "en"):
        sel = [x for x in items if x["set"] == "phase0" and x["src"] == lang and x.get("ref")]
        row[f"phase0_ref_{lang}"] = chrf([out.get(x["id"], "") for x in sel], [x["ref"] for x in sel])
    row["problems"] = dict(Counter(p for x in items for p in problems(x, out.get(x["id"], ""))))
    row["seconds"], row["load_s"] = res["seconds"], res["load_s"]
    if name.startswith("Student"):
        row["out"] = out
    report["systems"][name] = row
    print(f"  {name:22s} {row['test_ref_ja']:6.1f} {row['test_ref_en']:7.1f} | "
          f"{row['test_teacher_ja']:13.1f} {row['test_teacher_en']:4.1f} | "
          f"{row['phase0_ref_ja']:13.1f} {row['phase0_ref_en']:4.1f} | "
          f"{res['seconds'].get('test', '-')!s:>6} / {res['seconds'].get('phase0', '-')!s:<6} {row['problems']}")
(p2 / f"eval_{label}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

names = list(systems)
rows = []
for s, n in (("phase0", None), ("test", 200)):
    sel = [x for x in items if x["set"] == s][:n]
    rows.append(f'<tr class="h"><td colspan="{len(names) + 2}">{s} ({len(sel)})</td></tr>')
    for x in sel:
        cells = "".join(f"<td>{html.escape(systems[k]['out'].get(x['id'], ''))}</td>" for k in names)
        rows.append(f"<tr><td class='s'>{html.escape(x['text'])}</td>{cells}"
                    f"<td class='r'>{html.escape(x.get('ref') or '')}</td></tr>")
head = "".join(f"<th>{html.escape(k)}</th>" for k in names)
page = f"""<!DOCTYPE html><html lang="zh-Hant"><meta charset="utf-8"><title>Student {html.escape(label)}</title>
<style>body{{font:15px/1.5 system-ui,"Microsoft JhengHei",sans-serif;margin:24px}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ddd;padding:6px 8px;vertical-align:top}}th{{background:#f3f3f3;position:sticky;top:0}}
tr.h td{{background:#e8eefc;font-weight:600}}td.s{{color:#333;width:16%}}td.r{{color:#777}}</style>
<table><tr><th>原文</th>{head}<th>人工參考</th></tr>{''.join(rows)}</table></html>"""
(p2 / f"eval_{label}.html").write_text(page, encoding="utf-8")
print("wrote", p2 / f"eval_{label}.html")
