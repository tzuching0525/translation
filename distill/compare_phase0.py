"""Compare teacher LLMs with the current NLLB engines on the phase-0 evaluation set.

Usage: python -I compare_phase0.py WORK [LABEL=]RESULT_JSON ...
  Scores chrF against the human references (Tatoeba items; all text folded to Simplified with
  OpenCC first, so script differences don't count), counts typical LLM failures, prints each
  job's speed measurements and writes WORK/phase0/compare.html.
  A result from the first job (one teacher, top-level "eval") is shown under LABEL; newer results
  hold several teachers, shown by name, with "×8" for the 8-texts-per-request answers.
"""
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

import opencc

work = Path(sys.argv[1])
p0 = work / "phase0"
items = json.loads((p0 / "eval_set.json").read_text(encoding="utf-8"))
by_id = {x["id"]: x for x in items}
systems = {
    "NLLB-1.3B (now)": json.loads((p0 / "nllb_nllb-200-distilled-1.3B-int8.json").read_text(encoding="utf-8"))["out"],
    "NLLB-600M": json.loads((p0 / "nllb_nllb-200-distilled-600M-int8.json").read_text(encoding="utf-8"))["out"],
}
teachers = []
results = []
for arg in sys.argv[2:]:
    label, _, path = arg.rpartition("=")
    res = json.loads(Path(path).read_text(encoding="utf-8"))
    results.append((label or Path(path).parent.name, res))
    if "teachers" in res:
        for name, t in res["teachers"].items():
            for key, suffix in (("eval", ""), ("eval_batched", " ×8")):
                if t.get(key):
                    systems[name + suffix] = {e["id"]: e.get("out") or "" for e in t[key]}
                    teachers.append(name + suffix)
    else:
        systems[label or "teacher"] = {e["id"]: e.get("out") or "" for e in res["eval"]}
        teachers.append(label or "teacher")
t2s = opencc.OpenCC("t2s")
s2t = opencc.OpenCC("s2tw")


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
    return 0.0 if p + r == 0 else 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def problems(x, out):
    """Failure patterns that a distillation-data filter would have to catch."""
    found = []
    if not out.strip():
        found.append("empty")
    if re.search(r"^#|\*\*|translation|翻譯[:：]|譯文[:：]", out, re.I | re.M):
        found.append("explains")
    if re.search(r"\b[a-z]{4,}\b", out):
        found.append("english left")
    if x["src"] == "ja" and re.search(r"[\u3040-\u309f\u30a0-\u30fa]", out):
        found.append("kana left")
    limit = (3 if x["src"] == "ja" else 1.5) * len(x["text"]) + 15
    if len(out) > limit:
        found.append("too long")
    if re.match(r"\s*\d+\.\s", out) and not re.match(r"\s*\d+\.\s", x["text"]):
        found.append("numbered")             # the list number of a batched request leaked into the answer
    if s2t.convert(out) != out:
        found.append("simplified")
    return found


print("chrF vs human reference (Tatoeba):")
for lang in ("ja", "en"):
    sel = [x for x in items if x["ref"] and x["src"] == lang]
    print(f"  {lang}->zh ({len(sel)}):")
    for name, out in systems.items():
        print(f"    {name:28s} {chrf([out.get(x['id'], '') for x in sel], [x['ref'] for x in sel]):5.1f}")

print("\nproblems in all", len(items), "texts:")
flagged = {}
for name, out in systems.items():
    c = Counter()
    for x in items:
        p = problems(x, out.get(x["id"]) or "")
        if p:
            flagged[(name, x["id"])] = p
        c.update(p)
    print(f"  {name:28s} " + (", ".join(f"{k} {v}" for k, v in sorted(c.items())) or "none"))

for label, res in results:
    for name, t in res.get("teachers", {}).items():
        m = t["meta"]
        print(f"\n{label} / {name}: ok={m.get('ok')} best={m.get('best')} download {m.get('download_s')} s")
        if m.get("error"):
            print("  error:", m["error"][-800:])
        for s in t.get("sweep", []):
            lg = s.get("log", {})
            print(f"  {s['name']:20s} slots {s['slots']:3d} load {s.get('load_s', '-')!s:>4} s  "
                  f"{s.get('sent_per_s', '-')!s:>6} texts/s  {s.get('tok_per_s', '-')!s:>6} tok/s  "
                  f"{lg.get('avg_ms_per_generated_token', '-')} ms/token/slot"
                  + (f"  ERROR {s['error'][-200:]}" if s.get("error") else ""))
        for key in ("eval_stats", "eval_batched_stats"):
            if key in m:
                print(f"  {key}: {m[key]}")
        sb = t.get("speed_batched")
        if sb:
            per_h = sb["sent_per_s"] * 3600
            print(f"  speed ×8 on {sb['n']} texts: {sb['sent_per_s']} texts/s, {sb['tok_per_s']} tok/s, "
                  f"{sb['fallbacks']} fallbacks, {sb['errors']} errors -> {per_h:,.0f} texts per GPU hour")

rows = []
for group in ("comic", "app_sample", "tatoeba"):
    for lang in ("ja", "en"):
        sel = [x for x in items if x["domain"] == group and x["src"] == lang]
        if not sel:
            continue
        rows.append(f'<tr class="h"><td colspan="{len(systems) + 2}">{group} · {lang}→zh-TW ({len(sel)})</td></tr>')
        for x in sel:
            cells = []
            for name, out in systems.items():
                p = flagged.get((name, x["id"]))
                tip = f' class="bad" title="{html.escape(", ".join(p))}"' if p else ""
                cells.append(f"<td{tip}>{html.escape(out.get(x['id']) or '')}</td>")
            rows.append(f"<tr><td class='s'>{html.escape(x['text'])}</td>{''.join(cells)}"
                        f"<td class='r'>{html.escape(x['ref'] or '')}</td></tr>")
head = "".join(f"<th>{html.escape(k)}</th>" for k in systems)
page = f"""<!DOCTYPE html><html lang="zh-Hant"><meta charset="utf-8"><title>Phase 0: teachers vs NLLB</title>
<style>body{{font:15px/1.5 system-ui,"Microsoft JhengHei",sans-serif;margin:24px}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ddd;padding:6px 8px;vertical-align:top}}th{{background:#f3f3f3;position:sticky;top:0}}
tr.h td{{background:#e8eefc;font-weight:600}}td.s{{color:#333;width:18%}}td.r{{color:#777}}td.bad{{background:#fde8e8}}</style>
<h1>翻譯比較：老師模型 vs 現在的 NLLB</h1>
<p>原文 · 各模型譯文 · 人工參考譯文（只有 Tatoeba 有）。紅底＝疑似問題（滑鼠移上去看原因）；×8＝一次送 8 句。</p>
<table><tr><th>原文</th>{head}<th>參考譯文</th></tr>{''.join(rows)}</table></html>"""
(p0 / "compare.html").write_text(page, encoding="utf-8")
print("\nwrote", p0 / "compare.html")
