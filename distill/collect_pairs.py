"""Merge and clean the teacher's translations into training pairs.

Usage: python -I collect_pairs.py WORK OUTPUT_DIR ...
  Each OUTPUT_DIR is a downloaded translate-job output (with pairs.jsonl). Pairs are merged by id
  (a later directory wins), checked for typical LLM failures, and translations with Simplified
  characters are converted to Taiwan Traditional with OpenCC (s2twp, as the app does for NLLB).
  Writes WORK/phase1/pairs/train.jsonl ({"id", "src", "text", "zh"}), rejected.jsonl with the
  reason for each dropped pair, and prints counts.
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import opencc

work = Path(sys.argv[1])
out_dir = work / "phase1" / "pairs"
out_dir.mkdir(parents=True, exist_ok=True)
s2tw, s2twp = opencc.OpenCC("s2tw"), opencc.OpenCC("s2twp")
KANA = re.compile(r"[\u3040-\u309f\u30a0-\u30fa]")
LATIN_WORD = re.compile(r"\b[a-z]{4,}\b")


def check(src, text, zh):
    """Return the reason to drop the pair, or None."""
    if not zh or not zh.strip():
        return "empty"
    if re.search(r"^#|\*\*|translation|翻譯[:：]|譯文[:：]", zh, re.I | re.M):
        return "explains"
    if re.match(r"\s*\d+[.)]\s", zh) and not re.match(r"\s*\d+[.)]\s", text):
        return "numbered"
    words = set(LATIN_WORD.findall(zh))
    if words - set(LATIN_WORD.findall(text.lower())) or (src == "en" and words):
        return "english left"
    if src == "ja" and KANA.search(zh):
        return "kana left"
    n, m = len(text), len(zh)
    if src == "ja" and (m > 3 * n + 15 or (n >= 12 and m < 0.25 * n)):
        return "length"
    if src == "en" and (m > 1.5 * n + 15 or (n >= 30 and m < 0.1 * n)):
        return "length"
    if zh.strip() == text.strip() and re.search(r"[A-Za-z\u3040-\u30ff]{3,}", text):
        return "untranslated"
    if "\n" in zh and "\n" not in text:
        return "extra lines"
    return None


pairs = {}
for d in sys.argv[2:]:
    with open(Path(d) / "pairs.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("out") is not None or r["id"] not in pairs:
                pairs[r["id"]] = r

kept, rejected = [], []
reasons = Counter()
converted = 0
for r in pairs.values():
    zh = (r.get("out") or "").strip()
    why = check(r["src"], r["text"], zh)
    if why:
        reasons[(r["src"], why)] += 1
        rejected.append({"id": r["id"], "src": r["src"], "text": r["text"], "zh": zh, "why": why})
        continue
    if s2tw.convert(zh) != zh:
        zh = s2twp.convert(zh)
        converted += 1
    kept.append({"id": r["id"], "src": r["src"], "text": r["text"], "zh": zh})

for name, rows in (("train.jsonl", kept), ("rejected.jsonl", rejected)):
    with open(out_dir / name, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

by_src = Counter(r["src"] for r in kept)
by_origin = Counter(f"{r['id'].split(':')[0]}:{r['src']}" for r in kept)
print(f"{len(pairs)} translated, kept {len(kept)} ({dict(by_src)}; {dict(by_origin)}), "
      f"dropped {len(rejected)}, Simplified converted in {converted}")
for (src, why), n in sorted(reasons.items()):
    print(f"  dropped {src} {why}: {n}")
rng = random.Random(0)
for r in rng.sample(rejected, min(12, len(rejected))):
    print(f"  [{r['why']}] {r['text'][:60]} => {r['zh'][:60]}")
print("wrote", out_dir)
