"""Merge and clean the teacher's translations into training pairs.

Usage: python -I collect_pairs.py WORK OUTPUT_DIR ...
  Each OUTPUT_DIR is a downloaded translate-job output (with pairs.jsonl). Pairs are merged by id
  (a later directory wins), checked for typical LLM failures, and translations with Simplified
  characters are converted to Taiwan Traditional with OpenCC (s2twp, as the app does for NLLB).
  Writes WORK/phase1/pairs/train.jsonl ({"id", "src", "text", "zh"}), rejected.jsonl with the
  reason for each dropped pair, and prints counts.

  Only Simplified characters are converted: converting the whole sentence also rewrote correct
  Traditional text (只是 -> 隻是, 失明了 -> 失明瞭, 月台 -> 月臺).
"""
import difflib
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
s2t, t2s, s2twp = opencc.OpenCC("s2t"), opencc.OpenCC("t2s"), opencc.OpenCC("s2twp")
KEEP = set("台")  # valid in Taiwan Traditional, but s2t maps it to 臺
RARE = set("么体于复几")  # in Big5, but in Taiwan text they are Simplified slips
KANA = re.compile(r"[\u3040-\u309f\u30a0-\u30fa]")
LATIN_WORD = re.compile(r"\b[a-z]{4,}\b")


def kind(c):
    """'simp' for a Simplified-only character, 'amb' for one that is also correct Traditional
    (里 准 后 干: in Big5), None otherwise."""
    if c in KEEP or s2t.convert(c) == c or t2s.convert(c) != c:
        return None
    try:
        c.encode("big5")
    except UnicodeEncodeError:
        return "simp"
    return "simp" if c in RARE else "amb"


def simplified(c):
    return kind(c) == "simp"


def to_traditional(zh):
    """Convert only the Simplified characters of zh to Taiwan Traditional, keeping the rest.

    s2twp picks each character by its context (皇后 stays, 以后 -> 以後), so it is run on the whole
    sentence made Simplified first (頭发 -> 头发 -> 頭髮). A changed character is kept only where the
    original is Simplified, and a reworded term (打开 -> 開啟, U盘 -> 隨身碟) only if it has one.
    A character that is also correct Traditional changes only where the 4 characters on each side
    hold more Simplified than Traditional ones (我们去那里 -> 那裡, but 從此不准 and 齊里和麗瑪 stay).
    """
    if not any(simplified(c) for c in zh):
        return zh
    conv = s2twp.convert(t2s.convert(zh))
    lean = [1 if simplified(c) else -1 if t2s.convert(c) != c else 0 for c in zh]

    def take(i):
        k = kind(zh[i])
        return k == "simp" or (k == "amb" and sum(lean[max(0, i - 4):i + 5]) > 0)

    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, zh, conv, autojunk=False).get_opcodes():
        a, b = zh[i1:i2], conv[j1:j2]
        if op == "equal":
            out.append(a)
        elif op == "replace" and len(a) == len(b) and all(t2s.convert(x) == t2s.convert(y) for x, y in zip(a, b)):
            out.append("".join(y if take(i1 + k) else x for k, (x, y) in enumerate(zip(a, b))))
        else:
            out.append(b if any(simplified(x) for x in a) else a)
    return "".join(out)


def fix_variants(zh):
    """Fix the teacher's own over-Traditional slips: 瞭 for the particle 了 (胖瞭很多), 隻 for 只
    (隻是, 隻有; 那隻是 stays)."""
    zh = re.sub(r"(?<!明)瞭(?![解望然若])", "了", zh)
    return re.sub(r"(?<![一二兩三四五六七八九十幾每那這哪某半單整])隻(?=[是有會要能好])", "只", zh)


def check(src, text, zh, short=False):
    """Return the reason to drop the pair, or None. short: a name or label from build_short.py,
    which may rightly stay as it is ("Zelkor", "PUPRE!")."""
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
    if zh.strip() == text.strip() and re.search(r"[A-Za-z\u3040-\u30ff]{3,}", text) and not (
            short and src == "en" and len(text.split()) <= 2):
        return "untranslated"
    if "\n" in zh and "\n" not in text:
        return "extra lines"
    if re.search(r"瞭瞭|了了了", zh):
        return "repeat"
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
    why = check(r["src"], r["text"], zh, r["id"].startswith("short:"))
    if why:
        reasons[(r["src"], why)] += 1
        rejected.append({"id": r["id"], "src": r["src"], "text": r["text"], "zh": zh, "why": why})
        continue
    fixed = fix_variants(to_traditional(zh))
    if fixed != zh:
        zh = fixed
        converted += 1
    kept.append({"id": r["id"], "src": r["src"], "text": r["text"], "zh": zh})

for name, rows in (("train.jsonl", kept), ("rejected.jsonl", rejected)):
    with open(out_dir / name, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

by_src = Counter(r["src"] for r in kept)
by_origin = Counter(f"{r['id'].split(':')[0]}:{r['src']}" for r in kept)
print(f"{len(pairs)} translated, kept {len(kept)} ({dict(by_src)}; {dict(by_origin)}), "
      f"dropped {len(rejected)}, Simplified or variants fixed in {converted}")
for (src, why), n in sorted(reasons.items()):
    print(f"  dropped {src} {why}: {n}")
rng = random.Random(0)
for r in rng.sample(rejected, min(12, len(rejected))):
    print(f"  [{r['why']}] {r['text'][:60]} => {r['zh'][:60]}")
print("wrote", out_dir)
