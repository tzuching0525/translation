"""Build the Tatoeba part of the phase-1 source sentences, for the teacher to translate.

Usage: python -I build_sources.py WORK
  Reads WORK/data_tatoeba/{jpn,eng}_sentences.tsv (Tatoeba, CC BY 2.0 FR) and the phase-0 sets.
  Writes WORK/phase1/sources/tatoeba.jsonl, one {"id", "src", "text"} per line: all Japanese
  sentences and a sample of English ones (fewer of the many "Tom"/"Mary" sentences), without the
  phase-0 evaluation and speed-test sentences, in a fixed random order so that any prefix has both
  languages. Also writes dataset-metadata.json for a private Kaggle dataset of that folder.
"""
import csv
import json
import random
import re
import sys
from pathlib import Path

EN_SAMPLE = 120_000
EN_NAME_SHARE = 0.10          # at most this share of the English sample mentions Tom or Mary

work = Path(sys.argv[1])
out_dir = work / "phase1" / "sources"
out_dir.mkdir(parents=True, exist_ok=True)
csv.field_size_limit(10 ** 7)
rng = random.Random(20261224)


def sentences(name):
    with open(work / "data_tatoeba" / name, encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) >= 3:
                yield row[0], " ".join(row[2].split())


held_out = {x["text"] for x in json.loads((work / "phase0" / "eval_set.json").read_text(encoding="utf-8"))}
held_out |= {x["text"] for x in json.loads((work / "phase0" / "speed_set.json").read_text(encoding="utf-8"))}

ja, seen = [], set()
for i, s in sentences("jpn_sentences.tsv"):
    if 2 <= len(s) <= 200 and re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", s) and s not in held_out and s not in seen:
        seen.add(s)
        ja.append({"id": f"tatoeba:ja:{i}", "src": "ja", "text": s})

names, other = [], []
for i, s in sentences("eng_sentences.tsv"):
    if 2 <= len(s) <= 300 and s not in held_out and s not in seen:
        seen.add(s)
        (names if re.search(r"\b(Tom|Mary)\b", s) else other).append({"id": f"tatoeba:en:{i}", "src": "en", "text": s})
n_names = int(EN_SAMPLE * EN_NAME_SHARE)
en = rng.sample(names, n_names) + rng.sample(other, EN_SAMPLE - n_names)

rows = ja + en
rng.shuffle(rows)
with open(out_dir / "tatoeba.jsonl", "w", encoding="utf-8", newline="\n") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
meta = {"title": "screen-translator-sources", "id": "tzuching0525/screen-translator-sources",
        "licenses": [{"name": "other"}],
        "description": "Source sentences for distillation experiments of the screen-translator project. "
                       "Tatoeba sentences (https://tatoeba.org), CC BY 2.0 FR."}
(out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print(f"{out_dir / 'tatoeba.jsonl'}: {len(ja)} ja + {len(en)} en = {len(rows)} sentences, "
      f"{(out_dir / 'tatoeba.jsonl').stat().st_size / 1e6:.1f} MB; held out {len(held_out)}")
for r in rows[:6]:
    print("  ", r)
