"""Build the phase-0 evaluation set and the teacher speed-test set.

Usage: python -I build_eval.py WORK
  WORK has app_texts/{texts,comic_texts}.json (the app's sample screens and Pepper&Carrot pages,
  as the pipeline sends them) and data_tatoeba/*.tsv (Tatoeba, CC-BY 2.0 FR).
  Writes WORK/phase0/eval_set.json and speed_set.json.
"""
import csv
import json
import random
import sys
from pathlib import Path

WORK = Path(sys.argv[1])
OUT = WORK / "phase0"
OUT.mkdir(parents=True, exist_ok=True)
TD = WORK / "data_tatoeba"
csv.field_size_limit(10 ** 7)


def sentences(name):
    out = {}
    with open(TD / name, encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) >= 3:
                out[row[0]] = row[2].strip()
    return out


def links(name):
    out = {}
    with open(TD / name, encoding="utf-8") as fh:
        for line in fh:
            a, b = line.rstrip("\n").split("\t")[:2]
            out.setdefault(a, b)          # first linked Chinese sentence is the reference
    return out


jpn, eng, cmn = sentences("jpn_sentences.tsv"), sentences("eng_sentences.tsv"), sentences("cmn_sentences.tsv")
rng = random.Random(20261223)

items = []
seen = set()
for f, domain in (("texts.json", "app_sample"), ("comic_texts.json", "comic")):
    for page, rows in json.loads((WORK / "app_texts" / f).read_text(encoding="utf-8")).items():
        for text, lang in rows:
            if (text, lang) in seen:
                continue
            seen.add((text, lang))
            items.append({"id": f"{domain}:{page}:{len(items)}", "src": lang, "text": text, "ref": None,
                          "domain": domain})


def pick_pairs(src_sents, link, lang, lo, hi, n):
    ids = [i for i in link if i in src_sents and link[i] in cmn and lo <= len(src_sents[i]) <= hi]
    rng.shuffle(ids)
    return [{"id": f"tatoeba:{lang}:{i}", "src": lang, "text": src_sents[i], "ref": cmn[link[i]],
             "domain": "tatoeba"} for i in ids[:n]]


ja_pairs = pick_pairs(jpn, links("jpn-cmn_links.tsv"), "ja", 8, 45, 60)
en_pairs = pick_pairs(eng, links("eng-cmn_links.tsv"), "en", 25, 140, 60)
items += ja_pairs + en_pairs
used = {x["id"] for x in items}

ja_ids = [i for i, t in jpn.items() if 8 <= len(t) <= 60 and f"tatoeba:ja:{i}" not in used]
en_ids = [i for i, t in eng.items() if 20 <= len(t) <= 150 and f"tatoeba:en:{i}" not in used]
speed = ([{"src": "ja", "text": jpn[i]} for i in rng.sample(ja_ids, 1000)]
         + [{"src": "en", "text": eng[i]} for i in rng.sample(en_ids, 1000)])

(OUT / "eval_set.json").write_text(json.dumps(items, ensure_ascii=False, indent=0), encoding="utf-8")
(OUT / "speed_set.json").write_text(json.dumps(speed, ensure_ascii=False), encoding="utf-8")
by = {}
for x in items:
    by[(x["domain"], x["src"])] = by.get((x["domain"], x["src"]), 0) + 1
print("eval:", len(items), by, " speed:", len(speed))
for x in ja_pairs[:3] + en_pairs[:3]:
    print("  ", x["text"], "=>", x["ref"])
