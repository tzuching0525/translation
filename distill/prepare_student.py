"""Prepare the phase-2 data: held-out sets, the student's vocabulary and its SentencePiece model.

Usage: python -I prepare_student.py WORK
  Reads WORK/phase1/pairs/train.jsonl (the teacher's pairs), WORK/data_tatoeba (for human Chinese
  translations) and NLLB's SentencePiece model from the app's model folder. Writes WORK/phase2/data/:
    train.jsonl              {"id", "src", "text", "zh"}: the teacher's pairs left for training
    dev.jsonl                held-out pairs (400 per source: Tatoeba ja/en, generated ja/en; 200 each of
                             the short ja/en texts), to pick the best checkpoint by agreement with the teacher
    test.jsonl               500 ja + 500 en Tatoeba sentences that have a human Chinese translation
                             ("ref"), held out, to compare student, teacher and NLLB on the same texts
  test.jsonl and dev.jsonl already in WORK/phase2/data are kept (dev only gains new groups), so every
  student is measured on the same texts.
    sentencepiece.bpe.model  NLLB's model with the pieces this data never uses marked unused: text is then
                             split only into kept pieces (a dropped piece falls back to smaller ones)
    vocab.json               the student's vocabulary in embedding order: specials, kept pieces in NLLB
                             order, added characters, then the language codes
    init.json                for each added character, the NLLB pieces whose embeddings start it
                             (鑰 <- 钥, ’ <- '); an empty list means the mean embedding
  NLLB's vocabulary lacks many common characters (喔 嗯 哇 鑰 廚 蘋, ’ —): it reads and writes them as
  <unk>. Every such character in the data is added to the student's vocabulary.
    dataset-metadata.json    for `kaggle datasets create` (private)
"""
import csv
import json
import random
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import opencc
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb

WORK = Path(sys.argv[1])
OUT = WORK / "phase2" / "data"
OUT.mkdir(parents=True, exist_ok=True)
TD = WORK / "data_tatoeba"
SPECIALS = ["<s>", "<pad>", "</s>", "<unk>"]          # NLLB's ids 0-3
LANGS = ["eng_Latn", "jpn_Jpan", "zho_Hant"]
NORMAL, UNUSED = 1, 5                                  # SentencePiece piece types
csv.field_size_limit(10 ** 7)
rng = random.Random(20261224)


def find_spm():
    import os
    base = Path(os.environ["LOCALAPPDATA"]) / "ScreenTranslator" / "models"
    for name in ("nllb-200-distilled-600M-int8", "nllb-200-distilled-1.3B-int8"):
        p = base / name / "sentencepiece.bpe.model"
        if p.exists():
            return p
    raise SystemExit(f"no NLLB sentencepiece.bpe.model under {base}: download a model in the app first")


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
            out.setdefault(a, b)
    return out


def write(name, rows):
    with open(OUT / name, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# --- held-out sets ---------------------------------------------------------------------------
pairs = [json.loads(line) for line in open(WORK / "phase1" / "pairs" / "train.jsonl", encoding="utf-8")]
cmn = sentences("cmn_sentences.tsv")
refs = {}
for lang, f in (("ja", "jpn-cmn_links.tsv"), ("en", "eng-cmn_links.tsv")):
    for a, b in links(f).items():
        if b in cmn:
            refs[f"tatoeba:{lang}:{a}"] = cmn[b]

# The held-out sets stay the same from one student to the next, so their scores compare: when OUT
# already has them they are kept, and only a group new to the data (short:) gets dev rows added.
def read(name):
    path = OUT / name
    return [json.loads(line) for line in open(path, encoding="utf-8")] if path.exists() else None


DEV_SIZE = {"tatoeba:ja:": 400, "tatoeba:en:": 400, "syn:ja:": 400, "syn:en:": 400,
            "short:ja:": 200, "short:en:": 200}
test = read("test.jsonl")
if test is None:
    test = []
    for lang, lo, hi in (("ja", 6, 60), ("en", 15, 150)):
        cand = [p for p in pairs if p["src"] == lang and p["id"] in refs and lo <= len(p["text"]) <= hi]
        test += [dict(p, ref=refs[p["id"]]) for p in rng.sample(cand, 500)]
held = {p["id"] for p in test}

dev = read("dev.jsonl") or []
for prefix, n in DEV_SIZE.items():
    if any(r["id"].startswith(prefix) for r in dev):
        continue
    cand = [p for p in pairs if p["id"].startswith(prefix) and p["id"] not in held]
    dev += rng.sample(cand, min(n, len(cand)))
held |= {p["id"] for p in dev}
train = [p for p in pairs if p["id"] not in held]
rng.shuffle(train)

# --- vocabulary --------------------------------------------------------------------------------
raw = find_spm().read_bytes()
full = spm.SentencePieceProcessor(model_proto=raw)
used, unknown = Counter(), Counter()
for p in pairs:
    for t in (p["text"], p["zh"]):
        for piece, i in zip(full.encode(t, out_type=str), full.encode(t)):
            if i == full.unk_id():
                unknown.update(piece)           # a run of unknown characters comes as one piece
            else:
                used[piece] += 1


def wanted_char(c):
    o = ord(c)
    return (o < 0x250 or 0x2000 <= o < 0x2070 or 0x3000 <= o < 0x3100 or 0x3400 <= o < 0x4DC0
            or 0x4E00 <= o < 0xA000 or 0xF900 <= o < 0xFB00 or 0xFF00 <= o < 0xFFF0)


model = pb.ModelProto()
model.ParseFromString(raw)
# Every piece the data uses, plus every single character of the scripts the app reads, so any new
# word can still be spelled out of kept pieces.
keep = set(used) | {p.piece for p in model.pieces
                    if p.type == NORMAL and len(p.piece.lstrip("\u2581")) <= 1
                    and all(wanted_char(c) for c in p.piece.lstrip("\u2581"))}


def trimmed():
    m = pb.ModelProto()
    m.CopyFrom(model)
    for p in m.pieces:
        if p.type == NORMAL and p.piece not in keep:
            p.type = UNUSED
    return m


# A piece whose characters are not pieces themselves (齟齬) cannot fall back to smaller ones: keep it.
for _ in range(5):
    sp = spm.SentencePieceProcessor(model_proto=trimmed().SerializeToString())
    extra = set()
    for p in model.pieces:
        if p.type == NORMAL and p.piece not in keep and all(wanted_char(c) for c in p.piece.lstrip("\u2581")):
            extra |= {q for q in sp.encode(p.piece.replace("\u2581", " "), out_type=str) if q not in keep}
    if not extra:
        break
    keep |= extra
small = trimmed()
pieces = [p.piece for p in small.pieces if p.type == NORMAL]

# Characters NLLB cannot read or write: add them, after all of NLLB's pieces (lowest score).
t2s = opencc.OpenCC("t2s")
PUNCT = {"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-", "～": "~", "〜": "~", "・": "·"}
added = sorted((c for c in unknown if wanted_char(c) and not c.isspace()), key=lambda c: -unknown[c])
low = min(p.score for p in small.pieces)
init = {}
for c in added:
    q = small.pieces.add()
    q.piece, q.score, q.type = c, low - 1, NORMAL
    src = [x for x in dict.fromkeys([t2s.convert(c), PUNCT.get(c, ""), unicodedata.normalize("NFKC", c)])
           if x and x != c and full.piece_to_id(x) != full.unk_id()]
    init[c] = src[:1]
sp = spm.SentencePieceProcessor(model_proto=small.SerializeToString())
vocab = SPECIALS + pieces + added + LANGS
(OUT / "sentencepiece.bpe.model").write_bytes(small.SerializeToString())
(OUT / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
(OUT / "init.json").write_text(json.dumps(init, ensure_ascii=False), encoding="utf-8")

vset = set(vocab)
changed, missing = 0, Counter()
for p in pairs:
    for t in (p["text"], p["zh"]):
        a = sp.encode(t, out_type=str)
        changed += a != full.encode(t, out_type=str)
        missing.update(x for x in a if x not in vset)
write("train.jsonl", train)
write("dev.jsonl", dev)
write("test.jsonl", test)
(OUT / "dataset-metadata.json").write_text(json.dumps({
    "title": "screen-translator-pairs",
    "id": "tzuching0525/screen-translator-pairs",
    "licenses": [{"name": "other"}],
    "description": "Private. Teacher (Qwen4) translations of Tatoeba (CC BY 2.0 FR) and generated lines into "
                   "Taiwan Traditional Chinese, with the student's trimmed NLLB vocabulary.",
}, indent=1), encoding="utf-8")

print(f"train {len(train)}, dev {len(dev)}, test {len(test)} "
      f"(ja {sum(p['src'] == 'ja' for p in test)}, en {sum(p['src'] == 'en' for p in test)})")
print(f"vocabulary {len(vocab)} (NLLB {full.get_piece_size()}): {len(pieces)} NLLB pieces "
      f"({len(used)} used, the rest single characters and unsplittable pieces), {len(added)} added characters "
      f"({sum(unknown[c] for c in added)} uses; {sum(1 for c in added if init[c])} start from a similar piece)")
print("  most used added:", " ".join(f"{c}{'<' + init[c][0] if init[c] else ''}" for c in added[:30]))
print(f"texts split differently from NLLB: {changed}; pieces still outside the vocabulary: "
      f"{sum(missing.values())} {missing.most_common(10)}")
for t in ["鬱陶しいなあ、もう！", "WARNING: LOW BATTERY", "齟齬が生じた", "Don’t go—wait, 喔！鑰匙在廚房"]:
    print("  ", t, sp.encode(t, out_type=str))
print("wrote", OUT)
