"""Build short source texts that student-1 handled badly, for the teacher to translate.

Usage: python -I build_short.py WORK
  student-1 guessed a meaning for names standing alone (タナカ -> 章魚, コモナ -> 逗號), mistranslated
  some one-word labels (Back -> 回購, Lv.12 -> 第12月): such texts are rare in the phase-1 data (390 of
  40k generated English lines are one word). Writes WORK/phase1/sources/short.jsonl, one
  {"id": "short:LANG:N", "src", "text", "kind"} per line, in a fixed random order:
    name      katakana words and capitalised English names found in the phase-1 sources
    invented  made-up names (random katakana morae, random English syllables), as in games and manga
    word      single words from the generated app/game/manga lines (English), kanji nouns (Japanese)
    stat      labels with numbers (Lv.12, HP 120/150, 第3話, 残り2回)
  Names and words come alone or with what surrounds them on screen: "!", "?", "…", さん/くん, "Mr.".
  Texts of the phase-0 evaluation set, and the names and words used to check student-1 by hand, are
  left out, so later checks stay fair.
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

WORK = Path(sys.argv[1])
SOURCES = WORK / "phase1" / "sources"
SYNTHETIC = WORK / "phase1" / "out" / "screen-translator-gen-sources" / "synthetic.jsonl"
rng = random.Random(20261225)

# Used to check student-1 by hand (see README): never trained on.
PROBES = {"コモナ", "アリア", "タナカ", "ユウキ", "キャロット", "ミナ", "レオン", "ソフィア", "エリア", "コンマ",
          "Komona", "Aria", "Lyra", "Zelkor", "Mina", "Back", "Save", "Load", "Exit", "General", "OK", "HP",
          "はい", "いいえ", "戻る", "決定", "セーブ", "ロード"}

TARGET = {"name:ja": 8000, "name:en": 3000, "invented:ja": 4000, "invented:en": 3000,
          "word:ja": 3000, "word:en": 4000, "stat:ja": 1000, "stat:en": 1000}


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


tatoeba = load(SOURCES / "tatoeba.jsonl")
synthetic = load(SYNTHETIC)
evalset = json.loads((WORK / "phase0" / "eval_set.json").read_text(encoding="utf-8"))
texts = {"ja": [r["text"] for r in tatoeba + synthetic if r["src"] == "ja"],
         "en": [r["text"] for r in tatoeba + synthetic if r["src"] == "en"]}
existing = {r["text"].strip() for r in tatoeba + synthetic}

KATAKANA = re.compile(r"[\u30a1-\u30fa\u30fc]{2,10}")
held = set(PROBES)
for x in evalset:
    held |= set(KATAKANA.findall(x["text"])) | set(re.findall(r"[A-Za-z]+", x["text"])) | {x["text"].strip()}


def sample_weighted(counter, n):
    """Half from the most frequent, half at random from the rest (rare names matter too)."""
    common = [w for w, _ in counter.most_common()]
    top, rest = common[:n // 2], common[n // 2:]
    return top + rng.sample(rest, min(len(rest), n - len(top)))


# --- names found in the sources ----------------------------------------------------------------
kata = Counter(w for t in texts["ja"] for w in KATAKANA.findall(t) if not re.fullmatch(r"ー+", w[1:]))
kata = Counter({w: c for w, c in kata.items() if w not in held and w[0] != "ー"})
lower = Counter(w for t in texts["en"] for w in re.findall(r"\b[a-z][a-z]+\b", t))
proper = Counter()
for t in texts["en"]:
    words = re.findall(r"[A-Za-z][a-z]+", t)
    for w in words[1:]:                       # not the first word: that one is capitalised anyway
        if w[0].isupper() and len(w) >= 3 and w.lower() not in lower and w not in held:
            proper[w] += 1

# --- made-up names -------------------------------------------------------------------------------
MORAE = ("ア イ ウ エ オ カ キ ク ケ コ サ シ ス セ ソ タ チ ツ テ ト ナ ニ ヌ ネ ノ ハ ヒ フ ヘ ホ マ ミ ム メ モ "
         "ヤ ユ ヨ ラ リ ル レ ロ ワ ガ ギ グ ゲ ゴ ザ ジ ズ ゼ ゾ ダ デ ド バ ビ ブ ベ ボ パ ピ プ ペ ポ "
         "キャ キュ キョ シャ シュ ショ チャ チュ チョ リャ リュ リョ ニャ ジャ ジュ ジョ ティ ディ ファ フィ "
         "フェ ヴァ ヴィ ウィ ウェ").split()
TAILS = ["", "", "", "ン", "ー", "ッ"]


def katakana_name():
    s = "".join(rng.choice(MORAE) for _ in range(rng.choice((2, 2, 3, 3, 3, 4))))
    return s + rng.choice(TAILS) if not s.endswith(("ン", "ー")) else s


ONSETS = "b c d f g h j k l m n p r s t v w z br cr dr fr gr kr pr tr th sh ch st sk sl".split()
VOWELS = "a e i o u a e i o ae ai ea ia io ei ou".split()
CODAS = ["", "", "", "n", "r", "l", "s", "th", "x", "k", "m", "nd", "rn", "ll"]


def english_name():
    syl = [rng.choice(ONSETS) + rng.choice(VOWELS) for _ in range(rng.choice((2, 2, 3)))]
    return ("".join(syl) + rng.choice(CODAS)).capitalize()


# --- single words --------------------------------------------------------------------------------
STOP = set("""the a an and or but of to in on at by for with from as is are was were be been being it its
this that these those you your yours he him his she her they them their we us our i me my mine not no
yes do does did have has had will would can could should may might must shall than then so if when
what who whom which where why how all any some each every just very too also only into onto out up
down over under about after before again more most other such own same there here off""".split())
syn_en = [r["text"] for r in synthetic if r["src"] == "en"]
en_words = Counter(w.lower() for t in syn_en for w in re.findall(r"\b[A-Za-z][a-z]{2,14}\b", t))
en_words = Counter({w: c for w, c in en_words.items()
                    if w not in STOP and w.capitalize() not in held and w not in held and c >= 2})
# A whole run of 2-4 kanji followed by a particle, punctuation or the end: a noun (戦場), not a verb
# stem cut from its ending (飛ぶ -> 空飛).
KANJI_WORD = re.compile(r"(?<![\u4e00-\u9fff])[\u4e00-\u9fff]{2,4}(?![\u4e00-\u9fff])"
                        r"(?=[をがはのにでともへや、。！？!?…\s」』）)]|$)")
ja_words = Counter(w for t in texts["ja"] for w in KANJI_WORD.findall(t))
ja_words = Counter({w: c for w, c in ja_words.items() if w not in held and c >= 2})


# --- labels with numbers ---------------------------------------------------------------------------
def stat(lang):
    n, m = rng.randint(1, 99), rng.randint(1, 999)
    a, b = sorted((rng.randint(1, 9999), rng.randint(1, 9999)))
    if lang == "en":
        forms = [f"Lv.{n}", f"Lv {n}", f"LV{n}", f"Level {n}", f"HP {a}/{b}", f"MP {a}/{b}", f"EXP +{m}",
                 f"ATK +{n}", f"DEF -{n}", f"x{n}", f"Stage {n % 9 + 1}-{m % 9 + 1}", f"Chapter {n}",
                 f"Ch. {n}", f"Floor {n}", f"Wave {n % 9 + 1}/{n % 9 + 2 + m % 5}", f"{m} Gold", f"{m}G",
                 f"Day {n}", f"Page {n} of {n + m}", f"{n}%", f"{n} min ago", f"{m} items",
                 f"Step {n % 5 + 1} of {n % 5 + 2 + m % 4}", f"{n} new messages", f"Rank {n}",
                 f"Combo x{n}", f"Turn {n}", f"Round {n % 12 + 1}", f"{n}/{n + m % 50}", f"No. {m}"]
    else:
        forms = [f"Lv.{n}", f"レベル{n}", f"第{n}話", f"第{n}章", f"{n}階", f"残り{n % 9 + 1}回", f"{m}コイン",
                 f"{n}日目", f"ステージ{n % 9 + 1}-{m % 9 + 1}", f"{n}分前", f"{m}件", f"HP {a}/{b}",
                 f"{m}ゴールド", f"×{n}", f"{n}ターン目", f"{n}連勝", f"{n}位", f"あと{n}秒", f"{n}%オフ",
                 f"{n}巻", f"{m}円", f"{n}人", f"{n}コンボ", f"経験値+{m}", f"攻撃力+{n}"]
    return rng.choice(forms)


# --- what surrounds a name or a word on screen ------------------------------------------------------
def dress_name(w, lang):
    r = rng.random()
    if lang == "ja":
        if r < 0.45:
            return w
        if r < 0.65:
            return w + rng.choice(["！", "！！", "？", "…", "っ！", "ーっ！", "？！"])
        if r < 0.85:
            return w + rng.choice(["さん", "くん", "ちゃん", "様", "先生", "さま"]) + rng.choice(["", "", "！", "？", "…"])
        return rng.choice([f"{w}って誰？", f"{w}！{w}！", f"「{w}」", f"{w}…？", f"{w}の家", f"{w}だ！"])
    if r < 0.45:
        return w
    if r < 0.65:
        return w + rng.choice(["!", "!!", "?", "...", "?!"])
    if r < 0.8:
        return w.upper() + rng.choice(["", "!", "!!"])
    if r < 0.9:
        return rng.choice(["Mr. ", "Ms. ", "Lady ", "Sir ", "Captain ", "Dr. ", "King ", "Professor "]) + w
    return rng.choice([f"Who is {w}?", f"{w}! {w}!", f'"{w}"', f"{w}'s house", f"It's {w}!"])


def dress_word(w, lang):
    if lang == "ja":
        return w
    r = rng.random()
    if r < 0.55:
        return w.capitalize()
    if r < 0.75:
        return w
    if r < 0.9:
        return w.upper()
    return w.capitalize() + rng.choice(["...", "!", "?", ":"])


rows, seen = [], set(existing) | held


def add(kind, lang, text):
    text = text.strip()
    if text and text not in seen:
        seen.add(text)
        rows.append({"src": lang, "text": text, "kind": kind})
        return True
    return False


def fill(key, make, limit=50):
    """Add TARGET[key] texts made by make(); give up after `limit` misses in a row."""
    kind, lang = key.split(":")
    n = misses = 0
    while n < TARGET[key] and misses < limit:
        if add(kind, lang, make()):
            n, misses = n + 1, 0
        else:
            misses += 1
    return n


counts = {}
for key, pool, dress in (("name:ja", kata, dress_name), ("name:en", proper, dress_name),
                         ("word:ja", ja_words, dress_word), ("word:en", en_words, dress_word)):
    lang = key.split(":")[1]
    words = sample_weighted(pool, TARGET[key])
    it = iter(words)
    counts[key] = fill(key, lambda: dress(next(it, ""), lang))
    counts[key + " (found)"] = len(pool)
counts["invented:ja"] = fill("invented:ja", lambda: dress_name(katakana_name(), "ja"))
counts["invented:en"] = fill("invented:en", lambda: dress_name(english_name(), "en"))
counts["stat:ja"] = fill("stat:ja", lambda: stat("ja"), 500)
counts["stat:en"] = fill("stat:en", lambda: stat("en"), 500)

rng.shuffle(rows)
nums = Counter()
with open(SOURCES / "short.jsonl", "w", encoding="utf-8", newline="\n") as fh:
    for r in rows:
        nums[r["src"]] += 1
        fh.write(json.dumps({"id": f"short:{r['src']}:{nums[r['src']]}", **r}, ensure_ascii=False) + "\n")
print(json.dumps(counts, ensure_ascii=False))
print(f"{SOURCES / 'short.jsonl'}: {len(rows)} texts ({dict(nums)})")
for kind in ("name", "invented", "word", "stat"):
    for lang in ("ja", "en"):
        print(kind, lang, [r["text"] for r in rows if r["kind"] == kind and r["src"] == lang][:12])
