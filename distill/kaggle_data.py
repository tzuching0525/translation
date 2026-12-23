"""Kaggle data job (2x T4): make the phase-1 distillation data with llama.cpp.

mode "generate": a fast LLM (Qwen3-30B-A3B) writes in-domain source lines: manga, game and app/web
  text in Japanese and English -> /kaggle/working/synthetic.jsonl
mode "translate": the teacher (Qwen4-35B-A3B) translates source lines into Traditional Chinese as
  used in Taiwan, several texts per request (JSON array in, JSON array out), until its time budget
  is used -> /kaggle/working/pairs.jsonl. result.json says where the next job should continue.

push_data_job.py puts kaggle_common.py in front of this file and fills in CONFIG.
"""
CONFIG = {}   # filled in by push_data_job.py

SYSTEM_TRANSLATE = (
    "You are a professional translator for games, manga and app interfaces. "
    "Translate texts into Traditional Chinese as used in Taiwan (台灣繁體中文, with Taiwanese wording). "
    "The texts were read from the screen by OCR, so they may be fragments or contain small recognition "
    "errors; translate what they most likely mean. Keep the tone: casual speech stays casual, a short "
    "label stays a short label. Keep names, numbers and symbols. Translate every word: leave no English "
    "or Japanese words in the translation, except names, abbreviations such as HP or PDF, and product "
    "names. Even a very short text, a sound or a line of only punctuation is translated as it is "
    "(for example \"...but?\" becomes \"……但是？\"). Never add notes, quotes, numbering, markdown or "
    "explanations. "
    "The user sends a JSON array of texts that are unrelated to each other. Translate each text on its "
    "own and answer with a JSON array of the same length: the translations, in the same order."
)

# ---- generate -------------------------------------------------------------------------------

MANGA_GENRES = ["shonen action", "romantic comedy", "slice of life", "horror", "mystery", "sports",
                "isekai fantasy", "school comedy", "science fiction", "historical drama", "idol and showbiz",
                "cooking", "workplace comedy", "martial arts", "supernatural", "gag", "detective",
                "post-apocalyptic adventure", "family drama", "magical girl"]
MANGA_PARTS = ["speech-bubble dialogue between two characters", "shouted lines and battle cries",
               "a character's inner monologue", "narration captions", "sound effects drawn in the art",
               "short reactions and interjections", "teasing and joking banter",
               "polite speech to a teacher, boss or customer", "a villain's taunts and threats",
               "a small child's way of speaking", "an old person's way of speaking",
               "a heated argument", "a confession or emotional scene", "thoughts written in small text"]
GAME_GENRES = ["fantasy JRPG", "action RPG", "visual novel", "farming sim", "sci-fi shooter",
               "mobile gacha game", "puzzle game", "horror adventure", "racing game", "strategy game",
               "fighting game", "MMORPG", "rhythm game", "survival crafting game", "dating sim",
               "roguelike dungeon crawler", "monster-collecting RPG", "detective adventure"]
GAME_PARTS = ["story dialogue", "battle log messages", "main menu and pause menu labels",
              "settings options and their descriptions", "item, weapon and skill descriptions",
              "quest titles and objectives", "tutorial hints and loading-screen tips",
              "gacha, event and maintenance notices", "achievement names and descriptions",
              "shopkeeper and villager lines", "confirmation and error dialogs",
              "status effects and character stat labels", "multiplayer lobby and chat messages",
              "boss lines before and after a fight", "save, load and inventory screen text"]
APP_PARTS = ["settings screen labels", "buttons and menu items", "error and warning messages",
             "push notifications", "onboarding screens", "help-center article sentences",
             "product page text", "news article sentences", "blog post sentences", "social media posts",
             "forum questions and answers", "email snippets", "checkout and payment screens",
             "file and system dialogs", "developer documentation sentences", "app store descriptions",
             "terms and privacy notices in plain words", "customer support chat replies"]
APP_TOPICS = ["a photo editor", "a banking app", "a note-taking app", "a music player", "a smart-home app",
              "an online shop", "a travel booking site", "a fitness tracker", "a chat app",
              "a video game launcher", "an office suite", "a web browser", "a cloud storage service",
              "a news site", "a recipe site", "a language-learning app", "a video streaming service",
              "a calendar app", "a map and navigation app", "a password manager", "a food delivery app"]
THEMES = ["a rainy afternoon", "a lost cat", "a summer festival", "exam week", "a haunted school",
          "a space station", "a convenience store at night", "a dragon attack", "a cooking contest",
          "a broken robot", "a first date", "a train that never stops", "a secret organization",
          "a tournament final", "a village in the snow", "a pirate ship", "a cursed sword",
          "an office deadline", "a beach trip", "a missing sister", "a talking fox", "a power outage",
          "a mountain shrine", "a band's first concert", "a time loop", "a royal ball", "a heist",
          "a hospital night shift", "a zombie outbreak", "a moving day", "a magic academy", "a desert caravan",
          "a baseball game", "a karaoke night", "a rival transfer student", "a bakery", "a detective's office",
          "an underwater city", "a typhoon", "a new year's visit to a shrine", "a video call with family",
          "a lost wallet", "a part-time job", "a dungeon trap", "a wedding", "a farewell at the station"]
LENGTHS = ("Mix the lengths: about a third very short (one to four words), about a third single "
           "sentences, the rest two or three sentences.")


def gen_prompt(rng, lang):
    w = CONFIG["mix"][lang]
    kind = rng.choices(list(w), weights=list(w.values()))[0]
    theme = rng.choice(THEMES)
    if kind == "manga":
        what = f"{rng.choice(MANGA_PARTS)} from a {rng.choice(MANGA_GENRES)} manga, around {theme}"
    elif kind == "game":
        what = f"{rng.choice(GAME_PARTS)} from a {rng.choice(GAME_GENRES)} video game, around {theme}"
    else:
        what = f"{rng.choice(APP_PARTS)} for {rng.choice(APP_TOPICS)}"
    if lang == "ja":
        language = ("natural Japanese as it is really written in Japanese " + kind +
                    " (not translated-sounding; use casual speech, polite speech, kanji, hiragana and "
                    "katakana as real text would)")
    else:
        language = f"natural English as it is really written in English {kind} (not translated-sounding)"
    n = CONFIG["lines_per_request"]
    text = (f"Write {n} different texts: {what}. Write them in {language}. Vary the wording, characters "
            f"and situations; don't repeat yourself. {LENGTHS} Don't number them. "
            f"Answer with a JSON array of strings.")
    return kind, text


def keep_line(lang, s):
    s = s.strip()
    if not s or len(s) > (200 if lang == "ja" else 300):
        return None
    if lang == "ja" and not re.search(r"[\u3040-\u30ff]", s):
        return None                          # no kana: probably Chinese, not Japanese
    if lang == "en":
        letters = re.findall(r"[^\W\d_]", s)
        if not letters or sum(c.isascii() for c in letters) / len(letters) < 0.9:
            return None
    return s


def generate():
    t = CONFIG["model"]
    exe, help_text = prebuilt()
    model = download(t)
    proc = start_server(exe, model, help_text, t)
    out_path = f"{WORK}/synthetic.jsonl"
    seen = set()
    count = {"ja": 0, "en": 0}
    kinds = {}
    stats = {"requests": 0, "bad_requests": 0, "dropped": 0, "dupes": 0, "tokens": 0}
    result["meta"]["generate"] = {"count": count, "kinds": kinds, "stats": stats}
    target = CONFIG["target"]
    rng = random.Random(CONFIG.get("seed", 1))
    fh = open(out_path, "a", encoding="utf-8")
    last_save = [time.time()]

    def specs():
        k = 0
        while any(count[l] < target[l] for l in target):
            lang = rng.choices([l for l in target if count[l] < target[l]],
                               weights=[target[l] - count[l] for l in target if count[l] < target[l]])[0]
            kind, prompt = gen_prompt(rng, lang)
            k += 1
            yield {"lang": lang, "kind": kind, "prompt": prompt, "seed": k}

    def worker(spec):
        n = CONFIG["lines_per_request"]
        out, _, ctok = chat([{"role": "user", "content": spec["prompt"]}], 60 * n,
                            json_array(max(1, n - 5), n + 5), temperature=1.0, top_p=0.95, seed=spec["seed"])
        return json.loads(out), ctok

    def on_done(i, spec, res):
        stats["requests"] += 1
        if isinstance(res, Exception) or not isinstance(res[0], list):
            stats["bad_requests"] += 1
            return
        lines, ctok = res
        stats["tokens"] += ctok
        lang = spec["lang"]
        for s in lines:
            s = keep_line(lang, s) if isinstance(s, str) else None
            if s is None:
                stats["dropped"] += 1
                continue
            key = (lang, re.sub(r"\W+", "", s.lower()))
            if key in seen:
                stats["dupes"] += 1
                continue
            seen.add(key)
            count[lang] += 1
            kinds[f"{lang}:{spec['kind']}"] = kinds.get(f"{lang}:{spec['kind']}", 0) + 1
            fh.write(json.dumps({"id": f"syn:{lang}:{count[lang]}", "src": lang, "text": s,
                                 "kind": spec["kind"]}, ensure_ascii=False) + "\n")
        if time.time() - last_save[0] > 60:
            last_save[0] = time.time()
            fh.flush()
            stats["elapsed_s"] = round(time.time() - T0)
            save()
            log(f"generated {count}, {stats}")

    deadline = T0 + CONFIG["budget_s"]
    try:
        run_streaming(specs(), worker, t["slots"], deadline, on_done)
    finally:
        fh.close()
        stop_server(proc)
    stats["elapsed_s"] = round(time.time() - T0)
    log(f"done: {count} {stats}")


# ---- translate ------------------------------------------------------------------------------

def est_in(item):
    return len(item["text"]) if item["src"] == "ja" else len(item["text"]) / 3.5


def max_out(texts, src):
    per = [(2 * len(t) if src == "ja" else 0.8 * len(t)) + 16 for t in texts]
    return int(min(1500, 40 + sum(per)))


def make_chunks(items, bs, cap=450):
    """Same-language chunks of at most bs texts and about `cap` input tokens, in input order."""
    open_ = {}
    for it in items:
        c = open_.setdefault(it["src"], [])
        if c and (len(c) >= bs or sum(est_in(x) for x in c) + est_in(it) > cap):
            yield c
            c = open_[it["src"]] = []
        c.append(it)
    for c in open_.values():
        if c:
            yield c


def translate_texts(texts, src, stats):
    """Translate a list of same-language texts in one request; on a malformed answer, split in two."""
    n = len(texts)
    try:
        out, _, ctok = chat([{"role": "system", "content": SYSTEM_TRANSLATE},
                             {"role": "user", "content": json.dumps(texts, ensure_ascii=False)}],
                            max_out(texts, src), json_array(n, n))
        stats["tokens"] += ctok
        arr = json.loads(out)
        if isinstance(arr, list) and len(arr) == n and all(isinstance(s, str) for s in arr):
            return [s.strip() for s in arr]
    except Exception as e:  # noqa: BLE001
        stats["last_error"] = str(e)[:300]
    stats["splits"] += 1
    if n == 1:
        return [None]
    h = n // 2
    return translate_texts(texts[:h], src, stats) + translate_texts(texts[h:], src, stats)


def load_inputs():
    items = []
    for k, inp in enumerate(CONFIG["inputs"]):
        path = find_input(inp["file"])
        if not path:
            raise RuntimeError(f"input {inp['file']} not found under /kaggle/input")
        with open(path, encoding="utf-8") as fh:
            lines = fh.readlines()
        end = len(lines) if inp.get("count") is None else min(len(lines), inp["start"] + inp["count"])
        for j in range(inp["start"], end):
            x = json.loads(lines[j])
            x["_pos"] = (k, j)
            items.append(x)
        log(f"input {inp['file']}: lines {inp['start']}..{end} of {len(lines)}")
    return items


def translate():
    t = CONFIG["model"]
    items = load_inputs()
    exe, help_text = prebuilt()
    model = download(t)
    proc = start_server(exe, model, help_text, t)
    out = open(f"{WORK}/pairs.jsonl", "a", encoding="utf-8")
    done = set()
    stats = {"done": 0, "failed": 0, "splits": 0, "tokens": 0}
    tests = []
    result["meta"]["translate"] = {"stats": stats, "batch_tests": tests}
    last_save = [time.time()]
    deadline = T0 + CONFIG["budget_s"]

    def worker(chunk):
        return translate_texts([x["text"] for x in chunk], chunk[0]["src"], stats)

    def on_done(i, chunk, res, bs):
        if isinstance(res, Exception):
            res = [None] * len(chunk)
            stats["last_error"] = "chunk failed"
        for x, o in zip(chunk, res):
            done.add(x["_pos"])
            stats["done" if o else "failed"] += 1
            out.write(json.dumps({"id": x["id"], "src": x["src"], "text": x["text"], "out": o, "bs": bs},
                                 ensure_ascii=False) + "\n")
        if time.time() - last_save[0] > 60:
            last_save[0] = time.time()
            out.flush()
            stats["elapsed_s"] = round(time.time() - T0)
            save()
            log(f"progress {stats}")

    pos = 0
    try:
        # Short tests of a few batch sizes on the first inputs (their translations are kept too),
        # then the fastest size for the rest.
        for bs in CONFIG["batch_sizes"]:
            part = items[pos:pos + CONFIG["test_items"]]
            if not part or time.time() > deadline:
                break
            t0, d0 = time.time(), stats["done"]
            run_streaming(list(make_chunks(part, bs)), worker, t["slots"], deadline,
                          lambda i, c, r, bs=bs: on_done(i, c, r, bs))
            pos += len(part)
            tests.append({"bs": bs, "n": len(part), "texts_per_s": round((stats["done"] - d0) / (time.time() - t0), 2),
                          "splits_so_far": stats["splits"]})
            log(f"batch test {tests[-1]}")
            save()
        best = max(tests, key=lambda r: r["texts_per_s"])["bs"] if tests else CONFIG["batch_sizes"][0]
        result["meta"]["translate"]["best_bs"] = best
        t0, d0 = time.time(), stats["done"]
        run_streaming(make_chunks(items[pos:], best), worker, t["slots"], deadline,
                      lambda i, c, r: on_done(i, c, r, best))
        stats["main_texts_per_s"] = round((stats["done"] - d0) / max(1, time.time() - t0), 2)
    finally:
        out.close()
        stop_server(proc)
        # Where the next job continues, per input file: the first line not translated.
        nxt = []
        for k, inp in enumerate(CONFIG["inputs"]):
            mine = [x["_pos"][1] for x in items if x["_pos"][0] == k]
            todo = [j for j in mine if (k, j) not in done]
            nxt.append({"file": inp["file"], "next_start": min(todo) if todo else (max(mine) + 1 if mine else inp["start"]),
                        "left_in_range": len(todo)})
        result["meta"]["translate"]["next"] = nxt
        stats["elapsed_s"] = round(time.time() - T0)
        log(f"done: {stats} next {nxt}")


if __name__ == "__main__":
    try:
        result["meta"]["config"] = {k: v for k, v in CONFIG.items()}
        info()
        {"generate": generate, "translate": translate}[CONFIG["mode"]]()
        result["meta"]["ok"] = True
    except Exception:  # noqa: BLE001
        result["meta"]["ok"] = False
        result["meta"]["error"] = traceback.format_exc()[-4000:]
        log(result["meta"]["error"])
    result["meta"]["total_s"] = round(time.time() - T0)
    save()
    log("done")
