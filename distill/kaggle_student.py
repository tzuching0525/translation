"""Kaggle job for phase 2: build the student from NLLB-600M, train it on the teacher's pairs, export it.

push_student_job.py puts CONFIG in front of this file and pushes it as a script notebook (T4 x2, internet
on, the private dataset screen-translator-pairs attached). Every step writes /kaggle/working/result.json.
  1. build   NLLB-600M with its decoder cut to CONFIG["decoder_keep"] (3 of 12 layers) and its vocabulary
             cut to vocab.json: rows copied from NLLB, added characters started from init.json. Saved and
             loaded again, and the logits are compared, so a wrong embedding scale or tie shows at once.
  2. check   the untrained student exported to CTranslate2 (float32) must score a sentence like PyTorch,
             so an export problem shows in minutes instead of after hours of training.
  3. train   both GPUs (torchrun, DDP), fp16, label smoothing, generated lines and short texts upsampled,
             some English sources upper-cased or given OCR-like errors; chrF against the teacher on dev
             twice an epoch;
             the best checkpoint is kept; the learning-rate schedule is fitted to the time budget.
  4. export  CTranslate2 int8 in /kaggle/working/student-ct2 with the student's SentencePiece model as
             sentencepiece.bpe.model (the file name the app loads) and screen_translator_model.json
             (so the app offers the folder once it is copied into its models folder), the fp16
             checkpoint in student-hf,
             and chrF on the held-out test set (human references and teacher) with CPU timing.
"""
import json
import math
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter

LOCAL = bool(CONFIG.get("local"))  # noqa: F821 (CONFIG is put in front of this file)
WORK = CONFIG.get("work", "/kaggle/working")
TMP = CONFIG.get("tmp", "/tmp/student")
RESULT = os.path.join(WORK, "result.json")
T0 = float(os.environ.get("STUDENT_T0") or time.time())
LANGS = ("eng_Latn", "jpn_Jpan", "zho_Hant")
result = {"meta": {"config": CONFIG}}


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def save():
    tmp = RESULT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, RESULT)


def sh(cmd):
    log("$ " + " ".join(cmd))
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {p.stdout[-3000:]}")
    return p.stdout


def data_dir():
    if CONFIG.get("data_dir"):
        return CONFIG["data_dir"]
    for root, _, files in os.walk("/kaggle/input"):
        if "vocab.json" in files:
            return root
    raise RuntimeError("attach the dataset screen-translator-pairs (it holds vocab.json)")


def load_jsonl(path, limit=None):
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    return rows[:limit] if limit else rows


GROUPS = ("tatoeba:ja", "tatoeba:en", "syn:ja", "syn:en", "short:ja", "short:en")
MAIN_GROUPS = GROUPS[:4]                # student-1's dev groups: "mean4" compares with it


def group(row):
    """tatoeba:ja, syn:en, short:ja...: where a pair comes from (its id's prefix) and its language."""
    return row["id"].split(":")[0] + ":" + row["src"]


def upsampled(row):
    """Generated lines (syn:) and short texts (short:) count CONFIG["upsample"] times."""
    return row["id"].startswith(("syn:", "short:"))


class Codec:
    """The student's vocabulary and SentencePiece model: text <-> token ids."""

    def __init__(self, d):
        import sentencepiece as spm

        with open(os.path.join(d, "sentencepiece.bpe.model"), "rb") as fh:
            self.sp = spm.SentencePieceProcessor(model_proto=fh.read())
        with open(os.path.join(d, "vocab.json"), encoding="utf-8") as fh:
            self.vocab = json.load(fh)
        self.ids = {t: i for i, t in enumerate(self.vocab)}
        self.lang = {"ja": self.ids["jpn_Jpan"], "en": self.ids["eng_Latn"]}
        self.zh = self.ids["zho_Hant"]
        self.skip = {self.ids[t] for t in LANGS} | {0, 1, 2, 3}
        self.max_len = CONFIG["max_len"]

    def pieces(self, text):
        return self.sp.encode(text, out_type=str)[:self.max_len]

    def source(self, text, src):
        return [self.lang[src]] + [self.ids.get(p, 3) for p in self.pieces(text)] + [2]

    def target(self, text):
        return [self.zh] + [self.ids.get(p, 3) for p in self.pieces(text)] + [2]

    def decode(self, ids):
        return self.sp.decode_pieces([self.vocab[i] for i in ids if i not in self.skip]).strip()


# --- chrF, as compare_phase0.py computes it (all text folded to Simplified first) ------------------
try:
    import opencc
    _t2s = opencc.OpenCC("t2s").convert
except Exception:  # noqa: BLE001 (installed in setup(); the worker imports it again)
    _t2s = None


def chrf(hyps, refs, n=6, beta=2.0):
    fold = _t2s or (lambda s: s)
    match, hyp_tot, ref_tot = [0] * n, [0] * n, [0] * n
    for h, r in zip(hyps, refs):
        h, r = "".join(fold(h).split()), "".join(fold(r).split())
        for k in range(1, n + 1):
            hc = Counter(h[i:i + k] for i in range(len(h) - k + 1))
            rc = Counter(r[i:i + k] for i in range(len(r) - k + 1))
            match[k - 1] += sum((hc & rc).values())
            hyp_tot[k - 1] += sum(hc.values())
            ref_tot[k - 1] += sum(rc.values())
    p = sum(m / t for m, t in zip(match, hyp_tot) if t) / n
    r = sum(m / t for m, t in zip(match, ref_tot) if t) / n
    return round(0.0 if p + r == 0 else 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r), 2)


# --- training-time noise: what OCR and game UIs do to the source text ---------------------------
OCR_EN = [("l", "I"), ("I", "l"), ("O", "0"), ("0", "O"), ("rn", "m"), ("m", "rn"), ("cl", "d"),
          ("'", "’"), ("’", "'"), (",", "."), ("1", "l")]
OCR_JA = [("ー", "一"), ("一", "ー"), ("ロ", "口"), ("口", "ロ"), ("カ", "力"), ("力", "カ"), ("エ", "工"),
          ("ニ", "二"), ("ハ", "八"), ("ト", "卜"), ("へ", "ヘ"), ("ヘ", "へ"), ("ペ", "ぺ"), ("ぺ", "ペ"),
          ("ッ", "ツ"), ("ツ", "ッ"), ("っ", "つ"), ("ゃ", "や"), ("ゅ", "ゆ"), ("ょ", "よ"), ("ャ", "ヤ"),
          ("ュ", "ユ"), ("ョ", "ヨ"), ("！", "!"), ("？", "?"), ("。", "."), ("、", ",")]


def ocr_noise(text, src, rng):
    for _ in range(rng.randint(1, 2)):
        r = rng.random()
        if r < 0.6:
            cand = [(a, b) for a, b in (OCR_JA if src == "ja" else OCR_EN) if a in text]
            if cand:
                a, b = rng.choice(cand)
                at = rng.choice([m.start() for m in re.finditer(re.escape(a), text)])
                text = text[:at] + b + text[at + len(a):]
        elif r < 0.8:
            if src == "ja" and len(text) > 2:
                at = rng.randrange(1, len(text))
                text = text[:at] + " " + text[at:]
            elif src == "en" and " " in text:
                at = rng.choice([m.start() for m in re.finditer(" ", text)])
                text = text[:at] + text[at + 1:]
        else:
            marks = [i for i, c in enumerate(text) if c in "、。，,.!?！？…「」"]
            if marks:
                at = rng.choice(marks)
                text = text[:at] + text[at + 1:]
    return text


def augment(text, src, rng):
    a = CONFIG["aug"]
    r = rng.random()
    if src == "en" and r < a["upper"]:
        return text.upper()
    if src == "en" and r < a["upper"] + a["title"]:
        return " ".join(w[:1].upper() + w[1:] for w in text.split(" "))
    if rng.random() < a["ocr"]:
        return ocr_noise(text, src, rng)
    return None


# --- step 1: build ----------------------------------------------------------------------------------
def setup():
    pins = [f"{k}=={v}" for k, v in CONFIG.get("pin", {}).items()]
    if not LOCAL:
        sh([sys.executable, "-m", "pip", "install", "-q", "ctranslate2", "opencc", "sentencepiece", *pins])
    global _t2s
    import opencc as oc
    _t2s = oc.OpenCC("t2s").convert
    import torch
    import transformers
    import ctranslate2
    result["meta"]["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                                  "ctranslate2": ctranslate2.__version__, "python": sys.version.split()[0]}
    if not LOCAL:
        result["meta"]["gpus"] = sh(["nvidia-smi", "--query-gpu=name,memory.total",
                                     "--format=csv,noheader"]).strip().splitlines()
    log(f"versions {result['meta']['versions']} gpus {result['meta'].get('gpus')}")


def build(d):
    import torch
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(CONFIG["base"])
    if CONFIG.get("tiny"):   # the local test: a small random model with NLLB's tokenizer and shapes
        cfg = AutoConfig.from_pretrained(CONFIG["base"])
        for k, v in dict(d_model=32, encoder_ffn_dim=64, decoder_ffn_dim=64, encoder_layers=2, decoder_layers=4,
                         encoder_attention_heads=2, decoder_attention_heads=2).items():
            setattr(cfg, k, v)
        model = AutoModelForSeq2SeqLM.from_config(cfg)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(CONFIG["base"])
    model = model.float().eval()
    old_v = model.get_input_embeddings().weight.shape[0]
    with open(os.path.join(d, "vocab.json"), encoding="utf-8") as fh:
        vocab = json.load(fh)
    with open(os.path.join(d, "init.json"), encoding="utf-8") as fh:
        init = json.load(fh)
    rows, missing = [], []
    for t in vocab:
        if t in init:
            rows.append([tok.convert_tokens_to_ids(x) for x in init[t]])
        else:
            j = tok.convert_tokens_to_ids(t)
            if j is None or (j == tok.unk_token_id and t != "<unk>"):
                missing.append(t)
            rows.append([j])
    if missing:
        raise RuntimeError(f"{len(missing)} vocabulary pieces are not in NLLB's tokenizer: {missing[:20]}")
    if rows[:4] != [[0], [1], [2], [3]]:
        raise RuntimeError(f"special tokens are not NLLB's ids 0-3: {rows[:4]}")
    emb = model.get_input_embeddings().weight.data
    mean = emb[[r[0] for r in rows if len(r) == 1]].mean(0)
    weight = torch.stack([emb[r].mean(0) if r else mean for r in rows])

    # One parameter for every embedding table and the output layer (NLLB ties them).
    p = torch.nn.Parameter(weight)
    for m in model.modules():
        if isinstance(m, torch.nn.Embedding) and m.weight.shape[0] == old_v:
            m.weight, m.num_embeddings = p, len(vocab)
        elif isinstance(m, torch.nn.Linear) and m.weight.shape[0] == old_v:
            m.weight, m.out_features = p, len(vocab)
    dec = model.model.decoder
    keep = CONFIG["decoder_keep_tiny"] if CONFIG.get("tiny") else CONFIG["decoder_keep"]
    dec.layers = torch.nn.ModuleList([dec.layers[i] for i in keep])
    for new_i, layer in enumerate(dec.layers):      # the KV cache is indexed by layer_idx
        for m in layer.modules():
            if hasattr(m, "layer_idx"):
                m.layer_idx = new_i
    model.config.decoder_layers = len(keep)
    model.config.vocab_size = len(vocab)
    model.config.dropout = CONFIG["dropout"]
    for k in ("forced_bos_token_id", "max_length"):
        if getattr(model.generation_config, k, None) is not None:
            setattr(model.generation_config, k, None)

    # Saved and loaded again (fresh modules: right layer indices), and checked against the model in memory.
    codec = Codec(d)
    src = torch.tensor([codec.source("鍵はキッチンにあるよ。喔", "ja")])
    tgt = torch.tensor([[2] + codec.target("鑰匙在廚房喔")[:-1]])
    with torch.no_grad():
        before = model(input_ids=src, decoder_input_ids=tgt, use_cache=False).logits
    path = os.path.join(TMP, "init")
    model.save_pretrained(path)
    tok.save_pretrained(path)       # the CTranslate2 converter reads the special tokens from it
    model = AutoModelForSeq2SeqLM.from_pretrained(path).float().eval()
    with torch.no_grad():
        after = model(input_ids=src, decoder_input_ids=tgt, use_cache=False).logits
    tied = model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    diff = (before - after).abs().max().item()
    n_params = sum(t.numel() for t in model.parameters())
    result["meta"]["build"] = {"vocab": len(vocab), "decoder_layers": keep, "params_m": round(n_params / 1e6, 1),
                               "reload_max_diff": diff, "tied": tied, "seconds": round(time.time() - t0)}
    log(f"student built: {result['meta']['build']}")
    if not tied or diff > 1e-4:
        raise RuntimeError(f"the saved student differs from the built one (tied={tied}, diff={diff})")
    return path


# --- step 2 and 4: CTranslate2 -----------------------------------------------------------------------
def export_ct2(hf_dir, out_dir, quantization, d):
    import ctranslate2
    import ctranslate2.converters.transformers as ct2t

    with open(os.path.join(d, "vocab.json"), encoding="utf-8") as fh:
        vocab = json.load(fh)
    ct2t.M2M100Loader.get_vocabulary = lambda self, model, tokenizer: list(vocab)
    ctranslate2.converters.TransformersConverter(hf_dir).convert(out_dir, quantization=quantization, force=True)
    shutil.copy(os.path.join(d, "sentencepiece.bpe.model"), os.path.join(out_dir, "sentencepiece.bpe.model"))
    return out_dir


def check_export(path, d):
    """The untrained student in CTranslate2 must give the same scores as in PyTorch."""
    import ctranslate2
    import torch
    from transformers import AutoModelForSeq2SeqLM

    t0 = time.time()
    codec = Codec(d)
    out = export_ct2(path, os.path.join(TMP, "ct2-check"), None, d)
    model = AutoModelForSeq2SeqLM.from_pretrained(path).float().eval()
    tr = ctranslate2.Translator(out, device="cpu")
    pairs = [("鍵はキッチンにあるよ。", "ja", "鑰匙在廚房喔。"), ("Don’t open the door!", "en", "別開門！")]
    diffs = []
    for text, src, zh in pairs:
        s, t = codec.source(text, src), codec.target(zh)
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([s]), decoder_input_ids=torch.tensor([[2] + t[:-1]]),
                           use_cache=False).logits
        hf = torch.log_softmax(logits.float(), -1)[0, torch.arange(len(t)), torch.tensor(t)].sum().item()
        r = tr.score_batch([[codec.vocab[i] for i in s]], [[codec.vocab[i] for i in t[:-1]]])[0]
        diffs.append(abs(hf - sum(r.log_probs)))
    res = tr.translate_batch([[codec.vocab[i] for i in codec.source("こんにちは", "ja")]],
                             target_prefix=[["zho_Hant"]], beam_size=1, max_decoding_length=8)
    result["meta"]["check"] = {"score_diffs": [round(x, 5) for x in diffs], "sample": res[0].hypotheses[0],
                               "seconds": round(time.time() - t0)}
    log(f"export check: {result['meta']['check']}")
    if max(diffs) > 0.05:
        raise RuntimeError(f"CTranslate2 scores differ from PyTorch: {diffs}")


# --- step 3: training (run by torchrun, one process per GPU) -----------------------------------------
def prepare_data(d):
    t0 = time.time()
    codec = Codec(d)
    train = load_jsonl(os.path.join(d, "train.jsonl"), CONFIG.get("max_train"))
    dev = load_jsonl(os.path.join(d, "dev.jsonl"), CONFIG.get("max_dev"))
    data = {"src": [codec.source(r["text"], r["src"]) for r in train],
            "tgt": [codec.target(r["zh"]) for r in train],
            "text": [r["text"] for r in train], "lang": [r["src"] for r in train],
            "syn": [upsampled(r) for r in train], "dev": dev}
    with open(os.path.join(TMP, "data.pkl"), "wb") as fh:
        pickle.dump(data, fh)
    unk = sum(x.count(3) for x in data["src"] + data["tgt"])
    result["meta"]["data"] = {"train": len(train), "dev": len(dev), "unk_tokens": unk,
                              "src_tokens": sum(map(len, data["src"])), "tgt_tokens": sum(map(len, data["tgt"])),
                              "seconds": round(time.time() - t0)}
    log(f"data: {result['meta']['data']}")


def run_training():
    n = int(CONFIG.get("nproc") or len(result["meta"].get("gpus") or [1]))
    script = os.path.join(TMP, "job.py")
    with open(script, "w", encoding="utf-8") as fh:
        fh.write(JOB_SOURCE)  # noqa: F821 (put in front of this file by push_student_job.py)
    env = dict(os.environ, STUDENT_WORKER="1", STUDENT_T0=str(T0), OMP_NUM_THREADS="2")
    if os.name == "nt":
        env["USE_LIBUV"] = "0"      # the local test on Windows: torch's store there has no libuv
    log(f"training on {n} process(es)")
    p = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}",
                        script], env=env)
    hist = os.path.join(TMP, "train.json")
    if os.path.exists(hist):
        with open(hist, encoding="utf-8") as fh:
            result["meta"]["train"] = json.load(fh)
    if p.returncode != 0:
        raise RuntimeError(f"training failed (exit {p.returncode}); see the log above")


def epoch_batches(data, codec, epoch, world):
    """Length-bucketed batches for one epoch (same on every process), with this epoch's noisy sources."""
    rng = random.Random(1000 + epoch)
    n = len(data["src"])
    order = [i for i in range(n) for _ in range(CONFIG["upsample"] if data["syn"][i] else 1)]
    rng.shuffle(order)
    noisy = {}
    for i in set(order):
        t = augment(data["text"][i], data["lang"][i], rng)
        if t is not None:
            noisy[i] = codec.source(t, data["lang"][i])
    src = lambda i: noisy.get(i, data["src"][i])  # noqa: E731
    batches = []
    for k in range(0, len(order), 50000):
        part = sorted(order[k:k + 50000], key=lambda i: (len(src(i)), len(data["tgt"][i])))
        cur, ms, mt = [], 0, 0
        for i in part:
            ns, nt = max(ms, len(src(i))), max(mt, len(data["tgt"][i]))
            if cur and ((len(cur) + 1) * (ns + nt) > CONFIG["max_tokens"] or len(cur) >= CONFIG["max_sents"]):
                batches.append(cur)
                cur, ns, nt = [], len(src(i)), len(data["tgt"][i])
            cur.append(i)
            ms, mt = ns, nt
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    batches = batches[:len(batches) // world * world]
    return batches, noisy


def collate(idx, data, noisy, torch):
    srcs = [noisy.get(i, data["src"][i]) for i in idx]
    tgts = [data["tgt"][i] for i in idx]
    b, s, t = len(idx), max(map(len, srcs)), max(map(len, tgts))
    inp = torch.full((b, s), 1, dtype=torch.long)
    mask = torch.zeros((b, s), dtype=torch.long)
    dec = torch.full((b, t), 1, dtype=torch.long)
    lab = torch.full((b, t), -100, dtype=torch.long)
    for k, (x, y) in enumerate(zip(srcs, tgts)):
        inp[k, :len(x)] = torch.tensor(x)
        mask[k, :len(x)] = 1
        lab[k, :len(y)] = torch.tensor(y)
        dec[k, 0] = 2
        dec[k, 1:len(y)] = torch.tensor(y[:-1])
    return inp, mask, dec, lab


def translate_hf(model, codec, rows, device, torch, batch=64):
    """Greedy translations with the PyTorch model (dev checks during training)."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    out = [""] * len(rows)
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        srcs = [codec.source(rows[i]["text"], rows[i]["src"]) for i in idx]
        s = max(map(len, srcs))
        inp = torch.full((len(idx), s), 1, dtype=torch.long)
        mask = torch.zeros((len(idx), s), dtype=torch.long)
        for j, x in enumerate(srcs):
            inp[j, :len(x)] = torch.tensor(x)
            mask[j, :len(x)] = 1
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            gen = model.generate(input_ids=inp.to(device), attention_mask=mask.to(device), num_beams=1,
                                 do_sample=False, max_new_tokens=min(256, 2 * s + 16), decoder_start_token_id=2,
                                 forced_bos_token_id=codec.zh, pad_token_id=1, eos_token_id=2)
        for j, g in zip(idx, gen.tolist()):
            out[j] = codec.decode(g)
    return out


def dev_scores(rows, outs):
    res = {}
    for g in GROUPS:
        sel = [k for k, r in enumerate(rows) if group(r) == g]
        if sel:
            res[g] = chrf([outs[k] for k in sel], [rows[k]["zh"] for k in sel])
    main = [res[g] for g in MAIN_GROUPS if g in res]
    res["mean"] = round(sum(res.values()) / max(1, len(res)), 2)
    res["mean4"] = round(sum(main) / max(1, len(main)), 2)
    return res


def worker():
    from datetime import timedelta

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import AutoModelForSeq2SeqLM

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    cuda = torch.cuda.is_available() and not LOCAL
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=45))
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    torch.manual_seed(1234 + rank)
    d = data_dir()
    codec = Codec(d)
    with open(os.path.join(TMP, "data.pkl"), "rb") as fh:
        data = pickle.load(fh)
    model = AutoModelForSeq2SeqLM.from_pretrained(os.path.join(TMP, "init")).float().to(device)
    model.train()
    ddp = DDP(model, device_ids=[local] if cuda else None)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": CONFIG["wd"]}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=CONFIG["lr"], betas=(0.9, 0.98), eps=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    deadline = T0 + CONFIG["budget_s"] - CONFIG["reserve_s"]
    first = epoch_batches(data, codec, 0, world)
    per_epoch = len(first[0]) // world
    plan = [CONFIG["epochs"] * per_epoch]
    hist = {"per_epoch_steps": per_epoch, "evals": [], "loss": [], "planned_steps": []}

    def lr_at(step):
        w = CONFIG["warmup"]
        if step < w:
            return CONFIG["lr"] * (step + 1) / w
        f = min(1.0, (step - w) / max(1, plan[0] - w))
        lo = CONFIG["min_lr"]
        return CONFIG["lr"] * (lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * f)))

    def replan(step, sec_per_step, eval_s):
        """Fit the schedule to the time left (all processes take rank 0's numbers)."""
        left = deadline - time.time()
        evals_left = max(1, CONFIG["evals_per_epoch"] * (plan[0] - step) // max(1, per_epoch))
        steps = int(step + max(0, left - evals_left * eval_s) / max(1e-6, sec_per_step))
        t = torch.tensor([min(CONFIG["epochs"] * per_epoch, steps)], device=device)
        dist.broadcast(t, 0)
        plan[0] = max(step + 1, int(t.item()))
        hist["planned_steps"].append({"at": step, "steps": plan[0], "sec_per_step": round(sec_per_step, 3)})
        if rank == 0:
            log(f"plan: {plan[0]} steps ({plan[0] / per_epoch:.2f} epochs), {sec_per_step:.3f} s/step")

    def evaluate(step, epoch):
        t0 = time.time()
        if rank == 0:
            model.eval()
            outs = translate_hf(model, codec, data["dev"], device, torch)
            model.train()
            sc = dev_scores(data["dev"], outs)
            hist["evals"].append({"step": step, "epoch": round(epoch, 2), "chrf": sc, "seconds": round(time.time() - t0)})
            log(f"dev step {step} epoch {epoch:.2f}: {sc}")
            if sc["mean"] > hist.get("best", {}).get("mean", -1):
                hist["best"] = dict(sc, step=step)
                torch.save({k: v.detach().to("cpu", torch.float16) for k, v in model.state_dict().items()},
                           os.path.join(TMP, "best.pt"))
            with open(os.path.join(TMP, "train.json"), "w", encoding="utf-8") as fh:
                json.dump(hist, fh, ensure_ascii=False)
        dist.barrier()
        return time.time() - t0

    step, eval_s, eval_total, t_start, run_loss, run_n = 0, 90.0, 0.0, time.time(), 0.0, 0
    stop = False
    for epoch in range(CONFIG["epochs"]):
        batches, noisy = first if epoch == 0 else epoch_batches(data, codec, epoch, world)
        mine = batches[rank::world]
        marks = {max(1, round(len(mine) * (k + 1) / CONFIG["evals_per_epoch"])) for k in range(CONFIG["evals_per_epoch"])}
        for k, idx in enumerate(mine):
            inp, mask, dec, lab = (x.to(device, non_blocking=True) for x in collate(idx, data, noisy, torch))
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                logits = ddp(input_ids=inp, attention_mask=mask, decoder_input_ids=dec, use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.shape[-1]), lab.view(-1),
                                                     ignore_index=-100, label_smoothing=CONFIG["smoothing"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["clip"])
            scaler.step(opt)
            scaler.update()
            step += 1
            run_loss, run_n = run_loss + loss.item(), run_n + 1
            if step % CONFIG["log_every"] == 0:
                hist["loss"].append({"step": step, "loss": round(run_loss / run_n, 4), "lr": lr_at(step)})
                if rank == 0:
                    log(f"step {step}/{plan[0]} epoch {epoch + (k + 1) / len(mine):.2f} loss {run_loss / run_n:.4f}")
                run_loss, run_n = 0.0, 0
            if step == CONFIG["replan_at"]:
                replan(step, (time.time() - t_start - eval_total) / step, eval_s)
            flag = torch.tensor([1 if time.time() > deadline else 0], device=device)
            if step % 10 == 0:
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                stop = bool(flag.item())
            stop = stop or step >= plan[0]
            if (k + 1) in marks or stop:
                first_eval = eval_total == 0
                spent = evaluate(step, epoch + (k + 1) / len(mine))
                eval_total += spent
                if first_eval:      # now the cost of an evaluation is known: fit the schedule again
                    eval_s = spent
                    if step >= CONFIG["replan_at"] and not stop:
                        replan(step, (time.time() - t_start - eval_total) / step, eval_s)
            if stop:
                break
        if stop:
            break
    hist["steps"], hist["seconds"] = step, round(time.time() - t_start)
    if rank == 0:
        with open(os.path.join(TMP, "train.json"), "w", encoding="utf-8") as fh:
            json.dump(hist, fh, ensure_ascii=False)
        # The best checkpoint, as a model folder for export (and fp16 for later training).
        state = torch.load(os.path.join(TMP, "best.pt"))
        model.load_state_dict({k: v.float() for k, v in state.items()})
        model.cpu().save_pretrained(os.path.join(TMP, "best"))
        model.half().save_pretrained(os.path.join(WORK, "student-hf"))
        log("saved the best checkpoint")
    dist.barrier()
    dist.destroy_process_group()


# --- step 4: test ---------------------------------------------------------------------------------
def test(out_dir, d):
    import ctranslate2

    codec = Codec(d)
    rows = load_jsonl(os.path.join(d, "test.jsonl"), CONFIG.get("max_test"))
    dev = load_jsonl(os.path.join(d, "dev.jsonl"), CONFIG.get("max_dev"))
    threads = min(4, os.cpu_count() or 4)
    tr = ctranslate2.Translator(out_dir, device="cpu", compute_type="int8", inter_threads=1, intra_threads=threads)

    def run(items):
        toks = [[codec.vocab[i] for i in codec.source(r["text"], r["src"])] for r in items]
        t0 = time.time()
        res = tr.translate_batch(toks, target_prefix=[["zho_Hant"]] * len(toks), beam_size=2, max_batch_size=64,
                                 batch_type="examples", max_input_length=256, max_decoding_length=256,
                                 repetition_penalty=1.1)
        dt = time.time() - t0
        return [codec.sp.decode_pieces([t for t in r.hypotheses[0] if t not in LANGS and t != "<unk>"]).strip()
                for r in res], dt

    outs, dt = run(rows)
    rep = {"cpu_threads": threads, "seconds": round(dt, 1), "texts": len(rows)}
    for lang in ("ja", "en"):
        sel = [k for k, r in enumerate(rows) if r["src"] == lang]
        rep[lang] = {"student_vs_human": chrf([outs[k] for k in sel], [rows[k]["ref"] for k in sel]),
                     "teacher_vs_human": chrf([rows[k]["zh"] for k in sel], [rows[k]["ref"] for k in sel]),
                     "student_vs_teacher": chrf([outs[k] for k in sel], [rows[k]["zh"] for k in sel])}
    douts, _ = run(dev)
    rep["dev_vs_teacher"] = dev_scores(dev, douts)
    rng = random.Random(5)
    rep["samples"] = [{"src": r["text"], "teacher": r["zh"], "student": o}
                      for r, o in rng.sample(list(zip(rows, outs)), min(30, len(rows)))]
    rep["dev_samples"] = [{"src": r["text"], "teacher": r["zh"], "student": o}
                          for r, o in rng.sample(list(zip(dev, douts)), min(40, len(dev)))]
    result["test"] = rep
    log(f"test: ja {rep['ja']} en {rep['en']} dev {rep['dev_vs_teacher']} in {rep['seconds']} s")


def main():
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    try:
        setup()
        save()
        d = data_dir()
        path = build(d)
        save()
        check_export(path, d)
        save()
        prepare_data(d)
        save()
        run_training()
        save()
        out = export_ct2(os.path.join(TMP, "best"), os.path.join(WORK, "student-ct2"), "int8", d)
        shutil.copy(os.path.join(d, "vocab.json"), os.path.join(out, "vocab.json"))
        # Lets the app offer the folder when it is put in its models folder (models.local_models).
        with open(os.path.join(out, "screen_translator_model.json"), "w", encoding="utf-8") as fh:
            json.dump({"label": f"蒸餾模型 {CONFIG.get('name', 'student')}（實驗，英日→中文）", "zh_code": "zho_Hant",
                       "sources": ["auto", "en", "ja"], "targets": ["zh-TW", "zh-CN"]}, fh, ensure_ascii=False)
        result["meta"]["export_mb"] = round(sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)) / 1e6, 1)
        save()
        test(out, d)
        result["meta"]["ok"] = True
    except Exception as e:  # noqa: BLE001
        result["meta"]["ok"] = False
        result["meta"]["error"] = f"{e}\n{traceback.format_exc()[-3000:]}"
        log(f"FAILED: {e}")
    finally:
        result["meta"]["total_s"] = round(time.time() - T0)
        save()
        log("done")


if os.environ.get("STUDENT_WORKER") == "1":
    worker()
else:
    main()
