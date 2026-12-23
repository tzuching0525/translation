"""Kaggle job (2x T4): translate with teacher LLMs through llama.cpp.

Phase 0: translate the evaluation set and measure throughput on the speed set, to see whether a
teacher is clearly better than NLLB and how much training data the free GPU quota can produce.

Steps: get llama-server (a binary built by an earlier run, attached as a notebook input, or build
llama.cpp for CUDA sm75), then for each teacher: download the GGUF -> try a few server settings on
a sample and keep the fastest -> translate the evaluation set one text per request and 8 per
request -> speed test with 8 per request.
Everything is written to /kaggle/working/result.json, also when a step fails part-way.
The input data is embedded by push_kaggle.py (DATA_B64 below).
"""
import base64
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DATA_B64 = ""   # filled in by push_kaggle.py: gzip(json({"eval": [...], "speed": [...], "config": {...}}))

WORK = "/kaggle/working"
RESULT = os.path.join(WORK, "result.json")
T0 = time.time()
result = {"meta": {}, "teachers": {}}
cur = {"meta": {}, "sweep": []}     # the teacher being run (an entry of result["teachers"])
BATCH = 8           # texts per request in batched mode

SYSTEM = (
    "You are a professional translator for games, manga and app interfaces. "
    "Translate the text the user sends into Traditional Chinese as used in Taiwan "
    "(台灣繁體中文, with Taiwanese wording). The text was read from the screen by OCR, so it may be "
    "a fragment or contain small recognition errors; translate what it most likely means. "
    "Keep the tone: casual speech stays casual, a short label stays a short label. "
    "Keep names, numbers and symbols. Translate every word: leave no English or Japanese words in the "
    "translation, except names, abbreviations such as HP or PDF, and product names. "
    "Even a very short text, a sound or a line of only punctuation is translated as it is "
    "(for example \"...but?\" becomes \"……但是？\"). "
    "Output only the translation, with no notes, quotes, markdown or explanations."
)
SYSTEM_BATCH = SYSTEM + (
    " The user sends several numbered texts that are unrelated to each other. Translate each one on its "
    "own and answer with a JSON array of strings: the translations, in the same order, one per text."
)


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def save():
    with open(RESULT, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False)


def sh(cmd, **kw):
    log("$ " + (cmd if isinstance(cmd, str) else " ".join(cmd)))
    p = subprocess.run(cmd, shell=isinstance(cmd, str), text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
    if p.returncode != 0:
        log(f"exit {p.returncode}, output tail:\n{p.stdout[-6000:]}")
        raise RuntimeError(f"command failed ({p.returncode}): {p.stdout[-2000:]}")
    return p.stdout


def info():
    m = result["meta"]
    try:
        m["gpus"] = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader").strip().splitlines()
    except Exception:
        m["gpus"] = []
    m["cpus"] = os.cpu_count()
    m["disk"] = {d: round(shutil.disk_usage(d).free / 1e9, 1) for d in ("/kaggle/working", "/tmp", "/root")
                 if os.path.isdir(d)}
    with open("/proc/meminfo") as fh:
        m["ram_gb"] = round(int(fh.readline().split()[1]) / 1e6, 1)
    log(f"machine: {m}")
    return m


def cmake_after_upgrade():
    """Path of the pip-installed CMake (newer than the system one)."""
    out = sh([sys.executable, "-c", "import cmake, os; print(os.path.join(cmake.CMAKE_BIN_DIR, 'cmake'))"])
    return out.strip().splitlines()[-1]


def find_libcuda():
    for p in ("/usr/local/cuda/lib64/stubs/libcuda.so", "/usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so",
              "/usr/lib/x86_64-linux-gnu/libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"):
        if os.path.exists(p):
            return p
    found = sh("find /usr /opt -name 'libcuda.so*' 2>/dev/null | head -5").split()
    log(f"libcuda candidates: {found}")
    return found[0] if found else None


def prebuilt():
    """llama-server from an earlier run's output, attached as a notebook input (saves ~40 min of build)."""
    for root, _, files in os.walk("/kaggle/input"):
        if "llama-server" in files:
            src = os.path.join(root, "llama-server")
            exe = "/tmp/bin/llama-server"
            os.makedirs("/tmp/bin", exist_ok=True)
            shutil.copy(src, exe)
            os.chmod(exe, 0o755)
            p = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=120)
            if p.returncode == 0:
                result["meta"]["prebuilt"] = src
                result["meta"]["llama_version"] = (p.stdout + p.stderr).strip()[-300:]
                log(f"using prebuilt {src}: {result['meta']['llama_version']}")
                return exe
            log(f"prebuilt {src} does not run: {(p.stdout + p.stderr)[-500:]}")
    return None


def build_llama():
    src = "/tmp/llama.cpp"
    if not shutil.which("cmake"):
        sh([sys.executable, "-m", "pip", "install", "-q", "cmake"])
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else None)
    m = result["meta"]
    m["cmake"] = sh(["cmake", "--version"]).splitlines()[0]
    m["nvcc"] = sh([nvcc, "--version"]).strip().splitlines()[-1] if nvcc else None
    m["cuda_dirs"] = sh("ls -d /usr/local/cuda* 2>/dev/null; ls /usr/local/cuda/lib64 2>/dev/null | grep -E 'cublas|cudart' | head").split()
    log(f"cmake {m['cmake']} | nvcc {m['nvcc']} | {m['cuda_dirs']}")
    sh(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", src])
    m["llama_commit"] = sh(["git", "-C", src, "rev-parse", "HEAD"]).strip()
    args = ["cmake", src, "-B", f"{src}/build", "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75",
            "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"]
    if nvcc:
        args.append(f"-DCMAKE_CUDA_COMPILER={nvcc}")
    # CMake 3.31 does not find the CUDA 13 driver library on its own ("CUDA::cuda_driver ... not found").
    libcuda = find_libcuda()
    m["libcuda"] = libcuda
    if libcuda:
        args.append(f"-DCUDA_cuda_driver_LIBRARY={libcuda}")
    try:
        sh(args)
    except RuntimeError:
        # Keep CMake's own error log in the result, then try once more with a newer CMake.
        for f in ("CMakeFiles/CMakeConfigureLog.yaml", "CMakeFiles/CMakeError.log"):
            p = f"{src}/build/{f}"
            if os.path.exists(p):
                m["cmake_log_tail"] = open(p, errors="replace").read()[-6000:]
        save()
        sh([sys.executable, "-m", "pip", "install", "-q", "-U", "cmake>=4.1"])
        shutil.rmtree(f"{src}/build", ignore_errors=True)
        args[0] = cmake_after_upgrade()
        log(f"retrying with {sh([args[0], '--version']).splitlines()[0]}")
        sh(args)
    t = time.time()
    sh([args[0], "--build", f"{src}/build", "--config", "Release", "-j", str(os.cpu_count() or 4),
        "--target", "llama-server"])
    result["meta"]["build_s"] = round(time.time() - t)
    exe = f"{src}/build/bin/llama-server"
    os.makedirs(f"{WORK}/bin", exist_ok=True)
    shutil.copy2(exe, f"{WORK}/bin/llama-server")      # kept as job output, for later runs
    return exe


def download(t):
    """Fetch the teacher's GGUF into its own folder on the biggest disk; returns the first file."""
    sh([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub", "hf_xet"])
    from huggingface_hub import snapshot_download

    disks = sorted(((shutil.disk_usage(d).free / 1e9, d) for d in ("/tmp", "/root") if os.path.isdir(d)),
                   reverse=True)
    free, base = disks[0]
    if free < t["need_gb"]:
        raise RuntimeError(f"not enough disk: {free:.0f} GB free, {t['need_gb']} GB needed")
    local = os.path.join(base, "model", t["name"])
    t0 = time.time()
    snapshot_download(repo_id=t["repo"], allow_patterns=[t["pattern"]], local_dir=local)
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(local) for f in fs if f.endswith(".gguf"))
    if not files:
        raise RuntimeError(f"no GGUF matched {t['pattern']} in {t['repo']}")
    tm = cur["meta"]
    tm["download_s"] = round(time.time() - t0)
    tm["model_files"] = {os.path.basename(f): round(os.path.getsize(f) / 1e9, 2) for f in files}
    log(f"downloaded {tm['model_files']}")
    return files[0]


def server_help(exe):
    """llama-server --help; the lines about caching, threads and batching are kept in the result."""
    text = subprocess.run([exe, "--help"], text=True, capture_output=True).stdout
    keys = r"cache|checkpoint|unified|thread|batch|parallel|lazy|load-mode|reasoning|swa|override-tensor|flash|-lv"
    result["meta"]["help_lines"] = [ln.strip() for ln in text.splitlines() if re.search(keys, ln)][:80]
    return text


def known(flags, help_text):
    """Keep only [flag, value] pairs this llama-server build accepts."""
    alias = {"-ot": "--override-tensor", "-lv": "--verbosity"}
    out = []
    for flag, val in flags:
        if flag in help_text or alias.get(flag, flag) in help_text:
            out += [flag, val]
    return out


def configs(help_text, kind):
    """Server settings to try: (name, parallel slots, extra flags), only with flags this build knows.

    Qwen4 is a hybrid (linear-attention) model: after each request llama.cpp copies the slot's ~190 MB
    state into its RAM prompt cache, and 32 parallel requests ran no faster than one, so several
    settings are tried. For a plain transformer only the number of parallel requests is varied.
    """
    nocache = known([["--cache-ram", "0"]], help_text)
    if kind == "slots":
        return [("s32", 32, nocache), ("s64", 64, nocache)]
    out = [("s32", 32, [])]
    if nocache:
        out.append(("s32_nocache", 32, nocache))
        if "--ctx-checkpoints" in help_text:
            out.append(("s32_nocache_nockpt", 32, nocache + ["--ctx-checkpoints", "0"]))
    if "--kv-unified" in help_text:
        out.append(("s32_unified", 32, nocache + ["--kv-unified"]))
    out += [("s8", 8, nocache), ("s64", 64, nocache)]
    return out


def start_server(exe, model, help_text, t, name, slots, extra):
    args = [exe, "--model", model, "-ngl", "999", "-c", str(t["ctx_per_slot"] * slots), "-np", str(slots),
            "--host", "127.0.0.1", "--port", "8080", "-t", str(os.cpu_count() or 4)]
    args += known([["--no-webui", None], ["--reasoning", "off"]] + t["flags"], help_text) + extra
    args = [a for a in args if a is not None]
    os.makedirs(f"{WORK}/logs", exist_ok=True)
    logp = f"{WORK}/logs/{t['name']}_{name}.log"
    log(f"start {t['name']} {name}: {' '.join(args[1:])}")
    proc = subprocess.Popen(args, stdout=open(logp, "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 1800:
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited: " + open(logp, errors="replace").read()[-3000:])
        try:
            with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as r:
                if r.status == 200:
                    log(f"{name}: server ready after {time.time() - t0:.0f} s")
                    return proc, logp, round(time.time() - t0)
        except Exception:
            pass
        time.sleep(5)
    proc.kill()
    raise RuntimeError("llama-server did not become ready in 30 min")


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(30)
    time.sleep(3)


def log_stats(logp):
    """Prompt tokens really computed (after cache reuse) and generated tokens, from the server log."""
    text = open(logp, errors="replace").read()
    pe = re.findall(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", text)
    ev = re.findall(r"\|\s+eval time =\s*([\d.]+) ms /\s*(\d+) tokens", text)
    gen = sum(int(n) for _, n in ev)
    return {"requests": len(ev), "prompt_tokens_computed": sum(int(n) for _, n in pe), "generated_tokens": gen,
            "avg_ms_per_generated_token": round(sum(float(ms) for ms, _ in ev) / max(1, gen), 1)}


def probe(exe, model, help_text, t):
    """Start once with a verbose log, to see where the layers and buffers went (GPU or CPU)."""
    flags = known([["-lv", "4"]], help_text)
    if not flags:
        return
    proc, logp, _ = start_server(exe, model, help_text, t, "probe", 4, flags)
    try:
        translate("Hello")
    finally:
        stop_server(proc)
    keys = r"offload|buffer|split|CUDA|CPU|device|fallback|not supported|unsupported|warn"
    lines = [ln for ln in open(logp, errors="replace").read().splitlines() if re.search(keys, ln, re.I)]
    cur["meta"]["probe"] = lines[:150]


def chat(messages, max_tokens, response_format=None):
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}
    if response_format:
        body["response_format"] = response_format
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    msg = d["choices"][0]["message"]
    u = d.get("usage", {})
    return ((msg.get("content") or "").strip(), bool(msg.get("reasoning_content")), round(time.time() - t0, 2),
            u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0)


def translate(text):
    out, thinking, secs, ptok, ctok = chat([{"role": "system", "content": SYSTEM},
                                           {"role": "user", "content": text}], 512)
    return {"out": out, "thinking": thinking, "secs": secs, "ptok": ptok, "ctok": ctok}


def translate_batch(texts):
    """Several texts in one request; the answer is forced to a JSON array of exactly len(texts) strings."""
    n = len(texts)
    user = "\n".join(f"{i + 1}. {' '.join(t.split())}" for i, t in enumerate(texts))
    schema = {"type": "array", "items": {"type": "string"}, "minItems": n, "maxItems": n}
    out, thinking, secs, ptok, ctok = chat(
        [{"role": "system", "content": SYSTEM_BATCH}, {"role": "user", "content": user}], 100 * n,
        {"type": "json_schema", "json_schema": {"name": "translations", "schema": schema}})
    try:
        arr = json.loads(out)
        ok = isinstance(arr, list) and len(arr) == n and all(isinstance(s, str) for s in arr)
    except ValueError:
        ok = False
    if not ok:                                  # fall back to one request per text
        return [dict(translate(t), fallback=True, bad_batch=out[:300]) for t in texts]
    return [{"out": s.strip(), "thinking": thinking, "secs": secs, "ptok": ptok / n, "ctok": ctok / n}
            for s in arr]


def guarded(fn, arg):
    try:
        return fn(arg)
    except Exception as e:  # noqa: BLE001
        err = {"out": None, "error": str(e)[:300]}
        return [err] * len(arg) if isinstance(arg, list) else err


def run_all(items, workers):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda x: guarded(translate, x["text"]), items))


def run_batched(items, workers):
    chunks = [[x["text"] for x in items[i:i + BATCH]] for i in range(0, len(items), BATCH)]
    with ThreadPoolExecutor(workers) as pool:
        return [o for outs in pool.map(lambda c: guarded(translate_batch, c), chunks) for o in outs]


def measure(fn, items, workers):
    t0 = time.time()
    outs = fn(items, workers)
    wall = time.time() - t0
    ctok = sum(o.get("ctok") or 0 for o in outs)
    return outs, {"n": len(outs), "wall_s": round(wall, 1), "completion_tokens": round(ctok),
                  "tok_per_s": round(ctok / wall, 1), "sent_per_s": round(len(outs) / wall, 2),
                  "errors": sum(o.get("out") is None for o in outs),
                  "fallbacks": sum(bool(o.get("fallback")) for o in outs)}


def sweep(exe, model, help_text, t, sample):
    best = None
    t_end = time.time() + t["sweep_budget_s"]
    for name, slots, extra in configs(help_text, t["sweep"]):
        if time.time() > t_end:
            log("sweep: time budget used up")
            break
        entry = {"name": name, "slots": slots, "extra": extra}
        cur["sweep"].append(entry)
        try:
            proc, logp, entry["load_s"] = start_server(exe, model, help_text, t, name, slots, extra)
        except Exception as e:  # noqa: BLE001
            entry["error"] = str(e)[-1500:]
            log(f"{name} failed to start: {entry['error'][-300:]}")
            save()
            continue
        try:
            translate("Hello")                   # warm-up
            _, st = measure(run_all, sample, slots)
            entry.update(st)
            entry["log"] = log_stats(logp)
            log(f"{name}: {st} {entry['log']}")
        except Exception:  # noqa: BLE001
            entry["error"] = traceback.format_exc()[-1500:]
        finally:
            stop_server(proc)
        save()
        if "error" not in entry and entry["errors"] == 0 and (best is None or entry["sent_per_s"] > best["sent_per_s"]):
            best = entry
    if best is None:
        raise RuntimeError("no server setting worked")
    return best


def run_teacher(exe, help_text, t, data):
    model = download(t)
    save()
    if t.get("probe"):
        try:
            probe(exe, model, help_text, t)
        except Exception:  # noqa: BLE001
            cur["meta"]["probe_error"] = traceback.format_exc()[-1500:]
        save()
    best = sweep(exe, model, help_text, t, data["speed"][::5])
    cur["meta"]["best"] = best["name"]
    log(f"{t['name']} best setting: {best['name']} ({best['sent_per_s']} texts/s)")
    proc, logp, _ = start_server(exe, model, help_text, t, "final", best["slots"], best["extra"])
    try:
        translate("Hello")
        for key, fn in (("eval", run_all), ("eval_batched", run_batched)):
            outs, st = measure(fn, data["eval"], best["slots"])
            cur[key] = [dict(id=x["id"], **o) for x, o in zip(data["eval"], outs)]
            cur["meta"][key + "_stats"] = st
            log(f"{key}: {st}")
            save()
        outs, st = measure(run_batched, data["speed"], best["slots"])
        st["outputs"] = [dict(src=x["src"], text=x["text"], **o) for x, o in zip(data["speed"], outs)]
        cur["speed_batched"] = st
        log(f"speed batched: {({k: v for k, v in st.items() if k != 'outputs'})}")
        save()
    finally:
        stop_server(proc)
        cur["meta"]["final_log"] = log_stats(logp)
        cur["meta"]["server_log_tail"] = open(logp, errors="replace").read()[-3000:]


def main():
    global cur
    data = json.loads(gzip.decompress(base64.b64decode(DATA_B64)))
    result["meta"]["config"] = data["config"]
    m = info()
    if not m["gpus"]:
        raise RuntimeError("no GPU: enable the T4 accelerator (and phone verification) for this notebook")
    exe = prebuilt() or build_llama()
    save()
    help_text = server_help(exe)
    for t in data["config"]["teachers"]:
        cur = result["teachers"].setdefault(t["name"], {"meta": {}, "sweep": [], "eval": [], "eval_batched": []})
        try:
            run_teacher(exe, help_text, t, data)
            cur["meta"]["ok"] = True
        except Exception:  # noqa: BLE001
            cur["meta"]["ok"] = False
            cur["meta"]["error"] = traceback.format_exc()[-3000:]
            log(f"{t['name']} failed: {cur['meta']['error'][-600:]}")
        save()


if __name__ == "__main__":
    try:
        main()
        result["meta"]["ok"] = True
    except Exception:
        result["meta"]["ok"] = False
        result["meta"]["error"] = traceback.format_exc()[-4000:]
        log(result["meta"]["error"])
    result["meta"]["total_s"] = round(time.time() - T0)
    save()
    log("done")
