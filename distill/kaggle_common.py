"""Helpers shared by the Kaggle data jobs: llama-server setup and the chat call.

push_data_job.py puts this file in front of kaggle_data.py to make one job script, because a
Kaggle script notebook is a single file. Every job writes /kaggle/working/result.json (the `result`
dict below), also when a step fails part-way.
"""
import base64
import gzip
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

WORK = "/kaggle/working"
RESULT = os.path.join(WORK, "result.json")
T0 = time.time()
result = {"meta": {}}
_save_lock = threading.Lock()


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def save():
    with _save_lock:
        tmp = RESULT + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False)
        os.replace(tmp, RESULT)


def sh(cmd):
    log("$ " + (cmd if isinstance(cmd, str) else " ".join(cmd)))
    p = subprocess.run(cmd, shell=isinstance(cmd, str), text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        log(f"exit {p.returncode}, output tail:\n{p.stdout[-6000:]}")
        raise RuntimeError(f"command failed ({p.returncode}): {p.stdout[-2000:]}")
    return p.stdout


def info():
    m = result["meta"]
    try:
        m["gpus"] = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader").strip().splitlines()
    except Exception:  # noqa: BLE001
        m["gpus"] = []
    m["cpus"] = os.cpu_count()
    with open("/proc/meminfo") as fh:
        m["ram_gb"] = round(int(fh.readline().split()[1]) / 1e6, 1)
    log(f"machine: {m}")
    if not m["gpus"]:
        raise RuntimeError("no GPU: enable the T4 accelerator for this notebook")


def find_input(name):
    """Path of a file attached as notebook input (datasets and other notebooks' outputs)."""
    for root, _, files in os.walk("/kaggle/input"):
        if name in files:
            return os.path.join(root, name)
    return None


def find_inputs(pattern):
    rx = re.compile(pattern)
    return sorted(os.path.join(r, f) for r, _, fs in os.walk("/kaggle/input") for f in fs if rx.fullmatch(f))


def prebuilt():
    """llama-server built by the phase-0 notebook (CUDA sm75), attached as an input."""
    src = find_input("llama-server")
    if not src:
        raise RuntimeError("attach the notebook screen-translator-teacher-phase0 (it holds bin/llama-server)")
    exe = "/tmp/bin/llama-server"
    os.makedirs("/tmp/bin", exist_ok=True)
    shutil.copy(src, exe)
    os.chmod(exe, 0o755)
    p = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError("prebuilt llama-server does not run: " + (p.stdout + p.stderr)[-500:])
    result["meta"]["llama_version"] = (p.stdout + p.stderr).strip()[-200:]
    help_text = subprocess.run([exe, "--help"], text=True, capture_output=True).stdout
    return exe, help_text


def download(t):
    """Fetch the model's GGUF files into /tmp; returns the first file."""
    sh([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub", "hf_xet"])
    from huggingface_hub import snapshot_download

    local = os.path.join("/tmp/model", t["name"])
    t0 = time.time()
    snapshot_download(repo_id=t["repo"], allow_patterns=[t["pattern"]], local_dir=local)
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(local) for f in fs if f.endswith(".gguf"))
    if not files:
        raise RuntimeError(f"no GGUF matched {t['pattern']} in {t['repo']}")
    result["meta"]["download_s"] = round(time.time() - t0)
    log(f"downloaded {[os.path.basename(f) for f in files]} in {result['meta']['download_s']} s")
    return files[0]


def known(flags, help_text):
    """Keep only [flag, value] pairs this llama-server build accepts."""
    alias = {"-ot": "--override-tensor"}
    out = []
    for flag, val in flags:
        if flag in help_text or alias.get(flag, flag) in help_text:
            out += [flag] + ([val] if val is not None else [])
    return out


def start_server(exe, model, help_text, t):
    slots = t["slots"]
    args = [exe, "--model", model, "-ngl", "999", "-c", str(t["ctx_per_slot"] * slots), "-np", str(slots),
            "--host", "127.0.0.1", "--port", "8080", "-t", str(os.cpu_count() or 4)]
    args += known([["--no-webui", None], ["--reasoning", "off"], ["--cache-ram", "0"]] + t["flags"], help_text)
    result["meta"]["server_args"] = args[1:]
    logp = f"{WORK}/server.log"
    log("start " + " ".join(args[1:]))
    proc = subprocess.Popen(args, stdout=open(logp, "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 1800:
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited: " + open(logp, errors="replace").read()[-3000:])
        try:
            with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as r:
                if r.status == 200:
                    result["meta"]["load_s"] = round(time.time() - t0)
                    log(f"server ready after {result['meta']['load_s']} s")
                    return proc
        except Exception:  # noqa: BLE001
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


def chat(messages, max_tokens, response_format=None, temperature=0.0, top_p=1.0, seed=None):
    body = {"messages": messages, "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}
    if seed is not None:
        body["seed"] = seed
    if response_format:
        body["response_format"] = response_format
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    u = d.get("usage", {})
    return ((d["choices"][0]["message"].get("content") or "").strip(), u.get("prompt_tokens") or 0,
            u.get("completion_tokens") or 0)


def json_array(n_min, n_max):
    schema = {"type": "array", "items": {"type": "string"}, "minItems": n_min, "maxItems": n_max}
    return {"type": "json_schema", "json_schema": {"name": "texts", "schema": schema}}


def run_streaming(chunks, worker, slots, deadline, on_done):
    """Run worker(chunk) for the chunks in order, at most 2*slots at a time, and stop submitting at
    the deadline. Chunks that were started always finish, so the finished ones are a prefix of
    `chunks`. on_done(index, chunk, output) is called as each finishes. Returns how many ran."""
    pending = {}
    submitted = 0
    with ThreadPoolExecutor(slots) as pool:
        it = iter(enumerate(chunks))
        while True:
            while len(pending) < 2 * slots and time.time() < deadline:
                nxt = next(it, None)
                if nxt is None:
                    break
                i, c = nxt
                pending[pool.submit(worker, c)] = (i, c)
                submitted += 1
            if not pending:
                break
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for f in done:
                i, c = pending.pop(f)
                try:
                    out = f.result()
                except Exception as e:  # noqa: BLE001
                    out = e
                on_done(i, c, out)
    return submitted
