"""Prepare a private Kaggle script job: the job script with its input data embedded, plus metadata.

Usage: python -I push_kaggle.py WORK SLUG [SOURCE_NOTEBOOK ...]
  Reads WORK/phase0/{eval_set,speed_set}.json, writes WORK/kaggle/SLUG/, then run:
  kaggle kernels push -p WORK/kaggle/SLUG --accelerator NvidiaTeslaT4
  SOURCE_NOTEBOOK (e.g. screen-translator-teacher-phase0) attaches that notebook's output as an
  input, so the job can reuse the llama-server binary it built instead of building it again.
"""
import base64
import gzip
import json
import sys
from pathlib import Path

USER = "tzuching0525"
# flags: [flag, value] pairs for llama-server, used only when the build knows the flag.
# sweep: "full" tries cache/slot settings (for Qwen4's hybrid attention), "slots" only 32 vs 64 slots.
TEACHERS = [
    {"name": "Qwen4-35B-A3B", "repo": "unsloth/Qwen4-35B-A3B-GGUF", "pattern": "UD-IQ4_XS/*", "need_gb": 34,
     "ctx_per_slot": 2048, "sweep": "full", "sweep_budget_s": 2700, "probe": True,
     "flags": [["--load-mode", "mmap"], ["--lazy-mode", "on"], ["-ot", "per_layer_token_embd=CPU"]]},
    {"name": "Qwen3-30B-A3B-2507", "repo": "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
     "pattern": "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", "need_gb": 20,
     "ctx_per_slot": 1536, "sweep": "slots", "sweep_budget_s": 1200, "flags": []},
]

work, slug, sources = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
data = {"eval": json.loads((work / "phase0" / "eval_set.json").read_text(encoding="utf-8")),
        "speed": json.loads((work / "phase0" / "speed_set.json").read_text(encoding="utf-8")),
        "config": {"teachers": TEACHERS}}
blob = base64.b64encode(gzip.compress(json.dumps(data, ensure_ascii=False).encode("utf-8"))).decode()
src = (Path(__file__).parent / "kaggle_teacher.py").read_text(encoding="utf-8")
assert src.count('DATA_B64 = ""') == 1
out = work / "kaggle" / slug
out.mkdir(parents=True, exist_ok=True)
(out / "job.py").write_text(src.replace('DATA_B64 = ""', f'DATA_B64 = "{blob}"', 1), encoding="utf-8")
meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": "job.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "model_sources": [],
        "kernel_sources": [f"{USER}/{s}" for s in sources]}
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print(f"{out}: job.py {len(blob) // 1024} KB of data, {len(data['eval'])} eval + {len(data['speed'])} speed texts,"
      f" teachers {[t['name'] for t in TEACHERS]}, sources {meta['kernel_sources']}")
