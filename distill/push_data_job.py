"""Prepare a private Kaggle job for phase-1 data: kaggle_common.py + kaggle_data.py with CONFIG.

Usage:
  python -I push_data_job.py WORK SLUG generate [--budget-h H]
  python -I push_data_job.py WORK SLUG translate --input FILE:START[:COUNT] ... [--budget-h H]
                             [--batch-sizes 8,12,16] [--source-notebook SLUG ...]
Writes WORK/kaggle/SLUG/{job.py,kernel-metadata.json}; then run
  kaggle kernels push -p WORK/kaggle/SLUG --accelerator NvidiaTeslaT4 -t SECONDS
(the printed command has the right timeout). Inputs are found by file name under /kaggle/input:
tatoeba.jsonl comes from the private dataset screen-translator-sources, synthetic.jsonl from the
output of a generate notebook given with --source-notebook.
"""
import argparse
import json
from pathlib import Path

USER = "tzuching0525"
BINARY_NOTEBOOK = "screen-translator-teacher-phase0"      # its output holds bin/llama-server
QWEN4 = {"name": "Qwen4-35B-A3B", "repo": "unsloth/Qwen4-35B-A3B-GGUF", "pattern": "UD-IQ4_XS/*",
         "slots": 64, "ctx_per_slot": 2048,
         "flags": [["--load-mode", "mmap"], ["--lazy-mode", "on"], ["-ot", "per_layer_token_embd=CPU"]]}
QWEN3 = {"name": "Qwen3-30B-A3B-2507", "repo": "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
         "pattern": "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", "slots": 32, "ctx_per_slot": 1536, "flags": []}

ap = argparse.ArgumentParser()
ap.add_argument("work")
ap.add_argument("slug")
ap.add_argument("mode", choices=["generate", "translate"])
ap.add_argument("--input", action="append", default=[])
ap.add_argument("--budget-h", type=float, default=None)
ap.add_argument("--batch-sizes", default="8,12,16")
ap.add_argument("--source-notebook", action="append", default=[])
a = ap.parse_args()

if a.mode == "generate":
    budget = a.budget_h or 2.0
    config = {"mode": "generate", "model": QWEN3, "target": {"ja": 60000, "en": 40000},
              "mix": {"ja": {"manga": 0.45, "game": 0.35, "app": 0.20},
                      "en": {"manga": 0.25, "game": 0.35, "app": 0.40}},
              "lines_per_request": 20, "seed": 1}
else:
    budget = a.budget_h or 5.5
    inputs = []
    for spec in a.input:
        f, start, *count = spec.split(":")
        inputs.append({"file": f, "start": int(start), "count": int(count[0]) if count else None})
    if not inputs:
        ap.error("translate needs --input")
    config = {"mode": "translate", "model": QWEN4, "inputs": inputs,
              "batch_sizes": [int(x) for x in a.batch_sizes.split(",")], "test_items": 2500}
config["budget_s"] = int(budget * 3600)

here = Path(__file__).parent
common = (here / "kaggle_common.py").read_text(encoding="utf-8")
job = (here / "kaggle_data.py").read_text(encoding="utf-8")
assert job.count("CONFIG = {}") == 1
job = job.replace("CONFIG = {}", "CONFIG = json.loads(" + repr(json.dumps(config, ensure_ascii=False)) + ")", 1)
out = Path(a.work) / "kaggle" / a.slug
out.mkdir(parents=True, exist_ok=True)
(out / "job.py").write_text(common + "\n\n# ---- job ----\n" + job, encoding="utf-8")
meta = {"id": f"{USER}/{a.slug}", "title": a.slug, "code_file": "job.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{USER}/screen-translator-sources"] if a.mode == "translate" else [],
        "competition_sources": [], "model_sources": [],
        "kernel_sources": [f"{USER}/{s}" for s in [BINARY_NOTEBOOK] + a.source_notebook]}
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
timeout = int(budget * 3600) + 1800
print(f"{out}: {a.mode}, budget {budget} h, sources {meta['dataset_sources'] + meta['kernel_sources']}")
print(f"kaggle kernels push -p \"{out}\" --accelerator NvidiaTeslaT4 -t {timeout}")
