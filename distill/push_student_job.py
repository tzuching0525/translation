"""Package the phase-2 Kaggle job (student training), or run it locally as a test.

Usage:
  python -I push_student_job.py WORK SLUG [--budget-h H] [--epochs N]
      writes WORK/kaggle/SLUG/{job.py, kernel-metadata.json} (private, T4, internet on, the dataset
      screen-translator-pairs attached) and prints the push command
  python -I push_student_job.py WORK --local
      writes WORK/phase2/local-test/job.py: the same job with a tiny random model, a few hundred pairs
      and two CPU processes, to run with a Python that has torch, transformers and ctranslate2

job.py is CONFIG + kaggle_student.py, with its own source as JOB_SOURCE (torchrun starts it again,
once per GPU).
"""
import argparse
import base64
import json
from pathlib import Path

HERE = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("work")
ap.add_argument("slug", nargs="?")
ap.add_argument("--budget-h", type=float, default=4.0)
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--local", action="store_true")
ap.add_argument("--pin-transformers", default=None, help="transformers version to install on Kaggle")
a = ap.parse_args()
work = Path(a.work)

config = {
    "base": "facebook/nllb-200-distilled-600M",
    "decoder_keep": [0, 6, 11],           # NLLB's decoder layers the student keeps
    "decoder_keep_tiny": [0, 3],
    "budget_s": int(a.budget_h * 3600),
    "reserve_s": 1500,                    # for export and the test after training
    "epochs": a.epochs,
    "lr": 2e-4, "warmup": 600, "min_lr": 0.05, "wd": 0.01, "clip": 1.0,
    "smoothing": 0.1, "dropout": 0.1,
    "max_tokens": 7000, "max_sents": 256, "max_len": 200,
    "upsample": 2,                        # generated manga/game/app lines and short texts count twice
    "aug": {"upper": 0.04, "title": 0.02, "ocr": 0.04},
    "evals_per_epoch": 2, "log_every": 100, "replan_at": 200,
}
if a.pin_transformers:
    config["pin"] = {"transformers": a.pin_transformers}
config["name"] = (a.slug or "local-test").removeprefix("screen-translator-")   # the app shows it
if a.local:
    out = work / "phase2" / "local-test"
    config.update(local=True, tiny=True, work=str(out / "working"), tmp=str(out / "tmp"),
                  data_dir=str(work / "phase2" / "data"), max_train=600, max_dev=40, max_test=40,
                  nproc=2, epochs=2, budget_s=1800, reserve_s=60, warmup=10, log_every=5, replan_at=8,
                  max_tokens=1500)
else:
    if not a.slug:
        ap.error("SLUG is needed unless --local")
    out = work / "kaggle" / a.slug
out.mkdir(parents=True, exist_ok=True)

core = ("import json\nCONFIG = json.loads(" + repr(json.dumps(config)) + ")\n"
        + (HERE / "kaggle_student.py").read_text(encoding="utf-8"))
job = ("import base64\nJOB_SOURCE = base64.b64decode(" + repr(base64.b64encode(core.encode()).decode())
       + ").decode()\n" + core)
(out / "job.py").write_text(job, encoding="utf-8", newline="\n")

if a.local:
    print(f"wrote {out / 'job.py'}: run it with the test venv's python")
else:
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"tzuching0525/{a.slug}", "title": a.slug, "code_file": "job.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": ["tzuching0525/screen-translator-pairs"], "competition_sources": [],
        "model_sources": [], "kernel_sources": [],
    }, indent=1), encoding="utf-8")
    print(f"{out}: budget {a.budget_h} h, {a.epochs} epochs at most")
    print(f'kaggle kernels push -p "{out}" --accelerator NvidiaTeslaT4 -t {int(a.budget_h * 3600) + 1800}')
