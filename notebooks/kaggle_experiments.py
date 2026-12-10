"""
notebooks/kaggle_experiments.py
Runs the multi-task experiment set on a Kaggle GPU notebook.

Expected inputs (attached to the notebook):
  * the private dataset made from kaggle_bundle.zip (code, splits, baseline checkpoint)
  * the APTOS 2019 images, either the competition data
    (/kaggle/input/aptos2019-blindness-detection/train_images) or a cached copy
    inside the bundle (aptos_cache/)

Everything is written to /kaggle/working/results/<run name>/, which Kaggle keeps
as the notebook output. Only the best checkpoint of each run is kept.

Usage inside the notebook:  !python <bundle>/notebooks/kaggle_experiments.py [run names...]
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent.parent
# On Kaggle the defaults apply. On another machine (e.g. the gpu-box laptop) set
#   EXP_WORK  output folder, EXP_CODE  project folder to run from (no copy),
#   DR_IMAGE_DIR  folder of already-cached 512 px images (skips caching).
WORK = Path(os.environ.get("EXP_WORK", "/kaggle/working"))
CODE = Path(os.environ["EXP_CODE"]) if os.environ.get("EXP_CODE") else WORK / "code"
RESULTS = WORK / "results"

# name -> extra arguments for src/train_multitask_fpn.py, in priority order:
# if the GPU budget runs short, the runs at the end are the ones skipped.
RUNS = {
    "main_seed42": ["--seed", "42"],
    "main_seed7": ["--seed", "7"],
    "no_warm_start": ["--seed", "42", "--no_warm_start"],
    "no_ordinal": ["--seed", "42", "--beta_ordinal", "0"],
    "main_seed2026": ["--seed", "2026"],
    "ben_graham": ["--seed", "42", "--preprocess", "ben_graham"],
}
# The free weekly GPU quota is 6 h; stop starting new runs well before it is used up,
# because a session killed by the quota may lose its output.
BUDGET_MIN = float(os.environ.get("RUN_BUDGET_MIN", "330"))
COMMON = ["--epochs", os.environ.get("EXP_EPOCHS", "30"), "--batch_size", "16", "--amp", "--workers", "4"]


def find_images() -> Path:
    for c in (
        BUNDLE / "aptos_cache",
        Path("/kaggle/input/aptos2019-blindness-detection/train_images"),
    ):
        if c.exists() and any(c.glob("*.png")):
            return c
    hits = [p.parent for p in Path("/kaggle/input").rglob("000c1434d8d7.png")]
    if hits:
        return hits[0]
    raise FileNotFoundError("APTOS 2019 images not found in /kaggle/input")


def prepare() -> Path:
    if os.environ.get("DR_IMAGE_DIR"):
        if not os.environ.get("EXP_CODE"):
            raise RuntimeError("Set EXP_CODE together with DR_IMAGE_DIR")
        return Path(os.environ["DR_IMAGE_DIR"])
    if not CODE.exists():
        shutil.copytree(BUNDLE, CODE, ignore=shutil.ignore_patterns("aptos_cache", "models"))
        (CODE / "models").mkdir(exist_ok=True)
    images = find_images()
    cache = WORK / "aptos_cache"
    if images.name != "aptos_cache" and not cache.exists():
        print("Caching images at 512 px ...", flush=True)
        subprocess.run([sys.executable, str(CODE / "notebooks" / "cache_aptos_images.py"), str(images), str(cache)], check=True)
        images = cache
    elif cache.exists():
        images = cache
    return images


def write_run_info(images: Path):
    info = {"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "budget_minutes": BUDGET_MIN,
            "common_args": COMMON, "image_dir": str(images)}
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    gpu_count=torch.cuda.device_count())
    except Exception as e:  # informational only
        info["torch_error"] = str(e)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)


def main():
    names = sys.argv[1:] or list(RUNS)
    start = time.time()
    images = prepare()
    write_run_info(images)
    longest = 0.0
    env = dict(os.environ, DR_IMAGE_DIR=str(images), PYTHONUNBUFFERED="1")
    # EXP_BASELINE: warm-start checkpoint (the baseline retrained on the three-way split)
    baseline = Path(os.environ.get("EXP_BASELINE", BUNDLE / "models" / "best_model_20epoch_resumed.pth"))
    summary = []
    for name in names:
        out = RESULTS / name
        out.mkdir(parents=True, exist_ok=True)
        if (out / "metrics.json").exists():
            print(f"skip {name}: already done")
            m = json.loads((out / "metrics.json").read_text())
            summary.append({"run": name, "minutes": None, "previous_session": True,
                            **{k: m.get(k) for k in ("severity_accuracy", "severity_qwk", "severity_macro_f1",
                                                     "triage_sensitivity", "triage_specificity")}})
            continue
        used = (time.time() - start) / 60
        if longest and used + 1.15 * longest > BUDGET_MIN:
            print(f"skip {name}: {used:.0f} of {BUDGET_MIN:.0f} min used, a run takes about {longest:.0f} min", flush=True)
            summary.append({"run": name, "skipped": "GPU time budget"})
            (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
            continue
        ckpt = out / "best_model_multitask_fpn.pth"
        cmd = [sys.executable, "src/train_multitask_fpn.py", *COMMON, *RUNS[name],
               "--transfer_checkpoint", str(baseline), "--save_path", str(ckpt),
               "--history_path", str(out / "training_history.json")]
        print(f"\n=== {name}: {' '.join(cmd[2:])}", flush=True)
        t0 = time.time()
        with open(out / "train_log.txt", "w") as log:
            proc = subprocess.Popen(cmd, cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line)
                if "Epoch [" in line or "Error" in line or "Traceback" in line:
                    print(line.rstrip(), flush=True)
            proc.wait()
        if proc.returncode != 0:
            print(f"{name} failed (exit {proc.returncode}); see {out / 'train_log.txt'}")
            continue
        pre = RUNS[name][RUNS[name].index("--preprocess") + 1] if "--preprocess" in RUNS[name] else "raw"
        subprocess.run([sys.executable, "src/evaluate_multitask.py", "--weights", str(ckpt), "--outdir", str(out),
                        "--preprocess", pre], cwd=CODE, env=env, check=False)
        # final results on the independent test split (never used for training or epoch selection)
        if (Path(CODE) / "data" / "processed" / "splits" / "test.csv").exists():
            subprocess.run([sys.executable, "src/evaluate_multitask.py", "--weights", str(ckpt), "--outdir",
                            str(out / "test"), "--preprocess", pre, "--split", "test"], cwd=CODE, env=env, check=False)
        longest = max(longest, (time.time() - t0) / 60)
        m = json.loads((out / "metrics.json").read_text()) if (out / "metrics.json").exists() else {}
        summary.append({"run": name, "minutes": round((time.time() - t0) / 60, 1),
                        **{k: m.get(k) for k in ("severity_accuracy", "severity_qwk", "severity_macro_f1",
                                                 "triage_sensitivity", "triage_specificity")}})
        (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary[-1]), flush=True)

    if os.environ.get("EXP_KEEP_ALL"):
        return
    # Keep only the best main-config checkpoint to keep the output small.
    mains = [s for s in summary if s["run"].startswith("main_") and s.get("severity_qwk") is not None]
    if mains:
        best = max(mains, key=lambda s: s["severity_qwk"])["run"]
        for d in RESULTS.iterdir():
            if d.is_dir() and d.name != best:
                for f in d.glob("*.pth"):
                    f.unlink()
        print(f"Kept checkpoint of {best}")


if __name__ == "__main__":
    main()
