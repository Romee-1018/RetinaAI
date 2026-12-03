"""
notebooks/make_kaggle_bundle.py
Builds kaggle_bundle/, the private Kaggle dataset used by kaggle_kernel/run.py:
the source code, the two experiment scripts, the ICDR split files, the baseline
checkpoint (needed for the warm start) and requirements.txt.

Usage:
    .venv\\Scripts\\python.exe notebooks\\make_kaggle_bundle.py [kaggle-username]
    .venv\\Scripts\\python.exe -m kaggle.cli datasets create -p kaggle_bundle --dir-mode zip
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle_bundle"


def main():
    user = sys.argv[1] if len(sys.argv) > 1 else "romanjani"
    baseline = ROOT / "models" / "best_model_20epoch_resumed.pth"
    if not baseline.exists():
        sys.exit(f"Missing {baseline}; download it from the GitHub release first.")
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(ROOT / "src", OUT / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (OUT / "notebooks").mkdir(parents=True)
    for name in ("cache_aptos_images.py", "kaggle_experiments.py"):
        shutil.copy2(ROOT / "notebooks" / name, OUT / "notebooks" / name)
    shutil.copytree(ROOT / "data" / "processed" / "splits", OUT / "data" / "processed" / "splits")
    (OUT / "models").mkdir()
    shutil.copy2(baseline, OUT / "models" / baseline.name)
    shutil.copy2(ROOT / "requirements.txt", OUT / "requirements.txt")
    meta = {"title": "RetinaAI FYP Bundle", "id": f"{user}/retinaai-fyp-bundle", "licenses": [{"name": "other"}]}
    (OUT / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 2**20
    print(f"Wrote {OUT} ({size:.0f} MB)")


if __name__ == "__main__":
    main()
