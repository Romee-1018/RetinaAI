# RetinaAI multi-task experiments on a Kaggle GPU.
# Attached inputs: the private "retinaai-fyp-bundle" dataset and the
# aptos2019-blindness-detection competition data.
import subprocess
import sys
from pathlib import Path

subprocess.run(["nvidia-smi"], check=False)
script = next(Path("/kaggle/input").rglob("kaggle_experiments.py"))
print("Bundle:", script.parent.parent, flush=True)
subprocess.run([sys.executable, str(script), *sys.argv[1:]], check=True)
