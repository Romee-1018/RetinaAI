"""
notebooks/cache_aptos_images.py
Crops the black border of every APTOS 2019 training image and stores a copy whose
longer side is at most 512 px. The training loader still applies its own crop and
224 px resize, so the cache only removes the cost of decoding the 2-3 MB originals
in every epoch.

Usage: python notebooks/cache_aptos_images.py <original train_images> [output dir]
The output defaults to data/raw/aptos, the folder src/dataset.py looks for.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MAX_SIDE = 512


def cache_one(args):
    from src.dataset import crop_black_border

    src, dst = args
    if dst.exists():
        return 0
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        print("unreadable", src.name)
        return 0
    rgb = crop_black_border(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        rgb = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return 1


def main():
    src_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "raw" / "aptos"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(f, out_dir / f.name) for f in sorted(src_dir.glob("*.png"))]
    with ProcessPoolExecutor() as pool:
        done = sum(pool.map(cache_one, jobs, chunksize=16))
    print(f"cached {done} new images; {len(list(out_dir.glob('*.png')))} in {out_dir}")


if __name__ == "__main__":
    main()
