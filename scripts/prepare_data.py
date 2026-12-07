"""Download dacl10k v2 and build the 640 x 640 training / evaluation cache (all 19 classes).

  python scripts/prepare_data.py --download          # images + samples.json from Hugging Face (Voxel51/dacl10k) into $DACL_RAW, then the cache
  python scripts/prepare_data.py                     # cache only, from an existing $DACL_RAW

Each image is squashed to 640 x 640 (cv2.INTER_AREA, no aspect-ratio preservation) and its polygons are rasterised directly at 640 x 640.
Writes to $DACL_CACHE, per split (train = 6,935 images, validation = 975): {split}_img.npy, {split}_t32.npy (see src/data.py), {split}_names.csv.
About 23 GB of disk. The labels of the official test split are not public, so it is not used."""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, cv2
from joblib import Parallel, delayed
from tqdm import tqdm
from src.data import raster, polygons, CLASSES, SIZE, VALID_BIT
from src.paths import RAW, CACHE

cv2.setNumThreads(1)


def work(i, rec, raw, imgf, mskf):
    img = cv2.imread(str(raw / rec["filepath"]), cv2.IMREAD_COLOR)[:, :, ::-1]
    I = np.lib.format.open_memmap(imgf, mode="r+"); I[i] = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA); I.flush()
    M = np.lib.format.open_memmap(mskf, mode="r+"); M[i] = raster(polygons(rec), SIZE, SIZE) | (1 << VALID_BIT); M.flush()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--download", action="store_true"); ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(CACHE)); ap.add_argument("--jobs", type=int, default=8); a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.download:
        from huggingface_hub import snapshot_download
        snapshot_download("Voxel51/dacl10k", repo_type="dataset", local_dir=str(raw), max_workers=8)
    recs = json.load(open(raw / "samples.json"))["samples"]
    for split in ("train", "validation"):
        R = sorted([r for r in recs if r["tags"][0] == split], key=lambda r: Path(r["filepath"]).stem); n = len(R)
        imgf, mskf = out / f"{split}_img.npy", out / f"{split}_t32.npy"
        np.lib.format.open_memmap(imgf, mode="w+", dtype=np.uint8, shape=(n, SIZE, SIZE, 3))
        np.lib.format.open_memmap(mskf, mode="w+", dtype=np.int32, shape=(n, SIZE, SIZE))
        Parallel(n_jobs=a.jobs)(delayed(work)(i, r, raw, str(imgf), str(mskf)) for i, r in enumerate(tqdm(R, desc=split)))
        pd.DataFrame({"name": [Path(r["filepath"]).stem for r in R]}).to_csv(out / f"{split}_names.csv", index=False)
        print(split, n, "images")
    json.dump({"classes": CLASSES, "size": SIZE, "resize": "squash, cv2.INTER_AREA", "valid_bit": VALID_BIT}, open(out / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
