"""Class frequency and label-region sizes on the 640 x 640 masks (CPU, labels only).

  python scripts/dataset_stats.py [--out results/dataset]   ->  class_distribution_19.csv, region_sizes_19.csv

Per class and split: images containing the class, labelled pixels, mean share of the image when present; regions = 8-connected
components, counted per size bin (share of the image: < 0.05 %, 0.05-0.5 %, 0.5-5 %, >= 5 %; the bins of the failure analysis)."""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, cv2
from src import data as D
from src.metrics import SIZE_EDGES, SIZE_LABELS


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "results" / "dataset")); ap.add_argument("--n", type=int); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rows, reg = [], []
    for split, label in [("train", "train"), ("validation", "official val")]:
        _, msk, names = D.load(split, n=a.n); N = len(names)
        img_n = np.zeros(D.NC, np.int64); px = np.zeros(D.NC, np.int64); share = np.zeros(D.NC); valid_px = 0; bins = np.zeros((D.NC, 4), np.int64)
        for i in range(N):
            m = np.asarray(msk[i]); v = (m >> D.VALID_BIT) & 1; A = int(v.sum()); valid_px += A
            for c in range(D.NC):
                g = (((m >> c) & 1) & v).astype(np.uint8); s = int(g.sum())
                if not s: continue
                img_n[c] += 1; px[c] += s; share[c] += s / A
                _, _, st, _ = cv2.connectedComponentsWithStats(g, connectivity=8)
                bins[c] += np.bincount(np.digitize(st[1:, 4] / A, SIZE_EDGES) - 1, minlength=4)[:4]
        for c, name in enumerate(D.CLASSES):
            rows.append({"split": label, "class": name, "defect_class_7": name in D.DEFECTS, "images": int(img_n[c]), "image_share": img_n[c] / N,
                         "pixels": int(px[c]), "pixel_share": px[c] / valid_px, "mean_image_share_when_present": share[c] / max(img_n[c], 1),
                         "regions": int(bins[c].sum()), **{f"regions_{l}": int(b) for l, b in zip(SIZE_LABELS, bins[c])}, "n_images_split": N})
            reg += [{"split": label, "class": name, "size_bin": l, "regions": int(b), "share_of_class_regions": b / max(bins[c].sum(), 1)}
                    for l, b in zip(SIZE_LABELS, bins[c])]
    pd.DataFrame(rows).round(6).to_csv(out / "class_distribution_19.csv", index=False)
    pd.DataFrame(reg).round(6).to_csv(out / "region_sizes_19.csv", index=False); print("written", out)


if __name__ == "__main__":
    main()
