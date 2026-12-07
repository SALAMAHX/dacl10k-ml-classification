"""Side-by-side predictions of the five final models on the SAME validation photos.

Columns: Original | Ground truth | U-Net | DeepLabV3+ | SegFormer-B2 | SegFormer-B5 | YOLO11m-seg.
Rows: 2 best-case, 2 typical, 2 failure photos. How photos are chosen (validation split only, never test):
  * candidates: validation photos whose ground truth covers at least 1 % of the frame, contains at least two of the
    seven classes, and has no single class covering half the frame or more (photos that are one big ACrack label
    are trivial to score and say nothing about the models);
  * each candidate gets an image-level score: mean IoU of SegFormer-B5 over the classes present in the truth;
  * best = the 2 highest scores, typical = the 2 closest to the median, failure = the 2 lowest.
SegFormer-B5 is only used to rank the photos; every model is then shown on exactly these photos and each panel
reports that model's own image-level score.

    python scripts/make_qualitative.py        (needs a GPU for speed; works on CPU for a handful of photos)
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                              # noqa: E402
from PIL import Image                                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import load_table                                           # noqa: E402
from src.inference.segmenter import CLASSES, Segmenter                       # noqa: E402
from src.data.segmentation import SegDataset, cache_dir, subset_stems                 # noqa: E402
from src.visualization.overlay import COLORS, overlay                        # noqa: E402

RES = ROOT / "results"
SEVEN_IDX = None


def image_iou(pred, truth):
    """Mean IoU over the classes present in the truth of this one photo (used only for choosing photos)."""
    present = truth.reshape(7, -1).any(1)
    inter = (pred & truth).reshape(7, -1).sum(1).astype(float)
    union = (pred | truth).reshape(7, -1).sum(1).astype(float)
    return float(np.mean(inter[present] / union[present])) if present.any() else float("nan")


def main():
    final = json.loads((ROOT / "configs" / "experiments" / "final_models.json").read_text())["models"]
    registry = {r["experiment_id"]: r for r in __import__("csv").DictReader(open(RES / "experiment_registry.csv"))}
    segs = {m["label"]: Segmenter(ROOT / registry[m["experiment_id"]]["checkpoint_path"]) for m in final}
    ranker = segs["SegFormer-B5"]
    table = load_table()
    stems = subset_stems(table, "val")
    data = SegDataset(stems, 512, classes=CLASSES)
    truth = {s: data[i][1].numpy() > 0.5 for i, s in enumerate(stems)}
    rgb = {s: np.array(Image.open(cache_dir(512) / f"{s}.jpg").convert("RGB")) for s in stems}
    cand = [s for s in stems if truth[s].any(0).mean() >= 0.01 and truth[s].reshape(7, -1).any(1).sum() >= 2
            and truth[s].reshape(7, -1).mean(1).max() < 0.5]
    score = {s: image_iou(ranker.predict(rgb[s])["masks"], truth[s]) for s in cand}
    order = sorted(cand, key=lambda s: score[s])
    median = float(np.median([score[s] for s in cand]))
    best = order[::-1][:2]
    typical = sorted(cand, key=lambda s: abs(score[s] - median))[:2]
    failure = order[:2]
    rows = [("best case", s) for s in best] + [("typical", s) for s in typical] + [("failure", s) for s in failure]
    cols = ["Original", "Ground truth"] + list(segs)
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3.0 * len(cols), 3.0 * len(rows)))
    original_path = dict(zip(stems, table.loc[table["subset"] == "val", "image_path"]))
    chosen = []
    for i, (kind, s) in enumerate(rows):
        img = rgb[s]
        original = Image.open(original_path[s]).convert("RGB"); original.thumbnail((512, 512))
        axes[i, 0].imshow(original); axes[i, 0].set_ylabel(f"{kind}\n{s[-4:]}", fontsize=10)
        axes[i, 1].imshow(overlay(img, truth[s], ax=axes[i, 1]))
        per_model = {}
        for j, (label, seg) in enumerate(segs.items()):
            pred = seg.predict(img)["masks"]
            per_model[label] = image_iou(pred, truth[s])
            axes[i, 2 + j].imshow(overlay(img, pred, ax=axes[i, 2 + j]))
            axes[i, 2 + j].set_xlabel(f"image mIoU {per_model[label]:.2f}", fontsize=9)
        chosen.append({"kind": kind, "photo": s, "image_miou_by_model": {k: round(v, 3) for k, v in per_model.items()}})
        for j in range(len(cols)):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(cols[j], fontsize=11)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in range(7)]
    fig.legend(handles, CLASSES, loc="lower center", ncol=7, frameon=False, fontsize=11)
    fig.suptitle("Validation photos, same photos for every model (photos ranked by SegFormer-B5; "
                 "image mIoU = mean IoU over classes present in the truth of that photo)", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    (RES / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(RES / "figures" / f"qualitative_comparison.{ext}", dpi=110, facecolor="white")
    (RES / "metrics" / "qualitative_photos.json").write_text(json.dumps(
        {"split": "val", "ranker": "SegFormer-B5", "candidates": len(cand), "median_score": median, "photos": chosen}, indent=2))
    print("wrote results/figures/qualitative_comparison.png;", len(cand), "candidate photos")


if __name__ == "__main__":
    main()
