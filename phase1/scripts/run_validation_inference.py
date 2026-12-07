"""# 09 — One pass over the validation split: everything the curves and failure analysis need

Runs each existing checkpoint (no training) over the 1,041 validation photos at 512 x 512 and stores,
per model, in results/report/val_inference/<model>.npz:
    tp, fp, fn, band_err   per image and class at the operating threshold (0.5; YOLO 0.25)
    hist                   per class: 1,000 score bins x (negative pixel, positive pixel) counts,
                           from which precision-recall curves and average precision are computed
band_err counts wrong pixels (false positive or false negative) within 3 pixels of a ground-truth
edge of that class, so errors that are only edge misplacement can be told from missed regions.

The first thing printed per model is the re-scored mIoU next to the stored one
(results/metrics/<name>_val_eval.json): a mismatch would mean the wrong checkpoint was loaded.
The test split is not touched.

Run from the project folder (--limit N for a quick trial):
    .venv/bin/python scripts/run_validation_inference.py [--limit N] [--models U-Net SegFormer-B5 ...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.data.dataset import RESULTS, load_table
from src.data.segmentation import SegDataset, subset_stems
from src.inference.score_maps import MODELS, YoloMaps, load_semantic, semantic_probs
from src.training.utils import get_device

OUT = RESULTS / "report" / "val_inference"
BINS, BAND = 1000, 3                      # score bins; band half-width in pixels (at 512 px)
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--limit", type=int, default=0, help="only the first N photos (trial run)")
parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
args = parser.parse_args()

device = get_device()
OUT.mkdir(parents=True, exist_ok=True)
stems = subset_stems(load_table(), "val")
if args.limit:
    stems = stems[:args.limit]
print(f"device {device}, {len(stems)} validation photos")


def band_mask(truth):
    """Pixels within BAND of a ground-truth edge: dilated minus eroded mask, per class."""
    t = truth.float()
    size = 2 * BAND + 1
    dilated = F.max_pool2d(t, size, 1, BAND) > 0
    eroded = F.max_pool2d(1 - t, size, 1, BAND) == 0
    return dilated & ~eroded


for label in args.models:
    name = MODELS[label]
    yolo = None
    if label == "YOLO11m-seg":
        yolo = YoloMaps(device)
        classes, threshold = yolo.classes, yolo.threshold
        dataset = SegDataset(stems, 512, classes=classes)
    else:
        model, classes = load_semantic(name, device)
        threshold = 0.5
        dataset = SegDataset(stems, 512, classes=classes)
    loader = torch.utils.data.DataLoader(dataset, 8, num_workers=0)
    n, k = len(dataset), len(classes)
    tp, fp, fn, band_err = (np.zeros((n, k), dtype=np.int64) for _ in range(4))
    hist = np.zeros((k, 2 * BINS), dtype=np.int64)
    start, seen = time.time(), 0
    for x, y in loader:
        b = len(x)
        prob = yolo(stems[seen:seen + b]) if yolo else semantic_probs(model, x, device)
        truth = y >= 0.5
        pred = prob >= threshold
        err = pred ^ truth
        edge = band_mask(truth)
        rows = slice(seen, seen + b)
        tp[rows] = (pred & truth).sum((2, 3)).numpy()
        fp[rows] = (pred & ~truth).sum((2, 3)).numpy()
        fn[rows] = (~pred & truth).sum((2, 3)).numpy()
        band_err[rows] = (err & edge).sum((2, 3)).numpy()
        index = (prob * BINS).clamp(max=BINS - 1).long() + BINS * truth.long()
        for c in range(k):
            hist[c] += np.bincount(index[:, c].flatten().numpy(), minlength=2 * BINS)
        seen += b
        if (seen // b) % 20 == 0:
            print(f"  {label}: {seen}/{n} ({time.time() - start:.0f}s)", flush=True)

    tpc, fpc, fnc = tp.sum(0).astype(float), fp.sum(0).astype(float), fn.sum(0).astype(float)
    miou = float(np.nanmean(tpc / (tpc + fpc + fnc)))
    stored_path = RESULTS / "metrics" / f"{name}_val_eval.json"
    stored = json.loads(stored_path.read_text())["miou"] if stored_path.exists() else float("nan")
    flag = "" if args.limit or abs(miou - stored) < 0.002 else "   <-- MISMATCH: check the checkpoint"
    print(f"{label}: re-scored val mIoU {miou:.4f} | stored {stored:.4f}{flag}  ({time.time() - start:.0f}s)")
    np.savez_compressed(OUT / f"{label}.npz", tp=tp, fp=fp, fn=fn, band_err=band_err, hist=hist,
                        stems=np.array(stems), classes=np.array(classes), threshold=threshold)
