"""Post-training analysis of one segmentation checkpoint, on the VALIDATION split only (never test).

1. Validation loss (the run's own training loss, and plain Dice loss so runs can be compared).
2. mIoU at the default 0.5 threshold, without and with flip test-time augmentation (TTA: average
   the prediction over the photo and its left-right / upside-down flips, the flips used in training).
3. Per-class probability thresholds. Choosing thresholds on the same images they are scored on
   flatters the result, so the reported number is two-fold cross-validated: the validation images
   are split in two halves, thresholds chosen on one half are scored on the other, and the counts of
   both halves are added. The "tuned on all of val" number is also given, marked as optimistic.
4. Quantisation: FP16 on the GPU, and int8 dynamic quantisation (nn.Linear layers, i.e. the
   transformer blocks; convolutions stay FP32) on the CPU, each with mIoU, file size and
   batch-1 latency, next to FP32 on the same device.

Usage: python -m src.seg_posthoc results/checkpoints/<name>.pt [--cpu-images N]
Writes results/metrics/<name>_val_posthoc.json and <name>_val_posthoc_per_class.csv.
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.dataset import RESULTS, load_table
from src.models.utils import count_parameters
from src.data.segmentation import SegDataset, subset_stems
from src.evaluation.semantic import measure_speed
from src.evaluation.metrics import SegmentationMetrics
from src.models.segmentation import build_model
from src.training.segmentation import SegLoss
from src.training.utils import get_device

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def iou(tp, fp, fn):
    with np.errstate(divide="ignore", invalid="ignore"):
        return tp / (tp + fp + fn)


class GridCounter:
    """tp/fp/fn for every (fold, threshold, class); fold = image index modulo 2."""

    def __init__(self, n_classes):
        shape = (2, len(THRESHOLDS), n_classes)
        self.tp, self.fp, self.fn = (np.zeros(shape, np.int64) for _ in range(3))
        self.t = torch.tensor(THRESHOLDS, dtype=torch.float32).view(-1, 1, 1, 1)

    @torch.no_grad()
    def update(self, prob, target, first_index):
        truth = target >= 0.5
        for j in range(len(prob)):
            fold = (first_index + j) % 2
            pred = prob[j].unsqueeze(0) >= self.t.to(prob.device)      # (T, C, H, W)
            tr = truth[j].unsqueeze(0)
            self.tp[fold] += (pred & tr).sum((2, 3)).cpu().numpy()
            self.fp[fold] += (pred & ~tr).sum((2, 3)).cpu().numpy()
            self.fn[fold] += (~pred & tr).sum((2, 3)).cpu().numpy()

    def at(self, threshold_index_per_class, folds=(0, 1)):
        c = np.arange(self.tp.shape[2])
        pick = lambda a: sum(a[f, threshold_index_per_class, c] for f in folds)
        return pick(self.tp), pick(self.fp), pick(self.fn)

    def best_index(self, folds):
        scores = iou(*(sum(a[f] for f in folds) for a in (self.tp, self.fp, self.fn)))
        return np.nanargmax(np.nan_to_num(scores, nan=-1), axis=0)          # per class

    def summary(self):
        n_c = self.tp.shape[2]
        default = np.full(n_c, int(np.argmin(np.abs(THRESHOLDS - 0.5))))
        tp0, fp0, fn0 = self.at(default)
        best_all = self.best_index((0, 1))
        tpa, fpa, fna = self.at(best_all)
        cv = [self.at(self.best_index((1 - f,)), folds=(f,)) for f in (0, 1)]
        tpc, fpc, fnc = (cv[0][k] + cv[1][k] for k in range(3))
        return {"miou_t0.5": float(np.nanmean(iou(tp0, fp0, fn0))),
                "miou_tuned_cv": float(np.nanmean(iou(tpc, fpc, fnc))),
                "miou_tuned_all_val_optimistic": float(np.nanmean(iou(tpa, fpa, fna))),
                "thresholds_all_val": THRESHOLDS[best_all].tolist(),
                "per_class_iou_t0.5": iou(tp0, fp0, fn0).tolist(),
                "per_class_iou_tuned_cv": iou(tpc, fpc, fnc).tolist()}


def predict(model, x, tta, half=False):
    x = x.half() if half else x
    prob = torch.sigmoid(model(x).float())
    if tta:
        prob = prob + torch.sigmoid(model(x.flip(3)).float()).flip(3)
        prob = prob + torch.sigmoid(model(x.flip(2)).float()).flip(2)
        prob = prob / 3
    return prob


@torch.no_grad()
def run_val(model, loader, device, cfg, half=False, with_grid=True):
    """Returns plain-threshold mIoU (no TTA), grid summaries for no-TTA and TTA, and losses."""
    model.eval()
    run_loss, dice_loss = SegLoss(cfg["dice_weight"], cfg["bce_weight"]), SegLoss(1.0, 0.0)
    n_c = len(cfg["classes"])
    plain = SegmentationMetrics(cfg["classes"])
    grids = {"no_tta": GridCounter(n_c), "tta": GridCounter(n_c)} if with_grid else {}
    totals, seen = {"run_loss": 0.0, "dice_loss": 0.0}, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x.half() if half else x).float()
        totals["run_loss"] += run_loss(logits, y).item() * len(x)
        totals["dice_loss"] += dice_loss(logits, y).item() * len(x)
        prob = torch.sigmoid(logits)
        plain.update_probs(prob, y >= 0.5)
        if with_grid:
            grids["no_tta"].update(prob, y, seen)
            grids["tta"].update(predict(model, x, tta=True, half=half), y, seen)
        seen += len(x)
    out = {"images": seen, "miou": plain.summary()["macro_miou"],
           "val_loss_run": totals["run_loss"] / seen, "val_dice_loss": totals["dice_loss"] / seen,
           "per_class_iou": plain.per_class()["iou"].round(4).tolist()}
    out.update({k: g.summary() for k, g in grids.items()})
    return out


class HalfInput(torch.nn.Module):
    """Lets the FP32 speed test feed an FP16 model (the cast is part of real FP16 inference)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x.half())


def state_dict_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return round(buf.tell() / 2 ** 20, 1)


def main(checkpoint_path, cpu_images, limit):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = {**ckpt["config"], "classes": ckpt["class_names"]}
    name = cfg["name"]
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    data = SegDataset(subset_stems(load_table(), "val"), cfg["image_size"], classes=cfg["classes"])
    if limit:
        data = torch.utils.data.Subset(data, range(min(limit, len(data))))
    loader = lambda bs, d=data: torch.utils.data.DataLoader(d, bs, num_workers=cfg["num_workers"])
    report = {"name": name, "split": "val", "best_epoch": ckpt["best_epoch"],
              "parameters": count_parameters(model), "fp32_size_mb": state_dict_mb(model),
              "config": ckpt["config"]}

    device = get_device()
    t0 = time.time()
    report["fp32_gpu"] = run_val(model.to(device), loader(8), device, cfg)
    report["fp32_gpu"].update(measure_speed(model, device, cfg["image_size"]))
    print(f"{name}: fp32 mIoU {report['fp32_gpu']['miou']:.4f} | TTA "
          f"{report['fp32_gpu']['tta']['miou_t0.5']:.4f} | TTA+thresholds (cv) "
          f"{report['fp32_gpu']['tta']['miou_tuned_cv']:.4f} | {time.time() - t0:.0f}s", flush=True)
    if device.type == "cuda":
        half = build_model(cfg, pretrained=False)
        half.load_state_dict(ckpt["state_dict"])
        half = half.half().to(device)
        report["fp16_gpu"] = run_val(half, loader(8), device, cfg, half=True, with_grid=False)
        report["fp16_gpu"].update(measure_speed(HalfInput(half), device, cfg["image_size"]))
        report["fp16_size_mb"] = state_dict_mb(half)
        print(f"{name}: fp16 mIoU {report['fp16_gpu']['miou']:.4f}", flush=True)
        del half

    # CPU: FP32 vs int8 dynamic quantisation, on the first `cpu_images` validation images.
    cpu = torch.device("cpu")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    fp32 = model.to(cpu).eval()
    int8 = torch.ao.quantization.quantize_dynamic(fp32, {torch.nn.Linear}, dtype=torch.qint8)
    report["int8_size_mb"] = state_dict_mb(int8)
    cpu_data = torch.utils.data.Subset(data, range(min(cpu_images, len(data))))
    for tag, m in [("fp32_cpu", fp32), ("int8_cpu", int8)]:
        t0 = time.time()
        report[tag] = run_val(m, loader(4, cpu_data), cpu, cfg, with_grid=False)
        report[tag].update(measure_speed(m, cpu, cfg["image_size"], repeats=10, warmup=2))
        report[tag]["cpu_threads"] = torch.get_num_threads()
        print(f"{name}: {tag} mIoU {report[tag]['miou']:.4f} on {report[tag]['images']} images | "
              f"{report[tag]['latency_ms']:.0f} ms/image | {time.time() - t0:.0f}s", flush=True)

    out = RESULTS / "metrics" / f"{name}_val_posthoc.json"
    out.write_text(json.dumps(report, indent=2))
    g = report["fp32_gpu"]
    pd.DataFrame({"class": cfg["classes"], "iou_t0.5": g["no_tta"]["per_class_iou_t0.5"],
                  "iou_tta_t0.5": g["tta"]["per_class_iou_t0.5"],
                  "iou_tta_tuned_cv": g["tta"]["per_class_iou_tuned_cv"],
                  "threshold_tta_all_val": g["tta"]["thresholds_all_val"]}).round(4).to_csv(
        RESULTS / "metrics" / f"{name}_val_posthoc_per_class.csv", index=False)
    print(f"wrote {out}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--cpu-images", type=int, default=10 ** 6,
                        help="validation images for the CPU FP32/int8 comparison (default: all)")
    parser.add_argument("--limit", type=int, default=None, help="smoke test on N images only")
    args = parser.parse_args()
    main(args.checkpoint, args.cpu_images, args.limit)
