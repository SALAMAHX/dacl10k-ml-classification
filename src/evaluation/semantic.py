"""Score a trained segmentation model: per-class IoU / Dice / precision / recall + speed and size.

Every model (U-Net, DeepLabV3+, SegFormer, and YOLO through src/yolo_seg.py) is scored by the same
canonical scorer (src/evaluation/metrics.py) on the same 512 x 512 masks, so the numbers are directly comparable.

Usage (from the project folder):
    .venv/bin/python -m src.seg_evaluate results/checkpoints/seg7_unet_resnet50.pt            # val
    .venv/bin/python -m src.seg_evaluate results/checkpoints/seg7_unet_resnet50.pt --split test

Use --split test only for the final, already chosen models: every look at test weakens it.
Writes metrics/<name>_<split>_per_class.csv and metrics/<name>_<split>_eval.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import RESULTS, load_table
from src.models.utils import count_parameters
from src.data.segmentation import SegDataset, subset_stems
from src.models.segmentation import build_model
from src.training.segmentation import evaluate
from src.training.utils import get_device


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def measure_speed(model, device, size, repeats=50, warmup=10):
    """Median time for ONE image (batch 1), the way frames arrive on a robot."""
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)
    times = []
    for i in range(warmup + repeats):
        start = time.perf_counter()
        model(x)
        synchronize(device)
        if i >= warmup:
            times.append(time.perf_counter() - start)
    ms = 1000 * float(np.median(times))
    return {"latency_ms": round(ms, 2), "fps": round(1000 / ms, 1)}


def peak_memory_mb(device):
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    return None                                  # not measurable the same way on MPS / CPU


def save_report(name, split, counter, class_names, extra):
    """Write the per-class table and a summary; return the summary."""
    table = counter.per_class()
    table.to_csv(RESULTS / "metrics" / f"{name}_{split}_per_class.csv", index=False)
    summary = {"name": name, "split": split, "miou": counter.summary()["macro_miou"],
               "mean_dice": float(table["dice"].mean()),
               "mean_precision": float(table["precision"].mean()),
               "mean_recall": float(table["recall"].mean()),
               "per_class_iou": dict(zip(table["class"], table["iou"].round(4))), **extra}
    (RESULTS / "metrics" / f"{name}_{split}_eval.json").write_text(json.dumps(summary, indent=2))
    print(table[["class", "iou", "dice", "precision", "recall"]].round(3).to_string(index=False))
    print(f"{name} | {split} | mIoU {summary['miou']:.4f} | mean Dice {summary['mean_dice']:.4f}")
    return summary


def main(checkpoint_path, split):
    device = get_device()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    cfg, class_names = checkpoint["config"], checkpoint["class_names"]
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    dataset = SegDataset(subset_stems(load_table(), split), cfg["image_size"], classes=class_names)
    loader = torch.utils.data.DataLoader(dataset, cfg["batch_size"], num_workers=cfg["num_workers"])
    _, counter = evaluate(model, loader, device, class_names=class_names)
    extra = {"parameters": count_parameters(model), "device": str(device),
             "best_epoch": checkpoint["best_epoch"],
             **measure_speed(model, device, cfg["image_size"]),
             "peak_gpu_memory_mb": peak_memory_mb(device)}
    return save_report(cfg["name"], split, counter, class_names, extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()
    main(args.checkpoint, args.split)
