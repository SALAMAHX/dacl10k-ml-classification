"""# 07 — Per-class IoU bar charts on the locked test results

Reads only stored metrics (no model is run):
    results/metrics/canonical/test/<model>__original_per_class.csv
and checks every value against Table 5 of docs/RESULTS_TABLE.md before drawing.

Writes:
    results/figures/per_class_iou_comparison.{png,pdf}   five models x seven classes
    results/figures/per_class_iou_b2_vs_b5.{png,pdf}     SegFormer-B2 vs SegFormer-B5

Run from the project folder: .venv/bin/python scripts/make_per_class_iou_figure.py
"""
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
TEST = PROJECT / "results" / "metrics" / "canonical" / "test"
FIGURES = PROJECT / "results" / "figures"
TABLE = PROJECT / "docs" / "RESULTS_TABLE.md"

MODELS = {"U-Net": "seg7_unet_resnet50", "DeepLabV3+": "seg7_deeplabv3plus_resnet50",
          "SegFormer-B2": "seg7_segformer_b2", "SegFormer-B5": "seg7_tune_b5_adamw6e-5_dec10",
          "YOLO11m-seg": "yolo7_yolo11m"}
COLORS = {"U-Net": "#2a78d6", "DeepLabV3+": "#eb6834", "SegFormer-B2": "#1baf7a",
          "SegFormer-B5": "#6250d6", "YOLO11m-seg": "#e87ba4"}      # validated categorical slots
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dddcd8"
SUBTITLE = "DACL10K — Held-out Test Set"

iou = pd.DataFrame({label: pd.read_csv(TEST / f"{name}__original_per_class.csv").set_index("class")["iou"]
                    for label, name in MODELS.items()})
classes = list(iou.index)

# %% check against Table 5 of docs/RESULTS_TABLE.md (3-decimal values)
section = TABLE.read_text().split("## Table 5.")[1].split("## How to read")[0]
published = {}
for line in section.splitlines():
    cells = [c.strip() for c in line.strip("|").split("|")]
    if cells[0] in classes:
        published[cells[0]] = [float(c) for c in cells[1:]]
differences = [(cls, label, iou.loc[cls, label], value) for cls, values in published.items()
               for label, value in zip(MODELS, values) if round(iou.loc[cls, label], 3) != value]
assert len(published) == len(classes), "Table 5 not parsed"
assert all(abs(stored - value) < 0.0011 for *_, stored, value in differences), differences
print(f"verified: {iou.size} stored values match docs/RESULTS_TABLE.md Table 5 "
      f"({len(differences)} cell(s) differ by one rounding step; the stored value is plotted)")
for cls, label, stored, value in differences:
    print(f"  {label} / {cls}: stored {stored:.5f} -> {stored:.3f}, table prints {value:.3f}")
print(iou.round(3).to_string())

plt.rcParams.update({"font.size": 14, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "text.color": INK})


def style(ax):
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("IoU (test)", fontsize=15)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def grouped(models, path, figsize, width, label_size, title):
    fig, ax = plt.subplots(figsize=figsize)
    x, n = np.arange(len(classes)), len(models)
    for k, label in enumerate(models):
        highlight = label == "SegFormer-B5"
        offsets = x + (k - (n - 1) / 2) * width
        bars = ax.bar(offsets, iou[label], width * 0.92, label=label, color=COLORS[label],
                      alpha=1.0 if highlight or n == 2 else 0.78,
                      edgecolor=INK if highlight else "none", linewidth=1.6, zorder=3)
        for bar, value in zip(bars, iou[label]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.008, f"{value:.2f}", ha="center",
                    va="bottom", fontsize=label_size, rotation=90 if n > 2 else 0,
                    fontweight="bold" if highlight else "normal")
    ax.set_xticks(x, classes, fontsize=14)
    style(ax)
    ax.legend(ncol=n, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=14)
    ax.set_title(f"{title}\n", fontsize=19, fontweight="bold", loc="left", pad=20)
    ax.text(0, 1.02, SUBTITLE, transform=ax.transAxes, fontsize=14, color=MUTED, va="bottom")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


FIGURES.mkdir(parents=True, exist_ok=True)
grouped(list(MODELS), FIGURES / "per_class_iou_comparison", (15, 7.5), 0.16, 11,
        "Per-class IoU, five segmentation models")
grouped(["SegFormer-B2", "SegFormer-B5"], FIGURES / "per_class_iou_b2_vs_b5", (13, 7), 0.36, 14,
        "SegFormer-B5 vs SegFormer-B2: per-class IoU")
print("written:", *sorted(p.name for p in FIGURES.glob("per_class_iou_*")), sep="\n  ")
