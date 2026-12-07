"""# 08 — Model comparison table, per-class confusion matrices and class-imbalance charts

Reads only stored metrics (no model is run). Test figures carry the word TEST in their title.

Writes into results/report/ and results/figures/:
    report/model_comparison_test.csv|md      macro mIoU, Dice (= F1), precision, recall, FPS, per-class IoU
    figures/report_model_comparison_test.png metric bars per model
    figures/report_confusion_test.png        per-class 2x2 confusion matrices, five models, TEST
    figures/report_class_imbalance.png       images and pixels per class, train / val / test

F1 is the same quantity as Dice for pixel-level segmentation, so one number is reported under both
names. FPS is 1000 / batch-1 network latency on an A100 (network only, not a UGV number).

Run from the project folder: .venv/bin/python scripts/make_report_figures.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
METRICS = PROJECT / "results" / "metrics"
REPORT, FIGURES = PROJECT / "results" / "report", PROJECT / "results" / "figures"
REPORT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

MODELS = {"U-Net": "seg7_unet_resnet50", "DeepLabV3+": "seg7_deeplabv3plus_resnet50",
          "SegFormer-B2": "seg7_segformer_b2", "SegFormer-B5": "seg7_tune_b5_adamw6e-5_dec10",
          "YOLO11m-seg": "yolo7_yolo11m"}
BENCH_NAMES = {"U-Net": "U-Net (ResNet-50)", "DeepLabV3+": "DeepLabV3+ (ResNet-50)",
               "SegFormer-B2": "SegFormer-B2", "SegFormer-B5": "SegFormer-B5",
               "YOLO11m-seg": "YOLO11m-seg"}
COLORS = {"U-Net": "#2a78d6", "DeepLabV3+": "#eb6834", "SegFormer-B2": "#1baf7a",
          "SegFormer-B5": "#6250d6", "YOLO11m-seg": "#e87ba4"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dddcd8"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED})

summary = json.loads((METRICS / "canonical" / "test" / "canonical_summary.json").read_text())["results"]
bench = json.loads((METRICS / "benchmark_inference.json").read_text())["models"]
per_class = {label: pd.read_csv(METRICS / "canonical" / "test" / f"{name}__original_per_class.csv")
             .set_index("class") for label, name in MODELS.items()}
classes = list(next(iter(per_class.values())).index)

# %% 1. comparison table
rows = []
for label, name in MODELS.items():
    s = summary[name]["original"]
    rounds = bench[BENCH_NAMES[label]]["rounds"]
    latency = float(np.mean([r["batch1_network_ms"]["median"] for r in rounds]))
    rows.append({"model": label, "mIoU": s["macro_miou"], "Dice_F1": s["macro_dice"],
                 "precision": s["macro_precision"], "recall": s["macro_recall"],
                 "latency_ms": latency, "FPS_batch1": 1000 / latency,
                 "img_per_s_batch8": float(np.mean([r["batch8_images_per_s"] for r in rounds])),
                 **{f"IoU_{c}": per_class[label].loc[c, "iou"] for c in classes}})
table = pd.DataFrame(rows).set_index("model")
table.round(4).to_csv(REPORT / "model_comparison_test.csv")
shown = table.round(3).reset_index()
(REPORT / "model_comparison_test.md").write_text("\n".join(
    ["| " + " | ".join(shown.columns) + " |", "|" + "---|" * len(shown.columns)]
    + ["| " + " | ".join(str(v) for v in row) + " |" for row in shown.itertuples(index=False)]) + "\n")
print("TEST split, original size, threshold 0.5 (macro over 7 classes)")
print(table.round(3).to_string())

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
for ax, column, title in zip(axes, ["mIoU", "Dice_F1", "precision", "recall"],
                             ["mIoU", "Dice / F1", "Precision", "Recall"]):
    bars = ax.bar(table.index, table[column], color=[COLORS[m] for m in table.index], zorder=3)
    ax.bar_label(bars, fmt="%.2f", fontsize=11, padding=2)
    ax.set_title(title, fontsize=15, fontweight="bold", loc="left")
    ax.set_ylim(0, 0.8)
    ax.set_xticks(range(len(table)), table.index, rotation=35, ha="right", fontsize=11)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle("Model comparison, TEST split (DACL10K held-out, macro over 7 classes)", fontsize=17,
             fontweight="bold", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(FIGURES / "report_model_comparison_test.png", dpi=200)
plt.close(fig)

# %% 2. per-class confusion matrices (TEST). Multi-label: one independent yes/no matrix per class.
fig, axes = plt.subplots(len(MODELS), len(classes), figsize=(21, 11.5))
for i, (label, table_i) in enumerate(per_class.items()):
    for j, cls in enumerate(classes):
        r = table_i.loc[cls]
        positives, negatives = r.tp + r.fn, r.tn + r.fp
        matrix = np.array([[r.tn / negatives, r.fp / negatives], [r.fn / positives, r.tp / positives]])
        ax = axes[i, j]
        ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        for y in range(2):
            for x in range(2):
                ax.text(x, y, f"{matrix[y, x]:.2f}", ha="center", va="center", fontsize=12,
                        color="white" if matrix[y, x] > 0.5 else INK)
        ax.set_xticks([0, 1], ["pred no", "pred yes"], fontsize=8)
        ax.set_yticks([0, 1], ["true no", "true yes"], fontsize=8)
        if i == 0:
            ax.set_title(cls, fontsize=14, fontweight="bold")
        if j == 0:
            ax.set_ylabel(label, fontsize=13)
fig.suptitle("Per-class confusion matrices, TEST split, original size "
             "(rows normalised by true pixels: bottom-right = recall, top-right = false-alarm rate)",
             fontsize=15, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(FIGURES / "report_confusion_test.png", dpi=130)
plt.close(fig)

# %% 3. class imbalance: images and pixels per class, per split
stats = json.loads((METRICS / "dataset_audit.json").read_text())["class_statistics"]
splits = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}
fig, axes = plt.subplots(1, 2, figsize=(17, 6))
x, width = np.arange(len(classes)), 0.27
for ax, key, ylabel, title in [
        (axes[0], "images_containing_class", "share of the split's images (%)",
         "Images containing each class"),
        (axes[1], "pixel_fraction_of_all_pixels", "share of all pixels in the split (%)",
         "Pixels of each class (log scale)")]:
    for k, (split, color) in enumerate(splits.items()):
        values = np.array([stats[split][key][c] for c in classes], dtype=float)
        if key == "images_containing_class":
            values = values / stats[split]["images"] * 100
        else:
            values = values * 100
        bars = ax.bar(x + (k - 1) * width, values, width * 0.92, color=color, label=split, zorder=3)
        ax.bar_label(bars, fmt="%.1f" if key == "images_containing_class" else "%.2f",
                     fontsize=8, rotation=90, padding=2)
    ax.set_xticks(x, classes, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=15, fontweight="bold", loc="left")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[1].set_yscale("log")
axes[1].set_ylim(0.05, 8)
axes[0].legend(frameon=False, title="split")
fig.suptitle("Class imbalance in DACL10K (7 defect classes; foreground is about 8.7% of train pixels)",
             fontsize=16, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(FIGURES / "report_class_imbalance.png", dpi=200)
print("written: report_model_comparison_test.png, report_confusion_test.png, report_class_imbalance.png")
