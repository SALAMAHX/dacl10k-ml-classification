"""Per-class results table as a figure (SegFormer-B5, the best model).

Columns: IoU on validation and test (canonical scorer, original photo size) and the mean predicted
probability on true defect pixels (validation, 512 px; results/report/val_class_probability_summary.csv).
Writes results/figures/per_class_table_b5.{png,pdf}.
"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUN = "seg7_tune_b5_adamw6e-5_dec10__original_per_class.csv"
CLASSES = ["Crack", "ACrack", "Efflorescence", "Rust", "Cavity", "Spalling", "ExposedRebars"]

val = pd.read_csv(ROOT / "results/metrics/canonical/val" / RUN).set_index("class")["iou"]
test = pd.read_csv(ROOT / "results/metrics/canonical/test" / RUN).set_index("class")["iou"]
prob = pd.read_csv(ROOT / "results/report/val_class_probability_summary.csv")
prob = prob[prob.model == "SegFormer-B5"].set_index("cls")["mean_prob_on_true_pixels"]

rows = [(c, val[c], test[c], prob[c]) for c in CLASSES]
mean = ("Mean", val[CLASSES].mean(), test[CLASSES].mean(), prob[CLASSES].mean())

fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.axis("off")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
xs = [0.04, 0.50, 0.68, 0.97]
head_y, step = 0.90, 0.088


def rule(y, lw):
    ax.plot([0.02, 0.99], [y, y], color="black", lw=lw)


rule(0.97, 1.6)
for x, t, ha in zip(xs, ["Class", "IoU valid", "IoU test", "Mean prob.\n(true pixels, valid)"],
                    ["left", "right", "right", "right"]):
    ax.text(x, head_y - 0.01, t, ha=ha, va="center", fontsize=10.5, linespacing=1.1)
rule(0.835, 0.9)
y = 0.835 - step * 0.6
for r in rows:
    ax.text(xs[0], y, r[0], ha="left", va="center", fontsize=11)
    for x, v in zip(xs[1:], r[1:]):
        ax.text(x, y, f"{v:.3f}", ha="right", va="center", fontsize=11)
    y -= step
rule(y + step * 0.5, 0.9)
y -= step * 0.1
ax.text(xs[0], y, mean[0], ha="left", va="center", fontsize=11)
for x, v in zip(xs[1:], mean[1:]):
    ax.text(x, y, f"{v:.3f}", ha="right", va="center", fontsize=11)
rule(y - step * 0.55, 1.6)
ax.text(0.02, y - step * 1.15,
        "SegFormer-B5, DACL10K v2, seven classes. IoU at original photo size, threshold 0.5.\n"
        "Probability: sigmoid output averaged over ground-truth pixels of the class.",
        ha="left", va="top", fontsize=7.5, color="#444")

out = ROOT / "results/figures"
for ext in ("png", "pdf"):
    fig.savefig(out / f"per_class_table_b5.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
print(pd.DataFrame(rows + [mean], columns=["class", "val_iou", "test_iou", "mean_prob"]).round(3).to_string(index=False))
