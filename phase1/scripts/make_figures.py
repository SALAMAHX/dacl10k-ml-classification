"""Report figures built only from saved, verified results (nothing is typed in by hand).

Inputs : results/metrics/canonical/<split>/canonical_summary.json   (canonical scorer, both protocols)
         results/metrics/benchmark_inference.json                   (idle-GPU latency benchmark)
         results/experiment_registry.csv, configs/final_models.json
Outputs: results/figures/model_comparison, per_class_iou, accuracy_vs_latency, confusion_b5   (.png and .pdf)

Model colours are fixed (categorical slots 1-5 of the reference palette) and identical in every figure.
    python scripts/make_figures.py [--split val]
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                              # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CLASSES = ["Crack", "ACrack", "Efflorescence", "Rust", "Cavity", "Spalling", "ExposedRebars"]
COLOR = {"U-Net (ResNet-50)": "#2a78d6", "DeepLabV3+ (ResNet-50)": "#eb6834", "SegFormer-B2": "#1baf7a",
         "SegFormer-B5": "#eda100", "YOLO11m-seg": "#e87ba4"}
INK, MUTED, GRID, EDGE = "#0b0b0b", "#52514e", "#e6e5e1", "#c9c8c2"


def style(ax, xlabel="", ylabel="", title=""):
    ax.set_xlabel(xlabel, color=MUTED, fontsize=10); ax.set_ylabel(ylabel, color=MUTED, fontsize=10)
    if title:
        ax.set_title(title, loc="left", fontsize=11.5, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(EDGE)
    ax.tick_params(colors=MUTED, labelsize=9)


SUFFIX = ""          # "_test" for the test split, so test figures never overwrite validation figures


def save(fig, stem):
    stem = stem + SUFFIX
    (RES / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(RES / "figures" / f"{stem}.{ext}", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    global SUFFIX
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val", choices=["val", "test"]); a = ap.parse_args()
    SUFFIX = "" if a.split == "val" else "_test"
    canon = json.loads((RES / "metrics" / "canonical" / a.split / "canonical_summary.json").read_text())["results"]
    bench = json.loads((RES / "metrics" / "benchmark_inference.json").read_text())["models"]
    final = json.loads((ROOT / "configs" / "experiments" / "final_models.json").read_text())["models"]
    labels = [m["label"] for m in final]; ids = {m["label"]: m["experiment_id"] for m in final}
    split_name = {"val": "validation", "test": "TEST"}[a.split]
    short = {k: k.replace(" (ResNet-50)", "") for k in labels}
    seeds = {"SegFormer-B2": ["seg7_segformer_b2", "seg7_tune_b2_baseline_seed7", "seg7_tune_b2_baseline_seed123"],
             "SegFormer-B5": ["seg7_tune_b5_adamw6e-5_dec10", "seg7_tune_b5_adamw6e-5_dec10_seed7", "seg7_tune_b5_adamw6e-5_dec10_seed123"]}

    # ---- 1. model comparison: mIoU and Dice (two charts, never a dual axis) ----------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, key, name in zip(axes, ("macro_miou", "macro_dice"), ("mean IoU over the 7 classes (mIoU)", "mean Dice over the 7 classes")):
        for i, lab in enumerate(labels):
            v = canon[ids[lab]]["original"][key]
            ax.bar(i, v, width=0.62, color=COLOR[lab], edgecolor="white", linewidth=1.5)
            ax.text(i, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=10, color=INK)
            if lab in seeds and all(x in canon for x in seeds[lab]):   # the three seeds as dots next to the seed-42 bar
                pts = [canon[x]["original"][key] for x in seeds[lab]]
                ax.scatter([i + 0.42] * 3, pts, s=22, color=INK, zorder=3)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels([short[l] for l in labels], fontsize=9.5)
        ax.set_ylim(0, max(canon[ids[l]]["original"][key] for l in labels) * 1.18)
        style(ax, "", name, "")
    has_seeds = any(all(x in canon for x in v) for v in seeds.values())
    fig.suptitle(f"Final models on the {split_name} split, scored at the original photo size (bars: seed-42 checkpoint"
                 + ("; dots: seeds 42 / 7 / 123)" if has_seeds else ")"), x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, "model_comparison")

    # ---- 2. per-class IoU --------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 4.8))
    w = 0.16
    for j, lab in enumerate(labels):
        vals = [canon[ids[lab]]["original"]["per_class_iou"][c] for c in CLASSES]
        ax.bar(np.arange(len(CLASSES)) + (j - 2) * w, vals, width=w - 0.012, color=COLOR[lab], label=short[lab], edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, fontsize=10)
    style(ax, "", "IoU", f"Per-class IoU, {split_name} split, original photo size (seed-42 checkpoints)")
    ax.legend(frameon=False, ncol=5, fontsize=9.5, loc="upper right")
    ax.set_ylim(0, 0.85)
    fig.tight_layout(); save(fig, "per_class_iou")

    # ---- 3. accuracy versus latency ----------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for lab in labels:
        x = np.mean([r["batch1_network_ms"]["median"] for r in bench[lab]["rounds"]])
        y = canon[ids[lab]]["original"]["macro_miou"]
        ax.scatter(x, y, s=150, color=COLOR[lab], edgecolor="white", linewidth=2, zorder=3)
        dy = 0.011 if lab != "SegFormer-B2" else -0.016
        ax.annotate(f"{short[lab]}\n{x:.1f} ms, {y:.3f}", (x, y), textcoords="offset points", xytext=(9, 6 if dy > 0 else -26), fontsize=9.5, color=INK)
    style(ax, "network latency, batch 1, 512 x 512, A100 (ms, median of 2 rounds x 200 runs)", "validation mIoU (original size)",
          "Accuracy versus cost (final models; GPU numbers, not UGV timings)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlim(0, 42); ax.set_ylim(0.26, 0.47)
    fig.tight_layout(); save(fig, "accuracy_vs_latency")

    # ---- 4. confusion (co-occurrence) matrix for SegFormer-B5 -----------------------------------------------
    path = RES / "metrics" / "canonical" / a.split / f"{ids['SegFormer-B5']}__original_cooccurrence.csv"
    rows = list(csv.reader(open(path)))
    names, mat = rows[0][1:], np.array([[float(x) for x in r[1:]] for r in rows[1:]])
    per = list(csv.DictReader(open(RES / "metrics" / "canonical" / a.split / f"{ids['SegFormer-B5']}__original_per_class.csv")))
    truth_px = np.array([float(r["truth_pixels"]) for r in per])                # pixels carrying each true class
    frac = mat[:7] / truth_px[:, None]               # row i: share of class-i pixels that got each predicted label (or none)
    fig, ax = plt.subplots(figsize=(9.4, 7.4))
    sub = frac
    im = ax.imshow(sub, cmap="Blues", vmin=0, vmax=1)
    for i in range(7):
        for j in range(8):
            v = sub[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9.5, color="white" if v > 0.55 else INK)
    ax.set_xticks(range(8)); ax.set_xticklabels([n.replace("pred:", "") for n in names], rotation=35, ha="right", fontsize=9.5)
    ax.set_yticks(range(7)); ax.set_yticklabels(CLASSES, fontsize=9.5)
    ax.set_xlabel("what the model predicted at those pixels", color=MUTED); ax.set_ylabel("true class", color=MUTED)
    ax.set_title(f"SegFormer-B5, {split_name} split: share of each class's true pixels that received each label\n"
                 "(rows can sum to more than 1: classes overlap and a pixel can get several labels)", loc="left", fontsize=11)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03); cb.set_label("share of the true class's pixels", color=MUTED)
    fig.tight_layout(); save(fig, "confusion_b5")
    print("figures written")


if __name__ == "__main__":
    main()
