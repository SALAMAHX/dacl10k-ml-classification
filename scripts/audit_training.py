"""Learning-curve audit: what do the saved per-epoch histories actually show?

Writes results/metrics/training_audit.csv (one row per finished run) and the figures
results/figures/learning_curves.{png,pdf} and val_miou_vs_epoch.{png,pdf}.

Caution built into the wording: train loss is a running mean over the epoch with augmentation on,
validation loss is measured at the end of the epoch in eval mode on unaugmented photos, so the two
are not a clean generalisation gap. A best epoch before the last one is NOT by itself overfitting.

Rules used to label a run (thresholds are stated so they can be challenged):
  overfitting signature : validation loss ends >= 0.01 above its minimum, at least 5 epochs after that
                          minimum, while train loss over the same window fell by >= 0.01.
  still improving       : best validation mIoU is within the last 3 epochs of a run that has not
                          reached its max epoch limit's cosine floor, i.e. no plateau was seen.
  noise                 : the std of the epoch-to-epoch change in validation mIoU over the last 10 epochs.

    python scripts/audit_training.py
"""
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                              # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
# fixed colour per model family in every figure (categorical slots 1-5 of the reference palette)
COLOR = {"U-Net": "#2a78d6", "DeepLabV3+": "#eb6834", "SegFormer-B2": "#1baf7a",
         "SegFormer-B5": "#eda100", "YOLO11m-seg": "#e87ba4"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def read_registry():
    return {r["experiment_id"]: r for r in csv.DictReader(open(RES / "experiment_registry.csv"))}


def load_curve(name):
    """Returns dict of arrays: epoch, train, val, miou (YOLO: its segmentation loss and mask mAP50-95)."""
    if name.startswith("yolo"):
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(RES / "yolo" / name / "results.csv"))]
        return {"epoch": np.array([float(r["epoch"]) for r in rows]),
                "train": np.array([float(r["train/seg_loss"]) for r in rows]),
                "val": np.array([float(r["val/seg_loss"]) for r in rows]),
                "miou": np.array([float(r["metrics/mAP50-95(M)"]) for r in rows])}
    rows = list(csv.DictReader(open(RES / "logs" / f"{name}_history.csv")))
    return {"epoch": np.array([float(r["epoch"]) for r in rows]), "train": np.array([float(r["train_loss"]) for r in rows]),
            "val": np.array([float(r["val_loss"]) for r in rows]), "miou": np.array([float(r["val_miou"]) for r in rows])}


def diagnose(c, is_yolo):
    e, tr, va, mi = c["epoch"], c["train"], c["val"], c["miou"]
    k = int(np.argmin(va))
    rise, fall = va[-1] - va[k], tr[k] - tr[-1]
    window = len(e) - 1 - k
    overfit = bool(window >= 5 and rise >= 0.01 and fall >= 0.01)
    best = int(np.argmax(mi))
    d = np.diff(mi[-10:]) if len(mi) >= 11 else np.diff(mi)
    return {"min_val_loss_epoch": int(e[k]), "val_loss_rise_from_min": round(float(rise), 4),
            "train_loss_fall_since_that_epoch": round(float(fall), 4), "overfitting_signature": overfit,
            "best_epoch_by_metric": int(e[best]), "epochs": len(e),
            "best_in_last_3_epochs": bool(best >= len(e) - 3),
            "final_minus_best_metric": round(float(mi[-1] - mi[best]), 4),
            "epoch_to_epoch_std_last10": round(float(np.std(d)), 4),
            "final_train_minus_val_loss": round(float(tr[-1] - va[-1]), 4)}


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9); ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c2")
    ax.tick_params(colors=MUTED, labelsize=8.5)


def family_label(r):
    a = r["architecture"]
    return {"unet-resnet50": "U-Net", "deeplabv3plus-resnet50": "DeepLabV3+", "segformer-b2": "SegFormer-B2",
            "segformer-b5": "SegFormer-B5", "yolo11m-seg": "YOLO11m-seg"}.get(a)


def save(fig, stem):
    (RES / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(RES / "figures" / f"{stem}.{ext}", dpi=150, facecolor="white")


def main():
    reg = read_registry()
    done = {k: v for k, v in reg.items() if v["status"].startswith("completed")}
    rows, curves = [], {}
    for name, r in done.items():
        c = load_curve(name); curves[name] = c
        rows.append({"experiment_id": name, "architecture": r["architecture"], "group": r["group"], **diagnose(c, name.startswith("yolo"))})
    with open(RES / "metrics" / "training_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} runs diagnosed")

    # --- Figure 1: train vs val loss (solid / dashed) + validation metric, one panel per model ---------------
    show = [("U-Net", "seg7_tune_unet_adamw6e-5_dec10"), ("DeepLabV3+", "seg7_tune_deeplab_adam1e-4_dicebce"),
            ("SegFormer-B2", "seg7_segformer_b2"), ("SegFormer-B5", "seg7_tune_b5_adamw6e-5_dec10"),
            ("SegFormer-B5 (50-epoch run)", "seg7_tune_b5_adamw6e-5_dec10_ep50"), ("YOLO11m-seg", "yolo7_tune_adamw5e-4_cos")]
    fig, axes = plt.subplots(2, 6, figsize=(22, 6.4), gridspec_kw={"height_ratios": [1.2, 1]})
    for j, (label, name) in enumerate(show):
        key = label.split(" (")[0]
        col = COLOR[key]; c = curves[name]; yolo = name.startswith("yolo")
        a, b = axes[0, j], axes[1, j]
        a.plot(c["epoch"], c["train"], color=col, lw=2, label="train loss")
        a.plot(c["epoch"], c["val"], color=col, lw=2, ls=(0, (4, 2)), label="validation loss")
        style(a, "", "YOLO segmentation loss" if yolo else "Dice loss (1 - Dice)", label)
        a.legend(frameon=False, fontsize=8, loc="upper right")
        b.plot(c["epoch"], c["miou"], color=col, lw=2)
        i = int(np.argmax(c["miou"]))
        b.scatter([c["epoch"][i]], [c["miou"][i]], s=36, color=col, zorder=3, edgecolor="white", linewidth=1.5)
        b.text(0.97, 0.06, f"best {c['miou'][i]:.3f} at epoch {int(c['epoch'][i])}", transform=b.transAxes,
               ha="right", fontsize=8.5, color=INK)
        if yolo:
            a.set_ylim(2, 5)                      # the first epoch (loss ~16) would otherwise flatten the curves
        style(b, "epoch", "val. mask mAP50-95 (YOLO's own metric)" if yolo else "validation mIoU", "")
    fig.suptitle("Learning curves: train vs validation loss (top) and validation score (bottom)", x=0.01, ha="left", fontsize=12.5)
    fig.text(0.01, 0.005, "Train loss is a running mean with augmentation on; validation loss is measured in eval mode, so the gap is not a pure generalisation gap. "
             "YOLO's bottom panel is mask mAP50-95, not mIoU.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95)); save(fig, "learning_curves"); plt.close(fig)

    # --- Figure 2: validation mIoU vs epoch for every scored semantic run, grouped by family ---------------------
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for name, r in done.items():
        fam = family_label(r)
        if fam is None or fam == "YOLO11m-seg":
            continue
        c = curves[name]
        ax.plot(c["epoch"], c["miou"], color=COLOR[fam], lw=1.3, alpha=0.85)
    end = {}
    for name, r in done.items():
        fam = family_label(r)
        if fam and fam != "YOLO11m-seg":
            end.setdefault(fam, []).append(np.max(curves[name]["miou"]))
    for fam, v in end.items():
        ax.plot([], [], color=COLOR[fam], lw=2.2, label=f"{fam}  (n={len(v)} runs, best {max(v):.3f})")
    style(ax, "epoch", "validation mIoU (7 classes)", "Validation mIoU per epoch, every scored run (colour = model family)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout(); save(fig, "val_miou_vs_epoch"); plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
