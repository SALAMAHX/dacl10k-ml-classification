"""# 10 — Precision-recall curves, failure analysis, prediction overlays and probability heatmaps

Needs results/report/val_inference/*.npz from scripts/run_validation_inference.py. Everything is on
the VALIDATION split at 512 x 512; the test split is not touched and no model is trained.

Writes:
    figures/val_pr_curves.png                precision-recall curve per class, all five models
    figures/val_failure_summary.png          per class and model: missed photos, stray false alarms,
                                             share of errors that are only edge misplacement
    figures/val_predictions.png              photo | ground truth | five predictions, 5 chosen photos
    figures/val_prob_heatmaps_<case>.png     per-class probabilities before thresholding
    report/val_failure_analysis.csv          the numbers behind the failure summary
    report/val_pr_average_precision.csv      area under each precision-recall curve
    report/val_examples.csv                  which photos were chosen and by which rule

Photos are chosen by a fixed rule from SegFormer-B5's per-photo errors (stated in CASES below), not by
looking for flattering pictures. YOLO has no pixel probabilities: its panels show a confidence map.

Run from the project folder: .venv/bin/python scripts/analyze_validation_errors.py
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.data.dataset import RESULTS
from src.data.segmentation import SegDataset, cache_dir
from src.inference.score_maps import MODELS, YoloMaps, load_semantic, semantic_probs
from src.training.utils import get_device

IN, REPORT, FIGURES = RESULTS / "report" / "val_inference", RESULTS / "report", RESULTS / "figures"
BINS = 1000
COLORS = {"U-Net": "#2a78d6", "DeepLabV3+": "#eb6834", "SegFormer-B2": "#1baf7a",
          "SegFormer-B5": "#6250d6", "YOLO11m-seg": "#e87ba4"}
CLASS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dddcd8"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED})
MISSED_MIN_PIXELS = 1000          # a photo "has" a class when at least this many ground-truth pixels
MISSED_RECALL = 0.10              # ... and it counts as missed when under 10% of them are found

data = {label: np.load(IN / f"{label}.npz") for label in MODELS}
classes = [str(c) for c in data["SegFormer-B5"]["classes"]]
stems = [str(s) for s in data["SegFormer-B5"]["stems"]]
FIGURES.mkdir(parents=True, exist_ok=True)


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# %% 1. precision-recall curves from the score histograms
curves, ap_rows = {}, []
fig, axes = plt.subplots(2, 4, figsize=(20, 9.5))
for j, cls in enumerate(classes):
    ax = axes.flat[j]
    for label, d in data.items():
        negatives, positives = d["hist"][j, :BINS], d["hist"][j, BINS:]
        tp = np.cumsum(positives[::-1])[::-1].astype(float)        # predicted positive when bin >= b
        fp = np.cumsum(negatives[::-1])[::-1].astype(float)
        precision, recall = tp / np.maximum(tp + fp, 1), tp / positives.sum()
        order = np.argsort(recall, kind="stable")
        ap = float(np.sum(np.diff(np.r_[0.0, recall[order]]) * precision[order]))
        ap_rows.append({"model": label, "class": cls, "average_precision": ap})
        drawn = (tp + fp > 0) & (np.arange(BINS) >= 1)     # skip empty bins and the lumped score < 0.001 bin
        ax.plot(recall[drawn], precision[drawn], color=COLORS[label], lw=2.4 if label == "SegFormer-B5" else 1.7,
                ls="--" if label == "YOLO11m-seg" else "-", label=f"{label} (AP {ap:.2f})")
        b = int(round(float(d["threshold"]) * BINS))               # the operating point actually scored
        ax.plot(recall[b], precision[b], "o", color=COLORS[label], mec=INK, ms=7, zorder=5)
        stored_p = d["tp"][:, j].sum() / max(d["tp"][:, j].sum() + d["fp"][:, j].sum(), 1)
        assert abs(precision[b] - stored_p) < 2e-3, (label, cls, precision[b], stored_p)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="recall", ylabel="precision")
    ax.set_title(cls, fontsize=15, fontweight="bold", loc="left")
    ax.grid(color=GRID)
    ax.legend(fontsize=9.5, loc="upper right", frameon=False)
    clean(ax)
ax = axes.flat[7]
ax.axis("off")
ax.text(0, 0.95, "How to read", fontsize=14, fontweight="bold", va="top")
ax.text(0, 0.82, "Each curve sweeps the score threshold.\nDot = the threshold the model was\nscored at "
        "(0.5; YOLO confidence 0.25).\nHigher and further right is better.\nAP = area under the curve.\n\n"
        "VALIDATION split, 512 x 512.\nCurves stop at score 0.001; pixels\nscoring lower are not drawn.\n"
        "YOLO (dashed) uses instance\nconfidence, not a pixel probability.",
        fontsize=12, va="top", color=MUTED)
fig.suptitle("Precision-recall curves per class, VALIDATION split", fontsize=18, fontweight="bold",
             x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(FIGURES / "val_pr_curves.png", dpi=130)
plt.close(fig)
ap = pd.DataFrame(ap_rows).pivot(index="class", columns="model", values="average_precision")
ap = ap.loc[classes, list(MODELS)]
ap.round(4).to_csv(REPORT / "val_pr_average_precision.csv")
print("average precision (validation)\n", ap.round(3).to_string())

# %% 2. failure analysis tables
rows = []
for label, d in data.items():
    tp, fp, fn, band = (d[k].astype(float) for k in ("tp", "fp", "fn", "band_err"))
    for j, cls in enumerate(classes):
        truth = tp[:, j] + fn[:, j]
        has = truth >= MISSED_MIN_PIXELS
        recall_i = np.divide(tp[:, j], truth, out=np.zeros(len(truth)), where=truth > 0)
        stray = fp[:, j][truth == 0].sum()                    # false alarms in photos without the class
        errors = fp[:, j].sum() + fn[:, j].sum()
        rows.append({"model": label, "class": cls, "photos_with_class": int(has.sum()),
                     "iou": tp[:, j].sum() / (tp[:, j].sum() + fp[:, j].sum() + fn[:, j].sum()),
                     "precision": tp[:, j].sum() / max(tp[:, j].sum() + fp[:, j].sum(), 1),
                     "recall": tp[:, j].sum() / truth.sum(),
                     "missed_photo_rate": float((recall_i[has] < MISSED_RECALL).mean()),
                     "stray_false_alarm_share": float(stray / max(fp[:, j].sum(), 1)),
                     "edge_error_share": float(band[:, j].sum() / max(errors, 1))})
failure = pd.DataFrame(rows)
failure.round(4).to_csv(REPORT / "val_failure_analysis.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(20, 6.2))
panels = [("missed_photo_rate", "Photos with the class where\nunder 10% of it is found"),
          ("stray_false_alarm_share", "False-alarm pixels that fall in photos\nwith none of that class"),
          ("edge_error_share", "Wrong pixels within 3 px of a true edge\n(= edge misplacement, not missed regions)")]
for ax, (column, title) in zip(axes, panels):
    grid = failure.pivot(index="class", columns="model", values=column).loc[classes, list(MODELS)]
    ax.imshow(grid.values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for (i, j), v in np.ndenumerate(grid.values):
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=12,
                color="white" if v > 0.55 else INK)
    ax.set_xticks(range(len(MODELS)), list(MODELS), rotation=30, ha="right", fontsize=11)
    ax.set_yticks(range(len(classes)), classes, fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
fig.suptitle("Where the models go wrong, VALIDATION split (lower is better in the first two panels)",
             fontsize=17, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(FIGURES / "val_failure_summary.png", dpi=130)
plt.close(fig)

# %% 3. choose photos by rule, from SegFormer-B5's per-photo counts
b5 = data["SegFormer-B5"]
tp, fp, fn, band = (b5[k].astype(float) for k in ("tp", "fp", "fn", "band_err"))
truth, err = tp + fn, fp + fn
crack, cavity = classes.index("Crack"), classes.index("Cavity")
recall = np.divide(tp, truth, out=np.ones_like(tp), where=truth > 0)
stray = np.where(truth == 0, fp, 0).sum(1)
band_total, err_total = band.sum(1), err.sum(1)
present = truth >= MISSED_MIN_PIXELS
mean_iou = np.where(present, tp / np.maximum(tp + fp + fn, 1), np.nan)


def pick(score, allowed):
    return int(np.argmax(np.where(allowed, score, -np.inf)))


cases = {
    "missed_crack": (pick(fn[:, crack], (truth[:, crack] >= 3000) & (recall[:, crack] < MISSED_RECALL)),
                     "largest missed Crack area among photos with 3000+ Crack pixels and under 10% recall"),
    "false_positive": (pick(stray, np.ones(len(stems), bool)),
                       "most false-alarm pixels in classes that are absent from the photo"),
    "poor_boundary": (pick(band_total, (err_total >= 8000) & (band_total / np.maximum(err_total, 1) >= 0.5)),
                      "most edge-band error pixels among photos whose errors are 50%+ edge misplacement"),
    "cavity": (pick(truth[:, cavity], np.ones(len(stems), bool)),
               "photo with the largest ground-truth Cavity area (the weakest class)"),
    "good": (pick(np.nanmean(np.where(np.isnan(mean_iou), np.nan, mean_iou), 1) * (present.sum(1) >= 2),
                  present.sum(1) >= 2),
             "highest mean IoU over the classes present, among photos with 2+ classes"),
}
chosen = pd.DataFrame([{"case": k, "stem": stems[i], "rule": r,
                        "classes_present": ", ".join(c for c, p in zip(classes, present[i]) if p)}
                       for k, (i, r) in cases.items()])
chosen.to_csv(REPORT / "val_examples.csv", index=False)
print(chosen[["case", "stem", "classes_present"]].to_string(index=False))

# %% 4. predictions and probabilities for the chosen photos (models re-run on these photos only)
device = get_device()
runners = {}
for label, name in MODELS.items():
    if label == "YOLO11m-seg":
        yolo = YoloMaps(device)
        runners[label] = (lambda stem, yolo=yolo: yolo([stem])[0], yolo.threshold)
    else:
        model, _ = load_semantic(name, device)
        runners[label] = (lambda stem, m=model: semantic_probs(m, SegDataset([stem], 512, classes=classes)[0][0][None],
                                                               device)[0], 0.5)


def photo_and_truth(stem):
    x, y = SegDataset([stem], 512, classes=classes)[0]
    from PIL import Image
    image = np.asarray(Image.open(cache_dir(512) / f"{stem}.jpg").convert("RGB"), dtype=np.float32) / 255
    return image, y.numpy() >= 0.5


def overlay(image, masks, alpha=0.55):
    out = image.copy()
    for c, color in enumerate(CLASS_COLORS):
        rgb = np.array(matplotlib.colors.to_rgb(color))
        m = masks[c]
        out[m] = (1 - alpha) * out[m] + alpha * rgb
    return out


scores = {}                                  # (case, model) -> (classes, H, W) score map
for case, (i, _) in cases.items():
    for label, (run, _) in runners.items():
        scores[case, label] = run(stems[i]).numpy()

labels = list(MODELS)
fig, axes = plt.subplots(len(cases), 2 + len(labels), figsize=(3.3 * (2 + len(labels)), 3.3 * len(cases)))
for r, (case, (i, _)) in enumerate(cases.items()):
    image, truth_masks = photo_and_truth(stems[i])
    panels = [("Photo", image), ("Ground truth", overlay(image, truth_masks))]
    panels += [(label, overlay(image, scores[case, label] >= runners[label][1])) for label in labels]
    for c, (title, picture) in enumerate(panels):
        ax = axes[r, c]
        ax.imshow(picture)
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title(title, fontsize=14, fontweight="bold")
        if c == 0:
            ax.set_ylabel(case.replace("_", " "), fontsize=13, fontweight="bold")
fig.legend(handles=[Patch(color=col, label=name) for col, name in zip(CLASS_COLORS, classes)],
           loc="lower center", ncol=7, frameon=False, fontsize=13)
fig.suptitle("Predictions on chosen VALIDATION photos (rows chosen by rule from SegFormer-B5's errors)",
             fontsize=16, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
fig.savefig(FIGURES / "val_predictions.png", dpi=100)
plt.close(fig)

for case in ("missed_crack", "cavity"):
    i = cases[case][0]
    image, truth_masks = photo_and_truth(stems[i])
    fig, axes = plt.subplots(1 + len(labels), 1 + len(classes), figsize=(2.6 * (1 + len(classes)),
                                                                       2.6 * (1 + len(labels))))
    for r, row in enumerate(["Ground truth"] + labels):
        axes[r, 0].imshow(image)
        axes[r, 0].set_ylabel(row, fontsize=12, fontweight="bold")
        for c, cls in enumerate(classes):
            ax = axes[r, c + 1]
            shown = truth_masks[c].astype(float) if r == 0 else scores[case, row][c]
            mesh = ax.imshow(shown, vmin=0, vmax=1, cmap="viridis")
            if r > 0 and truth_masks[c].any():
                ax.contour(truth_masks[c], levels=[0.5], colors="white", linewidths=0.9)
            if r == 0:
                ax.set_title(cls, fontsize=13, fontweight="bold")
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(mesh, ax=axes, fraction=0.012, pad=0.01, label="probability (YOLO: instance confidence)")
    fig.suptitle(f"Class probabilities before thresholding, VALIDATION photo {stems[i]} ({case.replace('_', ' ')}); "
                 "white outline = ground truth", fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.savefig(FIGURES / f"val_prob_heatmaps_{case}.png", dpi=90, bbox_inches="tight")
    plt.close(fig)
print("figures written to", FIGURES)
