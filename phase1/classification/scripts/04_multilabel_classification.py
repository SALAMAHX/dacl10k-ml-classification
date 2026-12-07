"""# 04 — Multilabel classification: all 19 DACL10K classes at once

## Binary vs. multiclass vs. multilabel

| task | question | outputs | activation | loss |
|---|---|---|---|---|
| binary (script 03) | "Crack: yes or no?" | 1 logit | sigmoid | `BCEWithLogitsLoss` |
| multiclass | "which **one** class is it?" | K logits | **softmax** (probabilities sum to 1) | `CrossEntropyLoss` |
| **multilabel (here)** | "for **each** class: present or not?" | K logits | **K independent sigmoids** | `BCEWithLogitsLoss` |

The EDA showed that 84% of photos contain 2+ classes. With softmax, the classes would *compete*:
raising P(Rust) would force P(Spalling) down, but a photo can have both. With independent
sigmoids, each output answers its own yes/no question, so all of them can be high at once.

The target for one photo is a **multi-hot vector**: 19 zeros/ones in a fixed class order.

Run from the project folder: .venv/bin/python classification/scripts/04_multilabel_classification.py
or cell by cell in VS Code (the # %% lines mark the cells).
"""

# %%
import sys
from pathlib import Path

try:
    PROJECT = Path(__file__).resolve().parents[2]       # run as a whole script
except NameError:                                       # run cell by cell: no __file__
    PROJECT = Path.cwd().parent if Path.cwd().name == "scripts" else Path.cwd()
sys.path.insert(0, str(PROJECT))           # so `import src...` finds our project code
FIGURES, METRICS = PROJECT / "results" / "figures", PROJECT / "results" / "metrics"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 100, "axes.grid": False})
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
import json
import torch
from src.data.dataset import CLASSES, OBJECT_CLASSES, load_image, load_table, make_loader
from classification.evaluate import multilabel_report, plot_history, predict_loader
from classification.predict import load_checkpoint
from src.training.utils import get_device

device = get_device()
df = load_table()
parts = {p: df[df.subset == p] for p in ["train", "val", "test"]}
Y = {p: parts[p][CLASSES].astype(int).to_numpy() for p in parts}
example = parts["train"].iloc[[3, 6, 12]]
print(pd.DataFrame(example[CLASSES].astype(int).to_numpy(), columns=CLASSES, index=example["filename"].str[-14:]))

INTERACTIVE = "ipykernel" in sys.modules   # True when run cell by cell in VS Code / Jupyter


def show_figure():
    """Show the figure when run cell by cell; as a plain script just close it (it is saved)."""
    if INTERACTIVE:
        plt.show()
    else:
        plt.close("all")


# Loader worker processes re-run a plain script from the top on macOS, so only
# use them when running cell by cell. Speed only: the results are the same.
WORKERS = 4 if INTERACTIVE else 0


# %% [markdown]
# ## 1. Label imbalance and `pos_weight`
#
# `BCEWithLogitsLoss` averages 19 binary losses. For a rare class, "always no" is almost always right,
# so the network would learn to ignore it. `pos_weight[k] = #negatives_k / #positives_k` makes each
# positive example of class k count that many times (code: `classification/train.py::make_loss`).


# %%
positives = Y["train"].sum(axis=0)
imbalance = pd.DataFrame({"class": CLASSES, "kind": ["object" if c in OBJECT_CLASSES else "damage" for c in CLASSES],
                          "train photos": positives, "% of train": 100 * positives / len(Y["train"]),
                          "pos_weight": (len(Y["train"]) - positives) / positives}).sort_values("train photos")
print(imbalance.round(1).set_index("class").T)


# %% [markdown]
# `WConccor`, `Rockpocket` and `ACrack` have only 215–269 training photos each, and each positive counts
# 21–26×. `Rust` and `Spalling` are almost balanced (weight ≈ 1).


# %% [markdown]
# ## 2. Training
#
# Same ResNet-18, same Dataset, same training loop as script 03. Only these change:
# * the head outputs **19** logits: `nn.Linear(512, 19)` (`build_resnet18(num_outputs=19)`);
# * the target vector has 19 entries; `pos_weight` has 19 entries;
# * early stopping watches **macro F1** at threshold 0.5 (the average of the 19 per-class F1s, so rare classes count as
#   much as common ones).
#
# Two runs: a frozen backbone (head only) and fine-tuning with the learning rate that worked best for
# the binary task (chosen on validation in script 03).


# %%
summaries = [json.loads(p.read_text()) for p in sorted(METRICS.glob("multilabel_*_summary.json"))]
runs = pd.DataFrame([{"run": s["name"], "strategy": s["config"]["strategy"], "lr": s["config"]["lr"],
                      "head lr": s["config"].get("head_lr", s["config"]["lr"]), "best epoch": s["best_epoch"],
                      "epochs run": s["epochs_run"], "val macro F1 @0.5": s["best_val_f1"],
                      "train seconds": s["train_seconds"]} for s in summaries])
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for r in runs["run"]:
    plot_history(axes, pd.read_csv(PROJECT / "results" / "logs" / f"{r}_history.csv"), r.replace("multilabel_", ""))
axes[0].legend(fontsize=8)
axes[1].set_title("per-label accuracy (inflated: most labels are 0)")
axes[2].set_title("validation macro F1 (threshold 0.5)")
fig.tight_layout()
fig.savefig(FIGURES / "multilabel_01_learning_curves.png")
show_figure()
print(runs.round(3))


# %% [markdown]
# **Why "accuracy" is nearly useless here:** with 19 labels per photo and most of them 0, predicting
# "nothing anywhere" already gets about 82% of labels right. We use per-class F1 and AP instead.


# %% [markdown]
# ## 3. Threshold selection
#
# Each sigmoid output is a probability, and we say "present" when it is above a threshold. 0.5 is
# arbitrary, and with `pos_weight` the probabilities of rare classes are pushed upward. So for **each class**
# the training script picked the threshold with the best F1 **on validation** (`best_f1_thresholds`) and
# stored it in the checkpoint. We report test results with both rules; the per-class thresholds were
# chosen without looking at test.


# %%
best = runs.sort_values("val macro F1 @0.5", ascending=False).iloc[0]["run"]
model, meta = load_checkpoint(PROJECT / "results" / "checkpoints" / f"{best}.pt", device)
loader = make_loader(parts["test"], CLASSES, batch_size=64, image_size=meta["image_size"], num_workers=WORKERS)
_, P_test, _ = predict_loader(model, loader, device)
tuned = np.array(meta["thresholds"])

table_05, summary_05 = multilabel_report(Y["test"], P_test, CLASSES, 0.5)
table_tuned, summary_tuned = multilabel_report(Y["test"], P_test, CLASSES, tuned)
summary = pd.DataFrame({"threshold 0.5": summary_05, "per-class val-tuned thresholds": summary_tuned})
summary.to_csv(METRICS / "multilabel_test_summary.csv")
table_tuned.to_csv(METRICS / "multilabel_test_per_class.csv", index=False)
print("model:", best)
print(summary.round(3))


# %% [markdown]
# **The summary metrics:**
# * **micro F1:** pool every (photo, class) decision, then compute F1. Dominated by common classes.
# * **macro F1:** compute F1 per class, then average. Every class counts equally, so rare classes pull it down.
# * **samples F1:** F1 of the predicted label *set* per photo, averaged over photos.
# * **mean AP:** average precision per class (area under its precision–recall curve), averaged.
#   It doesn't depend on any threshold.
# * **exact match ratio:** photos where *all 19* answers are right; very strict.
# * **Hamming loss:** fraction of the 19 × N individual answers that are wrong.


# %%
t = table_tuned.copy()
t["kind"] = ["object" if c in OBJECT_CLASSES else "damage" for c in t["class"]]
t["train photos"] = Y["train"].sum(axis=0)
t = t.sort_values("ap")
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
yy = np.arange(len(t))
axes[0].barh(yy - 0.2, t["ap"], 0.4, label="AP (threshold-free)")
axes[0].barh(yy + 0.2, t["f1"], 0.4, label="F1 (val-tuned threshold)")
axes[0].set_yticks(yy, [f"{c}{' *' if k == 'object' else ''}" for c, k in zip(t["class"], t["kind"])])
axes[0].set_title("Per-class test performance (* = object class)")
axes[0].legend()
axes[1].scatter(t["train photos"], t["ap"])
for _, r in t.iterrows():
    axes[1].annotate(r["class"], (r["train photos"], r["ap"]), fontsize=8, xytext=(3, 3), textcoords="offset points")
axes[1].set_xscale("log")
axes[1].set(xlabel="training photos containing the class (log scale)", ylabel="test AP",
            title="More training examples -> better AP?")
fig.tight_layout()
fig.savefig(FIGURES / "multilabel_02_per_class.png")
show_figure()
print(t[["class", "kind", "train photos", "positives", "threshold", "precision", "recall", "f1", "ap"]].round(3))


# %% [markdown]
# **How to read this:**
# * **Best:** `Rust` (AP 0.85), `PEquipment` (0.83), `Spalling` (0.80), `Graffiti` (0.77), `Bearing` (0.75).
#   These are either frequent or visually distinctive (railings, graffiti and bearings look like nothing else).
# * **Worst:** `WConccor` (AP 0.13), `Rockpocket` (0.19), `Wetspot` (0.39), `ACrack` (0.39).
#   Three of these are the rarest classes, which supports "rare classes are hard". `Wetspot` is *not*
#   rare (812 training photos) but is visually ambiguous (a dark damp patch looks like a shadow or a stain),
#   so frequency is not the whole story.
# * **WConccor** is the worst class, consistent with the EDA warning that its labels may be incomplete (`had_WConccor`).


# %%
binary_cmp = pd.read_csv(METRICS / "binary_comparison.csv")
b = binary_cmp[(binary_cmp.subset == "test") & (binary_cmp.model == "Fine-tuned ResNet-18")].iloc[0]
k = CLASSES.index("Crack")
crack_row = table_tuned[table_tuned["class"] == "Crack"].iloc[0]
print(pd.DataFrame({"binary model (script 03)": {"Crack AP": b["pr_auc"], "Crack F1": b["f1"]},
              "multilabel model, Crack output": {"Crack AP": crack_row["ap"], "Crack F1": crack_row["f1"]}}).round(3))


# %% [markdown]
# The multilabel model also has a `Crack` output. Both models reach the same `Crack` AP (0.553), so
# learning 18 other classes at the same time neither helped nor hurt crack *ranking*. (The F1 gap comes
# from the threshold and is within run-to-run noise; one run each.)
#
# **Thresholds:** the per-class, val-tuned thresholds improved micro F1 slightly on test (0.591 → 0.601);
# macro F1 barely moved (0.535 → 0.538). Mean AP doesn't depend on thresholds (0.567).


# %% [markdown]
# Summary of the best multilabel model on **test**: micro F1 ≈ 0.60, macro F1 ≈ 0.54, mean AP ≈ 0.57,
# and only ~6–7% of photos get all 19 answers exactly right.


# %% [markdown]
# ## 4. Example predictions on test photos


# %%
rng = np.random.default_rng(7)
idx = rng.choice(len(parts["test"]), 6, replace=False)
fig, axes = plt.subplots(2, 3, figsize=(17, 11))
for ax, i in zip(axes.ravel(), idx):
    r = parts["test"].iloc[i]
    true = {c for c, v in zip(CLASSES, Y["test"][i]) if v}
    pred = {c for c, p, th in zip(CLASSES, P_test[i], tuned) if p >= th}
    ax.imshow(load_image(r["image_path"], 400))
    ax.set_title(f"correct: {', '.join(sorted(true & pred)) or '-'}\n"
                 f"missed: {', '.join(sorted(true - pred)) or '-'}\n"
                 f"extra: {', '.join(sorted(pred - true)) or '-'}", fontsize=9, loc="left")
    ax.axis("off")
fig.suptitle("Multilabel predictions (val-tuned thresholds)")
fig.tight_layout()
fig.savefig(FIGURES / "multilabel_03_examples.png")
show_figure()


# %% [markdown]
# ## 5. Summary
#
# * One network, 19 sigmoid outputs, `BCEWithLogitsLoss` with per-class `pos_weight`: a **multilabel**
#   classifier, the right formulation because photos contain several classes at once.
# * Per-class thresholds, chosen on validation, trade precision against recall separately for every class.
# * Rare and visually ambiguous classes remain weak, and image-level labels can't say *where* a defect is.
#   The natural next step is **semantic segmentation** (U-Net / SegFormer), which uses the polygons
#   we discarded. See `THESIS_EXTENSION.md`.
#
# **Next:** `classification/scripts/05_inference.py`, which uses the trained models on new images.
