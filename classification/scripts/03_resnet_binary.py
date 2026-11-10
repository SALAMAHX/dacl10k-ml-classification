"""# 03 — Deep learning: ResNet-18 for `Crack` / no `Crack`

In script 02 *we* designed the features, and they barely separated the two classes. Now a
**convolutional neural network (CNN)** learns its own features from the pixels.

We use **ResNet-18**, pretrained on ImageNet (1.28 million everyday photos, 1,000 classes), in two ways:

| experiment | what is trained | idea |
|---|---|---|
| **A: frozen backbone** | only the new last layer (513 numbers) | reuse ImageNet features as they are |
| **B: fine-tuning** | all 11.2 million weights | adapt the features to concrete and cracks |

Longer explanations of every concept below are in `ML_LEARNING_GUIDE.md` (sections 7–13).

Run from the project folder: .venv/bin/python classification/scripts/03_resnet_binary.py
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
import inspect, json
import torch
from matplotlib.patches import Polygon
from sklearn.metrics import precision_recall_curve, roc_curve

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD, load_image, load_table, make_loader
from classification.evaluate import binary_metrics, plot_confusion, plot_history, predict_loader
from classification.models import build_resnet18
from src.models.utils import count_parameters
from classification.predict import load_checkpoint
from classification.train import train_one_epoch
from src.training.utils import get_device

device = get_device()
df = load_table()
parts = {p: df[df.subset == p] for p in ["train", "val", "test"]}
print("device:", device, "|", {p: len(d) for p, d in parts.items()})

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
# ## 1. From photo to tensor: the `Dataset` and `DataLoader`
#
# A neural network eats **tensors** (multi-dimensional arrays of numbers). `src/dataset.py::DaclDataset`
# turns photo number *i* into a pair `(x, y)`:
#
# 1. open the JPEG and apply its EXIF rotation;
# 2. resize to 224×224 RGB (`load_image`);
# 3. *training only:* random left–right flip (**augmentation**: a mirrored crack is still a crack, so
#    the network sees "new" photos for free);
# 4. divide by 255 (values 0–1), then subtract the ImageNet mean and divide by the ImageNet std per
#    colour channel. **ResNet-18 was pretrained on photos normalised exactly like this**, so ours must be too;
# 5. `y` = the `Crack` column as a float tensor of shape (1,).
#
# The `DataLoader` groups photos into **batches** (32 at a time), **shuffles** them every epoch, and reads
# photos in **4 parallel worker processes** so the GPU never waits for the disk.


# %%
loader = make_loader(parts["train"], ["Crack"], batch_size=8, shuffle=True, augment=True, num_workers=0)
x, y = next(iter(loader))
print("x:", tuple(x.shape), x.dtype, f"(batch, channels, height, width); values from {x.min():.2f} to {x.max():.2f}")
print("y:", tuple(y.shape), y.ravel().tolist())

mean, std = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)
fig, axes = plt.subplots(1, 8, figsize=(18, 2.8))
for ax, xi, yi in zip(axes, x, y):
    ax.imshow((xi * std + mean).clamp(0, 1).permute(1, 2, 0))    # undo the normalisation to look at it
    ax.set_title("Crack" if yi.item() else "no Crack", color="red" if yi.item() else "black")
    ax.axis("off")
fig.suptitle("One training batch, as the network receives it (normalisation undone for display)")
fig.tight_layout()
show_figure()


# %% [markdown]
# ## 2. Inside ResNet-18
#
# * A **convolution** slides a small filter (e.g. 3×3×channels) over the image; at every position it computes a
#   weighted sum. The result is a **feature map** that is bright where the input looks like the filter's pattern.
# * **ReLU**, `max(0, x)`, keeps positive evidence and zeroes the rest. Without it, stacked layers would
#   collapse into one linear operation.
# * **Pooling / stride 2** halves the width and height. Each later neuron then "sees" a larger patch of the
#   photo (its **receptive field**), so features grow from *edges* (early layers) to *textures* to *object
#   parts* (late layers).
# * A **residual block** computes `output = ReLU(F(x) + x)`: two convolutions learn a *correction* `F(x)`
#   that is added to the block's input via a **skip connection**. Gradients can then flow straight
#   through the `+ x` path, which is what makes deep networks trainable.
# * **Global average pooling** averages each of the final 512 feature maps into one number, giving 512
#   features however large the photo is. The **head** (`fc`, one linear layer) maps them to our output.
#
# Let's trace the shapes for one 224×224 photo:


# %%
model = build_resnet18(num_outputs=1).eval()
shapes = []
for name in ["conv1", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc"]:
    getattr(model, name).register_forward_hook(lambda m, i, o, name=name: shapes.append((name, tuple(o.shape))))
with torch.no_grad():
    model(torch.zeros(1, 3, 224, 224))
receptive = {"conv1": 7, "maxpool": 11, "layer1": 43, "layer2": 99, "layer3": 211, "layer4": 435}
print(f"{'layer':<9s}{'output shape':<22s}{'receptive field (px)'}")
for name, s in shapes:
    print(f"{name:<9s}{str(s):<22s}{receptive.get(name, '')}")
print(f"\nparameters: {count_parameters(model):,} (head: {count_parameters(model.fc)})")


# %% [markdown]
# * 224×224 photo → 64 maps of 112×112 → ... → **512 maps of 7×7** → average → 512 numbers → 1 logit.
# * A `layer4` neuron "sees" up to 435×435 input pixels, i.e. the whole photo: it can judge *context*.
# * A **logit** is a raw score (any real number). `sigmoid(logit) = 1 / (1 + e^-logit)` turns it into
#   P(Crack). We use **one** output because the question is a single yes/no.
#
# What did ImageNet teach the first layer? Its 64 learned 7×7 filters, and how a crack photo looks after them:


# %%
filters = model.conv1.weight.detach()                       # (64, 3, 7, 7)
f = (filters - filters.min()) / (filters.max() - filters.min())
example = parts["train"][(parts["train"].Crack == 1) & (parts["train"].crack_area_frac > 0.02)].iloc[0]
x1 = (torch.from_numpy(np.asarray(load_image(example["image_path"]), dtype=np.float32) / 255).permute(2, 0, 1) - mean) / std
maps = {}
for name in ["layer1", "layer3"]:
    getattr(model, name).register_forward_hook(lambda m, i, o, name=name: maps.__setitem__(name, o[0]))
with torch.no_grad():
    model(x1.unsqueeze(0))

fig = plt.figure(figsize=(18, 5))
grid = fig.add_gridspec(2, 12)
ax = fig.add_subplot(grid[:, :3])
ax.imshow(torch.cat([torch.cat(list(f[r * 8:(r + 1) * 8].permute(0, 2, 3, 1)), dim=1) for r in range(8)], dim=0))
ax.set_title("conv1: 64 learned 7x7 filters\n(edge, colour and blob detectors)")
ax.axis("off")
ax = fig.add_subplot(grid[:, 3:6])
ax.imshow(load_image(example["image_path"]))
ax.set_title("input photo (has a Crack)")
ax.axis("off")
for k, (name, ch) in enumerate([("layer1", c) for c in (3, 10, 25)] + [("layer3", c) for c in (5, 50, 120)]):
    ax = fig.add_subplot(grid[k // 3, 6 + 2 * (k % 3):8 + 2 * (k % 3)])
    ax.imshow(maps[name][ch], cmap="magma")
    ax.set_title(f"{name} map {ch} ({maps[name].shape[-1]}x{maps[name].shape[-1]})", fontsize=8)
    ax.axis("off")
fig.tight_layout()
fig.savefig(FIGURES / "resnet_01_filters_and_feature_maps.png")
show_figure()


# %% [markdown]
# Early (`layer1`, 56×56) maps still look like the photo: edges and textures. Deeper maps (`layer3`,
# 14×14) are coarse "where is pattern X?" maps. These ImageNet features were never trained on cracks;
# whether they are useful anyway is exactly what experiment A measures.


# %% [markdown]
# ## 3. How the models were trained
#
# Training runs from the command line so it can't be interrupted by an interactive session (logs in `results/logs/`):
#
# ```bash
# .venv/bin/python -m classification.train classification/configs/binary_frozen_lr1e-3.json classification/configs/binary_finetune_lr1e-4.json ...
# ```
#
# The heart of `classification/train.py`, the five lines every PyTorch training loop has:


# %%
print(inspect.getsource(train_one_epoch))


# %% [markdown]
# Design decisions (all in `classification/configs/*.json`):
#
# | setting | value | why |
# |---|---|---|
# | loss | `BCEWithLogitsLoss(pos_weight = #neg / #pos ≈ 3.0)` | binary task, one logit; the weight stops the model ignoring the rarer crack class |
# | optimizer | **AdamW** (Adam + weight decay 1e-4) | adapts each weight's step size automatically; robust default |
# | A: frozen | head only, learning rate ∈ {1e-3, 3e-4, 1e-4}, up to 40 epochs | a single linear layer tolerates large steps |
# | B: fine-tune | backbone lr ∈ {3e-4, 1e-4, 3e-5}, head lr = 10× backbone, up to 12 epochs | pretrained weights are already good: small steps for them, larger steps for the new random head |
# | early stopping | stop after 3 (A: 6) epochs without val-F1 improvement; keep the best epoch | prevents training into overfitting |
# | batch size | 32 | fits easily in memory; enough photos for stable BatchNorm statistics |
# | seed | 42 | same shuffling every run (MPS GPU maths is not bit-exact, so runs can still differ slightly) |
#
# **Experiment A shortcut:** a frozen backbone gives the same 512 features for a photo every epoch, so
# we compute them once (`results/features/resnet18_embeddings_224.npz`) and train the head on those.
# This is mathematically the same as running the frozen network every epoch, only much faster (no augmentation).


# %% [markdown]
# ## 4. Learning-rate comparison (chosen on validation F1 only)


# %%
summaries = [json.loads(p.read_text()) for p in sorted(METRICS.glob("binary_*_summary.json"))]
runs = pd.DataFrame([{
    "run": s["name"], "strategy": s["config"]["strategy"], "image size": s["config"]["image_size"],
    "augment": s["config"].get("augment", True) if s["config"]["strategy"] == "finetune" else "none",
    "lr (backbone)": s["config"]["lr"] if s["config"]["strategy"] == "finetune" else "frozen",
    "lr (head)": s["config"].get("head_lr", s["config"]["lr"]), "best epoch": s["best_epoch"],
    "epochs run": s["epochs_run"], "val F1": s["best_val_f1"], "train seconds": s["train_seconds"],
    "weights trained": s["parameters_trained"]} for s in summaries])
runs.to_csv(METRICS / "binary_runs.csv", index=False)
print(f"Total GPU training time for these {len(runs)} runs: {runs['train seconds'].sum() / 60:.1f} minutes")
print(runs.round(3))


# %%
histories = {r: pd.read_csv(PROJECT / "results" / "logs" / f"{r}_history.csv") for r in runs["run"]}
groups = [("A: frozen backbone (head only)", runs[runs.strategy == "frozen"]["run"]),
          ("B: fine-tuning (all layers)", runs[runs.strategy == "finetune"]["run"])]
fig, axes = plt.subplots(2, 3, figsize=(17, 8))
for row, (title, names) in enumerate(groups):
    for name in names:
        plot_history(axes[row], histories[name], name.replace("binary_", ""))
    axes[row, 0].set_title(f"{title}: loss (dashed = train)")
    axes[row, 1].set_title("accuracy (dashed = train)")
    axes[row, 2].set_title("validation F1 (threshold 0.5)")
    axes[row, 0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIGURES / "resnet_02_learning_curves.png")
show_figure()


# %% [markdown]
# **How to read the curves.**
# * **Frozen (top):** train and val loss stay close together and level off; F1 plateaus. Only 513 weights
#   learn, so the model *cannot* memorise the training photos, but it is also limited by ImageNet features.
# * **Fine-tuning (bottom):** *training* loss keeps falling (training accuracy approaches 90%+), but
#   **validation loss rises after the first one or two epochs**. That is the textbook signature of
#   **overfitting**: 11 million weights memorise 5,893 photos (including their label noise) instead of
#   learning what generalises. Early stopping keeps the best epoch.
# * **Learning rate:** the largest backbone rate (3e-4) damages the pretrained features fastest. Smaller rates
#   change them more gently.


# %% [markdown]
# ## 5. Evaluate the chosen models on validation and test


# %%
def best_run(mask):
    r = runs[mask].sort_values("val F1", ascending=False).iloc[0]
    return r["run"]

improvement = (runs["image size"] != 224) | (runs["augment"] == "strong")   # the extra experiment
chosen = {"Frozen ResNet-18": best_run(runs.strategy == "frozen"),
          "Fine-tuned ResNet-18": best_run((runs.strategy == "finetune") & ~improvement)}
if improvement.any():
    chosen["Fine-tuned ResNet-18 (384 px + strong aug)"] = best_run(improvement)
print(chosen)

@torch.no_grad()
def checkpoint_probs(run, part):
    model, meta = load_checkpoint(PROJECT / "results" / "checkpoints" / f"{run}.pt", device)
    loader = make_loader(parts[part], ["Crack"], batch_size=64, image_size=meta["image_size"], num_workers=WORKERS)
    _, p, _ = predict_loader(model, loader, device)
    return p.ravel(), meta

nn_probs, metas = {}, {}
for label, run in chosen.items():
    for part in ["val", "test"]:
        nn_probs[(label, part)], metas[label] = checkpoint_probs(run, part)


# %%
classical = pd.read_csv(METRICS / "classical_results.csv")
classical_probs = pd.read_csv(METRICS / "classical_test_probabilities.csv")
y = {p: parts[p]["Crack"].astype(int).to_numpy() for p in parts}
rows = classical.to_dict("records")
for label, run in chosen.items():
    s = next(s for s in summaries if s["name"] == run)
    for part in ["val", "test"]:
        rows.append({"model": label, "subset": part, **binary_metrics(y[part], nn_probs[(label, part)]),
                     "train_seconds": s["train_seconds"]})
comparison = pd.DataFrame(rows)
comparison.to_csv(METRICS / "binary_comparison.csv", index=False)
show = ["model", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "train_seconds"]
print("VALIDATION (used to make choices)")
print(comparison[comparison.subset == "val"][show].round(3))
print("TEST = official validation split (held out; final numbers)")
print(comparison[comparison.subset == "test"][show].round(3))


# %%
test_rows = comparison[comparison.subset == "test"].reset_index(drop=True)
fig, axes = plt.subplots(1, len(test_rows), figsize=(3.6 * len(test_rows), 3.6))
for ax, (_, r) in zip(axes, test_rows.iterrows()):
    plot_confusion(ax, r, f"{r['model']}\nF1 {r['f1']:.2f}")
fig.tight_layout()
fig.savefig(FIGURES / "resnet_03_confusion_matrices_test.png")
show_figure()

curves = {"Logistic regression": classical_probs["Logistic regression"].to_numpy(),
          "Random forest": classical_probs["Random forest"].to_numpy(),
          **{label: nn_probs[(label, "test")] for label in chosen}}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, p in curves.items():
    fpr, tpr, _ = roc_curve(y["test"], p)
    prec, rec, _ = precision_recall_curve(y["test"], p)
    axes[0].plot(fpr, tpr, label=name)
    axes[1].plot(rec, prec, label=name)
axes[0].plot([0, 1], [0, 1], "k:")
axes[1].axhline(y["test"].mean(), color="k", ls=":", label="random guessing")
axes[0].set(xlabel="false-positive rate", ylabel="recall", title="ROC (test)")
axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall (test)")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "resnet_04_roc_pr_test.png")
show_figure()


# %% [markdown]
# ### Two robustness checks
#
# 1. **Threshold.** Everything above uses the plain rule "crack if P ≥ 0.5". The training script also
#    found the F1-best threshold on **validation** (stored in the checkpoint). Applying that
#    val-chosen threshold to test is legitimate (no test information used).
# 2. **Possible near-duplicates.** The EDA found 37 test photos whose fingerprint is within 4 bits of a
#    train/val photo. Removing them shows whether they inflate the test score.


# %%
h = np.array([int(v, 16) for v in df["dhash"]], dtype=np.uint64)
seen = df["subset"].isin(["train", "val"]).to_numpy()
near = (np.bitwise_count(h[seen][:, None] ^ h[(df.subset == "test").to_numpy()][None, :]) <= 4).any(0)
checks = []
for label in chosen:
    p, t = nn_probs[(label, "test")], metas[label]["val_tuned_thresholds"][0]
    checks.append({"model": label, "test F1 @0.5": binary_metrics(y["test"], p)["f1"],
                   "val-chosen threshold": t, "test F1 @val threshold": binary_metrics(y["test"], p, t)["f1"],
                   f"test F1 @0.5 without {near.sum()} look-alikes": binary_metrics(y["test"][~near], p[~near])["f1"]})
print(pd.DataFrame(checks).round(3))


# %% [markdown]
# ## 6. Error analysis of the best fine-tuned model


# %%
best_label = max(chosen, key=lambda k: comparison[(comparison.model == k) & (comparison.subset == "val")]["f1"].iloc[0])
print("analysing:", best_label)
test = parts["test"].copy()
test["p"] = nn_probs[(best_label, "test")]
test["pred"] = (test["p"] >= 0.5).astype(int)
root_json = lambda r: Path(r["image_path"].replace("/images/", "/annotations/").replace(".jpg", ".json"))

def show(ax, r):
    ann = json.loads(root_json(r).read_text())
    size = 400
    ax.imshow(load_image(r["image_path"], size))
    for s in ann["shapes"]:
        if s["label"] in ("Crack", "ACrack"):
            pts = [(x * size / ann["imageWidth"], yy * size / ann["imageHeight"]) for x, yy in s["points"]]
            ax.add_patch(Polygon(pts, closed=True, fill=False, lw=1.5, edgecolor="red" if s["label"] == "Crack" else "cyan"))
    ax.set_title(f"P(crack)={r['p']:.2f}  true={int(r['Crack'])}\n{r['labels'][:40]}", fontsize=8)
    ax.axis("off")

fp = test[(test.pred == 1) & (test.Crack == 0)].sort_values("p", ascending=False).head(6)
fn = test[(test.pred == 0) & (test.Crack == 1)].sort_values("p").head(6)
fig, axes = plt.subplots(2, 6, figsize=(20, 7.5))
for ax, (_, r) in zip(axes[0], fp.iterrows()):
    show(ax, r)
for ax, (_, r) in zip(axes[1], fn.iterrows()):
    show(ax, r)
axes[0, 0].text(-0.1, 0.5, "most confident\nFALSE POSITIVES", transform=axes[0, 0].transAxes, rotation=90, va="center")
axes[1, 0].text(-0.1, 0.5, "most confident\nFALSE NEGATIVES", transform=axes[1, 0].transAxes, rotation=90, va="center")
fig.suptitle("Test errors (red outline = annotated Crack, cyan = ACrack)")
fig.tight_layout()
fig.savefig(FIGURES / "resnet_05_error_gallery.png")
show_figure()


# %% [markdown]
# Looking at the gallery leads to **hypotheses** (things we *see*, not yet measured): false positives
# are often joints, formwork lines, edges of spalling, stains or shadows that look like dark lines, and some
# may be real cracks nobody outlined (label noise). False negatives are often tiny or faint cracks in a
# large photo. The next cells **measure** what can be measured.


# %%
pos = test[test.Crack == 1].copy()
pos["size bin"] = pd.qcut(pos["crack_area_frac"], 4, labels=["smallest 25%", "25-50%", "50-75%", "largest 25%"])
by_size = pos.groupby("size bin", observed=True).agg(photos=("p", "size"), recall=("pred", "mean"),
                                                     median_area_percent=("crack_area_frac", lambda s: 100 * s.median()))
neg = test[test.Crack == 0].copy()
neg_groups = {"no other damage outlined": neg[neg[["Spalling", "Rust", "Weathering", "Cavity", "Efflorescence", "ACrack"]].sum(axis=1) == 0],
              "has Spalling": neg[neg.Spalling == 1], "has Weathering": neg[neg.Weathering == 1],
              "has ACrack (alligator crack)": neg[neg.ACrack == 1], "has JTape / EJoint": neg[(neg.JTape == 1) | (neg.EJoint == 1)]}
fp_rate = pd.DataFrame({k: {"photos": len(v), "false-positive rate": v["pred"].mean()} for k, v in neg_groups.items()}).T
print(by_size.round(3))
print(fp_rate.round(3))


# %% [markdown]
# **Measured findings** (test set, fine-tuned ResNet-18 selected on validation):
#
# * **Small cracks are missed more often.** Recall is **52%** for the smallest quarter of cracks (median
#   0.15% of the photo) and rises steadily to **78%** for the largest quarter (median 2.7%). The
#   "thin/small cracks are missed" hypothesis is **supported by the data**.
# * **False positives depend on context.** A no-crack photo with no other major damage is wrongly flagged
#   **16%** of the time; with `Spalling` **40%**, with joints/joint tape **37%**, with `ACrack` **47%**. The
#   model reacts to crack-*like* structures and damaged-looking surfaces (the co-occurrence risk from the
#   EDA). Flagging an alligator crack as "crack" is arguably *reasonable*; it only counts as an error
#   because we defined y as exactly `Crack`.
#
# **Hypotheses we can't measure with these labels:**
# * *Shadows mistaken for cracks.* There is no "shadow" label; the gallery suggests it, but proving it
#   would need a labelled set of shadow images.
# * *Label noise.* Some false positives may be real but unannotated cracks; only re-annotation can tell.
# * **Domain shift.** DACL10K photos come from many bridges and cameras, mostly taken by hand at close
#   range. UGV RealSense frames will have a different resolution, viewing distance, motion blur and
#   lighting. **Nothing here measures performance on UGV images**; that needs a labelled UGV test set.


# %% [markdown]
# ## 7. Conclusions
#
# * All learned models beat the majority baseline (F1 0). The CNNs clearly beat the handcrafted-feature
#   models on every ranking metric (test ROC-AUC 0.73–0.79 vs 0.60–0.63): **learned features matter**.
# * Fine-tuning beat the frozen backbone, and smaller backbone learning rates worked better (3e-5 > 1e-4 > 3e-4).
# * Fine-tuning overfits within 1–3 epochs on 5,893 photos; early stopping is essential.
# * **Model selection was done on validation.** By that rule the chosen model is the 224-px fine-tuned
#   ResNet-18 (val F1 0.529, test F1 0.528). The 384-px + strong-augmentation run had almost the same val
#   F1 (0.526) but a higher **test** F1 (0.568, PR-AUC 0.613). We must not switch to it *because* of the
#   test score; that would be selecting on the test set. The honest reading: the two are tied on
#   validation; the 384-px model looks promising, and confirming it needs repeated runs (several seeds) or
#   a fresh test set. It also took 11× longer to train.
# * Removing the 37 test look-alike photos changes test F1 by ≤ 0.002, so near-duplicate leakage does
#   not explain the scores. Using the val-chosen threshold instead of 0.5 did not help on test.
# * Exact `Crack` at image level is a hard, noisy target: cracks are tiny, co-occur with other damage, and the
#   labels are incomplete. All numbers are in `results/metrics/binary_comparison.csv`; figures are in `results/figures/resnet_*`.
# * Ideas to improve the model (resolution, augmentation, tiling, segmentation labels) are listed in `README.md`.
#
# **Next:** `classification/scripts/04_multilabel_classification.py`, which predicts all 19 classes at once.
