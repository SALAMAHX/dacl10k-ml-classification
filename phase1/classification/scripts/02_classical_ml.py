"""# 02 — Classical machine learning: handcrafted features + scikit-learn

**Question:** can a computer spot `Crack` photos *without* deep learning?

Classical ML has two separate steps:

1. **We** (humans) decide which numbers describe a photo: the **features**.
2. A simple learner (logistic regression, random forest) finds the pattern linking those numbers to the label.

A CNN (script 03) merges both steps: it **learns its own features** from pixels. Comparing the two
shows how much that matters.

Models, from dumbest to smartest:

| model | idea |
|---|---|
| majority class | always answer the most common label ("no crack"); the floor every model must beat |
| logistic regression | a weighted sum of the features, squashed by a sigmoid into a probability |
| random forest | hundreds of decision trees, each asking yes/no questions about the features, voting together |

Run from the project folder: .venv/bin/python classification/scripts/02_classical_ml.py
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
import time
from skimage.feature import canny, hog
from skimage.filters import sobel
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.dataset import SEED, load_image, load_table
from classification.evaluate import binary_metrics, plot_confusion
from classification.features import FEATURE_SIZE, SIMPLE_FEATURE_NAMES, extract_features

df = load_table()
parts = {p: df[df.subset == p] for p in ["train", "val", "test"]}
print({p: len(d) for p, d in parts.items()})

INTERACTIVE = "ipykernel" in sys.modules   # True when run cell by cell in VS Code / Jupyter


def show_figure():
    """Show the figure when run cell by cell; as a plain script just close it (it is saved)."""
    if INTERACTIVE:
        plt.show()
    else:
        plt.close("all")


# %% [markdown]
# ## 1. What does each feature measure?
#
# Every photo is shrunk to **128×128 grey** (colour is dropped: cracks are dark *lines*, not a colour),
# then we compute (code: `classification/features.py::handcrafted_features`):
#
# | feature | how | why it might help |
# |---|---|---|
# | `grey_mean` | average brightness | cracks are dark, but so are shadows |
# | `grey_std` | brightness spread (contrast) | damaged surfaces are more varied |
# | `edge_density` | fraction of pixels on a **Canny** edge | a crack *is* an edge |
# | `edge_strength` | average **Sobel** gradient magnitude | how sharp the edges are |
# | **HOG** (1,764 numbers) | in each 16×16-pixel cell, a histogram of 9 edge *directions* | local shape: a long thin line has a strong single direction |
#
# Let's look at these on one crack photo.


# %%
example = parts["train"][parts["train"].Crack == 1].iloc[3]
grey = np.asarray(load_image(example["image_path"], FEATURE_SIZE).convert("L"), dtype=np.float32) / 255
_, hog_image = hog(grey, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), visualize=True)
panels = [(load_image(example["image_path"], 512), "photo"), (grey, "128x128 grey"),
          (sobel(grey), "Sobel gradient magnitude"), (canny(grey, sigma=2.0), "Canny edges"),
          (hog_image, "HOG (edge directions per cell)")]
fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))
for ax, (img, title) in zip(axes, panels):
    ax.imshow(img, cmap=None if title == "photo" else "gray")
    ax.set_title(title, fontsize=9)
    ax.axis("off")
fig.tight_layout()
fig.savefig(FIGURES / "classical_01_feature_examples.png")
show_figure()


# %% [markdown]
# Notice how the Canny edges include the crack **and** every joint, stain border and texture. The
# features cannot tell *which* edge is a crack; that is the weakness of handcrafted features.


# %% [markdown]
# ## 2. Extract the features for every labeled photo


# %%
labeled = pd.concat(parts.values())
start = time.time()
F_all = extract_features(labeled["image_path"].tolist(),
                         cache_path=PROJECT / "results" / "features" / "handcrafted_128.npy", n_jobs=4)
print(f"feature matrix: {F_all.shape} ({time.time() - start:.0f}s; cached for next time)")
offsets = np.cumsum([0] + [len(d) for d in parts.values()])
F = {p: F_all[offsets[i]:offsets[i + 1]] for i, p in enumerate(parts)}
y = {p: parts[p]["Crack"].astype(int).to_numpy() for p in parts}
print({p: F[p].shape for p in F})


# %% [markdown]
# **X** is now a table: one row per photo, 1,768 numbers per row. **y** is the 0/1 `Crack` column.
# Do the 4 simple features differ between crack and no-crack photos?


# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 3.2))
for k, (ax, name) in enumerate(zip(axes, SIMPLE_FEATURE_NAMES)):
    for label, color in [(0, "tab:gray"), (1, "tab:red")]:
        ax.hist(F["train"][y["train"] == label, k], bins=50, density=True, alpha=0.6, color=color,
                label="Crack" if label else "no Crack")
    ax.set_title(name)
axes[0].legend()
fig.tight_layout()
fig.savefig(FIGURES / "classical_02_simple_feature_distributions.png")
show_figure()


# %% [markdown]
# **Finding:** the red and grey distributions **overlap almost completely**. Brightness, contrast and the
# amount of edges barely separate crack from no-crack photos. We should expect weak classical models.


# %% [markdown]
# ## 3. Train the three models
#
# Rules we follow (these apply to every model in the project):
# * Fit on **train**; choose settings on **val**; touch **test** only once at the very end.
# * `StandardScaler` (rescale every feature to mean 0, std 1) is fitted on **train only**, otherwise
#   information about val/test would leak into the training step.
# * `class_weight="balanced"` makes a crack photo count about 3× as much as a no-crack photo in the
#   loss, the same idea as `pos_weight` in the neural networks.
# * Settings tried: logistic regression **C** (how strongly we discourage large weights; small C means a
#   simpler model) and random forest **min_samples_leaf** (how many photos each final leaf must
#   hold; larger means simpler trees).


# %%
def fit_and_time(model):
    start = time.time()
    model.fit(F["train"], y["train"])
    return model, time.time() - start

def val_f1(model):
    return binary_metrics(y["val"], model.predict_proba(F["val"])[:, 1])["f1"]

models, train_seconds, tuning = {}, {}, []

models["Majority class"], train_seconds["Majority class"] = fit_and_time(DummyClassifier(strategy="most_frequent"))

for C in [0.0001, 0.001, 0.01, 0.1]:
    m, s = fit_and_time(make_pipeline(StandardScaler(),
                                      LogisticRegression(C=C, class_weight="balanced", max_iter=3000)))
    tuning.append(("Logistic regression", f"C={C}", val_f1(m), s, m))

for leaf in [1, 5, 20]:
    m, s = fit_and_time(RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, max_features="sqrt",
                                               class_weight="balanced_subsample", n_jobs=4, random_state=SEED))
    tuning.append(("Random forest", f"min_samples_leaf={leaf}", val_f1(m), s, m))

tuning_table = pd.DataFrame(tuning, columns=["model", "setting", "val F1", "train s", "obj"])
for name, group in tuning_table.groupby("model"):
    best = group.loc[group["val F1"].idxmax()]
    models[name], train_seconds[name] = best["obj"], best["train s"]
    print(f"{name}: best {best['setting']} (val F1 {best['val F1']:.3f})")
print(tuning_table.drop(columns="obj").round(3))


# %% [markdown]
# ## 4. Evaluate: validation (used for choices) and test (final)


# %%
rows, probs = [], {}
for name, model in models.items():
    for part in ["val", "test"]:
        p = model.predict_proba(F[part])[:, 1]
        probs[(name, part)] = p
        rows.append({"model": name, "subset": part, **binary_metrics(y[part], p),
                     "train_seconds": round(train_seconds[name], 1)})
results = pd.DataFrame(rows)
results.to_csv(METRICS / "classical_results.csv", index=False)
pd.DataFrame({"filename": parts["test"]["filename"].to_numpy(), "Crack": y["test"],
              **{name: probs[(name, "test")] for name in models}}).to_csv(METRICS / "classical_test_probabilities.csv", index=False)
show = ["model", "subset", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "train_seconds"]
print(results[show].round(3))


# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, name in zip(axes, models):
    plot_confusion(ax, results[(results.model == name) & (results.subset == "test")].iloc[0], f"{name} (test)")
fig.tight_layout()
fig.savefig(FIGURES / "classical_03_confusion_matrices.png")
show_figure()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for name in ["Logistic regression", "Random forest"]:
    p = probs[(name, "test")]
    fpr, tpr, _ = roc_curve(y["test"], p)
    prec, rec, _ = precision_recall_curve(y["test"], p)
    axes[0].plot(fpr, tpr, label=name)
    axes[1].plot(rec, prec, label=name)
axes[0].plot([0, 1], [0, 1], "k:", label="random guessing")
axes[1].axhline(y["test"].mean(), color="k", ls=":", label="random guessing")
axes[0].set(xlabel="false-positive rate", ylabel="true-positive rate (recall)", title="ROC curve (test)")
axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall curve (test)")
for ax in axes:
    ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "classical_04_roc_pr_curves.png")
show_figure()


# %% [markdown]
# **How to read these numbers.**
# * **Majority class** reaches about 74% *accuracy* by never saying "crack", with **recall 0 and F1 0**. This is
#   why accuracy alone is misleading on imbalanced data.
# * **Precision** = of the photos we flagged as crack, how many really had one.
#   **Recall** = of the real crack photos, how many we found. **F1** is their harmonic mean.
# * **ROC-AUC** = probability that a random crack photo gets a higher score than a random no-crack photo
#   (0.5 = guessing, 1.0 = perfect). **PR-AUC** (average precision) is the area under the
#   precision–recall curve; guessing scores the positive rate (about 0.26), which makes it the more honest
#   summary when positives are rare. The majority model gives every photo the same score, so it cannot
#   rank and both AUCs are undefined (NaN).


# %%
rf = models["Random forest"]
importance = pd.Series(rf.feature_importances_)
simple = importance[:4].set_axis(SIMPLE_FEATURE_NAMES)
print("Random-forest importance of the 4 simple features:", simple.round(4).to_dict())
print(f"Total importance: simple features {simple.sum():.3f}, HOG features {importance[4:].sum():.3f} "
      f"(an average HOG number gets {importance[4:].mean():.5f})")


# %% [markdown]
# ## 5. Classical ML vs. CNN representation learning
#
# | | classical (this script) | CNN (script 03) |
# |---|---|---|
# | features | designed by us: brightness, edges, HOG | **learned** from the pixels by gradient descent |
# | what the features "know" | "there are edges here, pointing this way" | "this edge is thin, irregular and crack-like, unlike a joint" |
# | input | 128×128 grey, summarised into 1,768 numbers | 224×224 colour, all 150,528 numbers |
# | training | seconds on a CPU | minutes on a GPU |
# | interpretability | easy (we know what each feature is) | hard (features are millions of weights) |
#
# The handcrafted features respond to **every** edge: joints, formwork lines, stains, shadows,
# graffiti. A crack is one thin, irregular edge among many, and distinguishing it requires *context*:
# shape, continuity, surroundings. A CNN stacks many layers of learned filters, so later layers can
# represent exactly such combinations. That's the hypothesis script 03 tests.
#
# **Next:** `classification/scripts/03_resnet_binary.py`.
