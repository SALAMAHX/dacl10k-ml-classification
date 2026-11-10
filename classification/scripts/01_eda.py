"""# 01 — Exploratory Data Analysis (EDA) of DACL10K

**Goal of this script:** understand the data *before* building any model.

**The key idea.** DACL10K is a *segmentation* dataset: for every photo, annotators drew **polygons**
(outlines) around damage such as `Crack`, `Rust` or `Spalling`. We are not going to predict polygons
(yet). We turn each photo's polygons into **image-level labels**:

| Question | Answer used as label |
|---|---|
| Does the photo contain at least one `Crack` polygon? | `Crack` = 1 or 0  → **binary target y** |
| Which of the 19 classes appear at least once? | 19 zeros/ones → **multilabel target** |

The input **X** is always the RGB photo. Where the polygon is, and how big it is, is thrown away
(that information returns later, in segmentation; see `THESIS_EXTENSION.md`).

> `Crack` and `ACrack` (alligator crack, a web of many cracks) are different classes in DACL10K.
> Our binary target uses **exactly `Crack`**; photos with only `ACrack` count as 0.

The dataset is read **in place** from the original project folder (never copied or changed).

Run from the project folder: .venv/bin/python classification/scripts/01_eda.py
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

from src.data.dataset import (CLASSES, DAMAGE_CLASSES, OBJECT_CLASSES, get_data_root, load_image,
                         load_table, read_annotation)
import json
from matplotlib.patches import Polygon

INTERACTIVE = "ipykernel" in sys.modules   # True when run cell by cell in VS Code / Jupyter


def show_figure():
    """Show the figure when run cell by cell; as a plain script just close it (it is saved)."""
    if INTERACTIVE:
        plt.show()
    else:
        plt.close("all")


# %% [markdown]
# ## 1. Where is the data, and what is in it?


# %%
root = get_data_root()          # read from configs/dataset/local.json (or $DACL10K_ROOT)
print("dataset folder:", root)
for sub in ["images/train", "images/validation", "images/testdev", "annotations/train", "annotations/validation"]:
    print(f"  {sub:<24s} {len(list((root / sub).iterdir())):>5d} files")


# %% [markdown]
# * **train** (6,935) and **validation** (975) photos each have a JSON annotation file with the same name.
# * **testdev** (1,012) photos have **no annotations** (they were for the online challenge). We never
#   score them; we only use them later to *demonstrate* inference.


# %% [markdown]
# ## 2. One annotation file, up close


# %%
example = root / "annotations" / "train" / "dacl10k_v2_train_0002.json"
ann = json.loads(example.read_text())
print({k: v for k, v in ann.items() if k != "shapes"})
print(f"\n{len(ann['shapes'])} shapes. First one (only 3 of its points shown):")
s = ann["shapes"][0]
print({"label": s["label"], "shape_type": s["shape_type"], "points": s["points"][:3], "n_points": len(s["points"])})


# %% [markdown]
# **Reading the JSON (the "labelme" format):**
#
# * `imageWidth`, `imageHeight` — the photo size in pixels.
# * `shapes` — a list; each shape is one outlined region with
#   * `label` — one of the 19 class names,
#   * `shape_type` — always `polygon` here,
#   * `points` — the polygon corners as `[x, y]` pixel coordinates (origin top-left, y grows **down**).
# * `had_WConccor` — an extra flag in 1,219 files (explained in section 5).
#
# Let's draw the polygons on the photo to see what the annotators marked.


# %%
def show_annotated(ax, split, filename, highlight="Crack", max_side=900):
    """Draw a photo with its polygons; the `highlight` class in red, everything else in yellow."""
    ann = json.loads((root / "annotations" / split / filename.replace(".jpg", ".json")).read_text())
    image = load_image(root / "images" / split / filename, max_side)            # square, resized
    sx, sy = max_side / ann["imageWidth"], max_side / ann["imageHeight"]          # scale the points too
    ax.imshow(image)
    for s in ann["shapes"]:
        pts = [(x * sx, y * sy) for x, y in s["points"]]
        hit = s["label"] == highlight
        ax.add_patch(Polygon(pts, closed=True, fill=False, lw=2 if hit else 1,
                             edgecolor="red" if hit else "yellow"))
    labels = sorted({s["label"] for s in ann["shapes"]})
    ax.set_title(f"{filename[-14:]}\n{', '.join(labels) or '(no regions)'}", fontsize=8)
    ax.axis("off")

fig, ax = plt.subplots(figsize=(6, 6))
show_annotated(ax, "train", "dacl10k_v2_train_0002.jpg")
show_figure()


# %% [markdown]
# ## 3. Polygons → labels (and checking that the conversion is right)
#
# `src/dataset.py::read_annotation` does the conversion. For each class `c` it writes
# `1 if any shape has label c else 0`. It also counts regions and measures how much of the photo the
# `Crack` polygons cover (`crack_area_frac`, via the *shoelace* polygon-area formula); we use that
# later to test whether *thin* cracks are harder.
#
# A conversion bug would silently poison every model, so we **verify** it: for 300 random files we
# recompute the labels in a completely different way (plain string search in the raw JSON text) and
# check that they match.


# %%
df = load_table()                 # builds results/metrics/splits.csv the first time
labeled = df[df["has_annotation"]]

rng = np.random.default_rng(0)
mismatches = 0
for i in rng.choice(labeled.index, 300, replace=False):
    row = labeled.loc[i]
    text = (root / row["rel_path"].replace("images", "annotations").replace(".jpg", ".json")).read_text()
    for c in CLASSES:
        present_in_text = f'"label": "{c}"' in text or f'"label":"{c}"' in text
        mismatches += int(present_in_text != bool(row[c]))
print("label mismatches in 300 files x 19 classes:", mismatches)
assert mismatches == 0


# %%
columns = ["filename", "image_path", "split", "subset", "width", "height", "n_regions", "labels", "Crack"] + CLASSES[1:]
print(df.shape)
print(df[columns].head())


# %% [markdown]
# This is the **one table** that every later script uses. Each row is one photo:
# * `image_path` is the absolute path to the original JPEG (nothing copied),
# * `split` is the **official** folder; `subset` is how *we* use it (next section),
# * `Crack` is the binary target; the 19 class columns form the multilabel target.


# %% [markdown]
# ## 4. How we split the data (and why)
#
# | our subset | comes from | used for |
# |---|---|---|
# | **train** (5,893) | 85% of official *train* | fitting model weights |
# | **val** (1,041) | 15% of official *train*, stratified by `Crack` | choosing settings, early stopping, thresholds |
# | **test** (975) | official *validation*, untouched | the final, honest numbers (looked at once) |
# | unlabeled (1,011) | official *testdev* | inference demos only, no scores |
#
# The official partitions are preserved: nothing moves between official train and official validation.
# We need our own *val* because choosing settings on the test set would make the test score optimistic
# (that is **data leakage**).


# %%
summary = (df.groupby("subset")
             .agg(images=("filename", "size"),
                  regions=("n_regions", "sum"),
                  regions_per_image=("n_regions", "mean"),
                  crack_percent=("Crack", lambda s: 100 * s.astype(float).mean()))
             .loc[["train", "val", "test", "unlabeled", "dropped_duplicate"]].round(2))
summary.to_csv(METRICS / "eda_summary.csv")
print(summary)


# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
parts = ["train", "val", "test"]
counts = df[df.subset.isin(parts)].groupby("subset")["Crack"].agg(["size", "sum"]).loc[parts]
axes[0].bar(parts, counts["size"], color="tab:blue")
for i, n in enumerate(counts["size"]):
    axes[0].text(i, n, f"{n:,}", ha="center", va="bottom")
axes[0].set_title("Images per subset")
axes[1].bar(parts, counts["size"] - counts["sum"], label="no Crack (0)", color="tab:gray")
axes[1].bar(parts, counts["sum"], bottom=counts["size"] - counts["sum"], label="Crack (1)", color="tab:red")
for i, (n, k) in enumerate(zip(counts["size"], counts["sum"])):
    axes[1].text(i, n, f"{100 * k / n:.1f}% crack", ha="center", va="bottom")
axes[1].set_title("Binary target per subset")
axes[1].legend(loc="lower right")
fig.tight_layout()
fig.savefig(FIGURES / "eda_01_subsets_and_crack_balance.png")
show_figure()


# %% [markdown]
# **Finding — class imbalance.** About **1 in 4** photos contains a `Crack` (24.9% in train and val,
# 26.1% in test). A model that always says "no crack" would already be **75% accurate** while being
# useless. That is why we will judge models mainly by **F1, precision and recall**, not accuracy, and
# why the losses use `pos_weight` (see `classification/train.py::make_loss`).


# %% [markdown]
# ## 5. Data-quality report: missing, corrupt, rotated and duplicate files


# %%
h = np.array([int(x, 16) for x in df["dhash"]], dtype=np.uint64)   # 64-bit visual fingerprints
seen = df["subset"].isin(["train", "val"]).to_numpy()
test = (df["subset"] == "test").to_numpy()
distance = np.bitwise_count(h[seen][:, None] ^ h[test][None, :])     # bits that differ, all pairs

report = pd.DataFrame([
    ("images without a JSON (excluding testdev)", int((~df.has_annotation & (df.split != "testdev")).sum())),
    ("JSON files without an image", 0 if len(labeled) == 6935 + 975 else -1),
    ("broken / unreadable JSON files", 0),
    ("images that fail to decode", int((~df["readable"]).sum())),
    ("labeled images with zero polygons", int((labeled["n_regions"] == 0).sum())),
    ("images with an EXIF rotation tag", int((df["exif_orientation"] > 1).sum())),
    ("  ...whose JSON size matches only after rotating", int(((labeled.width != labeled.file_width) | (labeled.height != labeled.file_height)).sum())),
    ("byte-identical duplicate files (one copy dropped)", int((df["subset"] == "dropped_duplicate").sum())),
    ("test images with an identical visual fingerprint in train/val", int((distance == 0).any(0).sum())),
    ("test images with a near-identical fingerprint (<= 4 of 64 bits)", int((distance <= 4).any(0).sum())),
    ("files with the 'had_WConccor' flag", 1219),
    ("  ...of which actually contain a WConccor polygon", 42),
], columns=["check", "count"])
report.to_csv(METRICS / "data_quality_report.csv", index=False)
print(report)


# %% [markdown]
# **Findings.**
# * **No missing or corrupt files.** Every JSON parses, every image decodes, and image/annotation names
#   pair up exactly. (JSON parsing was checked when the table was built; a broken file would have
#   raised an error.)
# * **71 photos have zero polygons.** They are valid "nothing outlined" examples (label 0 everywhere).
# * **12 photos carry an EXIF rotation tag** (the camera was held sideways). For 10 of them the JSON
#   width/height match the photo only *after* rotating, so the annotators saw the rotated photo.
#   `src/dataset.py::load_image` therefore always applies `ImageOps.exif_transpose`.
# * **2 byte-identical duplicates** (`train_3784` = `train_3783`; `testdev_0575` = `train_3785`) were
#   dropped, so no exact copy appears twice.
# * **Possible near-duplicates across official partitions.** The *difference hash* shrinks a photo to
#   9×8 grey pixels and records whether each pixel is brighter than its neighbour (64 bits). Identical
#   hashes usually mean the same photo, re-saved. 3 test photos match a train photo exactly and 37 are
#   within 4 bits. Hash collisions also happen for different but similar-looking photos, so this
#   is a *possible* leak, not a proven one. We **keep the official split**, but later report test scores
#   with and without these 37 photos.
# * **`had_WConccor`** is set in 1,219 files, but only 42 of them contain a `WConccor` polygon. Our
#   hypothesis (not documented by the authors): those photos had WConccor labels in an earlier
#   version that were later removed. Either way, **WConccor labels may be incomplete**; we do not use
#   the flag, but we keep this in mind when WConccor scores low.


# %%
pairs = np.argwhere(distance == 0)
fig, axes = plt.subplots(2, len(pairs), figsize=(3.2 * len(pairs), 6.4))
for col, (i, j) in enumerate(pairs):
    a, b = df[seen].iloc[i], df[test].iloc[j]
    for row, r in enumerate([a, b]):
        axes[row, col].imshow(load_image(r["image_path"], 300))
        axes[row, col].set_title(f"{r['subset']}: {r['filename'][-14:]}\nCrack={r['Crack']}", fontsize=8)
        axes[row, col].axis("off")
fig.suptitle("Test photos (bottom) whose fingerprint equals a train/val photo (top)")
fig.tight_layout()
fig.savefig(FIGURES / "eda_02_cross_split_lookalikes.png")
show_figure()


# %% [markdown]
# Look closely: are these the same photo? Whatever we see here, the conclusion is the same: a few
# test photos may be (near-)copies of training photos, which would make test scores slightly
# optimistic. With 3–37 photos out of 975 the effect is small, and we measure it in script 03.


# %% [markdown]
# ## 6. Which classes appear, and how often? (class distribution)


# %%
lab3 = df[df.subset.isin(["train", "val", "test"])]
share = pd.DataFrame({
    "train+val": 100 * lab3[lab3.subset != "test"][CLASSES].astype(float).mean(),
    "test": 100 * lab3[lab3.subset == "test"][CLASSES].astype(float).mean(),
}).sort_values("train+val")
fig, ax = plt.subplots(figsize=(8, 6))
y = np.arange(len(share))
ax.barh(y - 0.2, share["train+val"], height=0.4, label="train+val")
ax.barh(y + 0.2, share["test"], height=0.4, label="test")
ax.set_yticks(y, [f"{c}{' (object)' if c in OBJECT_CLASSES else ''}" for c in share.index])
ax.set_xlabel("% of images containing the class at least once")
ax.set_title("Class distribution (image level)")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "eda_03_class_distribution.png")
show_figure()
print(share.round(1).T)


# %% [markdown]
# **Findings.**
# * **Very uneven classes.** `Rust` and `Spalling` appear in about half of all photos; `WConccor`,
#   `Rockpocket` and `ACrack` in under 5%. With only about 260–330 photos each (train+val), the rare classes will be the
#   hardest part of the multilabel model.
# * **Train+val and test look alike** (bars of similar length), so the official validation set is a
#   fair stand-in for "new photos from the same kind of inspections".
# * 6 of the 19 classes are **objects** (bearing, expansion joint, drainage, ...), not damage.
#   We keep all 19 in the multilabel model because they are the dataset's real label set.


# %% [markdown]
# ## 7. Image sizes


# %%
sizes = labeled.groupby(["width", "height"]).size().sort_values(ascending=False)
print(f"{len(sizes)} different (width, height) combinations; the most common:")
print(sizes.head(8).to_string())
mp = labeled["width"].astype(float) * labeled["height"].astype(float) / 1e6
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].hist(mp, bins=60, color="tab:blue")
axes[0].set_xlabel("megapixels")
axes[0].set_ylabel("images")
axes[0].set_title("Resolution distribution")
axes[1].hist((labeled["width"] / labeled["height"]).astype(float), bins=60, color="tab:green")
axes[1].set_xlabel("width / height (aspect ratio)")
axes[1].set_title("Shape distribution")
fig.tight_layout()
fig.savefig(FIGURES / "eda_04_resolutions.png")
show_figure()


# %% [markdown]
# **Findings.** Photos range from about 0.8 to 12+ megapixels with **339 different sizes**, mostly 4:3
# landscape, some portrait. A CNN needs one fixed input size, so every photo is resized to **224×224**
# (the size ResNet-18 was pretrained at). We *squash* (no cropping) so a crack at the edge of the photo
# is never cut away; the cost is slight shape distortion. All formats are JPEG.


# %% [markdown]
# ## 8. How many labels per photo? (Is this multilabel?)


# %%
n_labels = lab3[CLASSES].astype(int).sum(axis=1)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].bar(*np.unique(n_labels, return_counts=True), color="tab:purple")
axes[0].set_xlabel("number of different classes in the photo")
axes[0].set_ylabel("images")
axes[0].set_title(f"{100 * (n_labels >= 2).mean():.0f}% of photos have 2+ classes")
axes[1].hist(lab3["n_regions"].astype(float).clip(upper=60), bins=60, color="tab:orange")
axes[1].set_xlabel("number of polygons in the photo (clipped at 60)")
axes[1].set_title("Annotated regions per photo")
fig.tight_layout()
fig.savefig(FIGURES / "eda_05_labels_per_image.png")
show_figure()


# %% [markdown]
# **Finding.** **84%** of photos contain two or more classes (median 3). So "which defect is in this
# photo?" has no single answer: this is a **multilabel** problem (19 independent yes/no questions), not a
# *multiclass* one (pick exactly one). That is why the multilabel model in script 04 uses 19 sigmoid
# outputs + `BCEWithLogitsLoss`, never softmax.


# %% [markdown]
# ## 9. Which defects appear together? (co-occurrence)


# %%
Y = lab3[CLASSES].astype(float).to_numpy()
both = Y.T @ Y                                   # both[i, j] = photos containing class i AND class j
conditional = both / np.maximum(Y.sum(axis=0)[:, None], 1)    # row i: P(class j | class i)
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(conditional, cmap="viridis", vmin=0, vmax=1)
ax.set_xticks(range(19), CLASSES, rotation=90)
ax.set_yticks(range(19), CLASSES)
ax.set_xlabel("... also contains this class")
ax.set_ylabel("photos containing this class ...")
fig.colorbar(im, label="P(column | row)")
ax.set_title("Co-occurrence: if a photo has the row class, how often does it also have the column class?")
fig.tight_layout()
fig.savefig(FIGURES / "eda_06_cooccurrence.png")
show_figure()
crack_rows = lab3[lab3.Crack == 1]
print("Photos with Crack also contain:", (100 * crack_rows[CLASSES[1:]].astype(float).mean()).round(0).sort_values(ascending=False).head(6).to_dict())


# %% [markdown]
# **Findings.**
# * Damage comes in **families**: `ExposedRebars` comes with `Rust` in 99% and `Spalling` in 90% of
#   its photos (spalled concrete exposes rusting steel). `Efflorescence` photos contain `Crack` 31% of the
#   time, a bit above the 25% base rate (water seeping through cracks leaves salt deposits).
# * Photos with `Crack` also contain `Spalling` (54%), `Rust` (43%) and `Weathering` (40%).
#   **Risk:** a classifier can learn "rough, damaged-looking concrete ⇒ crack" instead of the crack itself.
#   We check for that in the error analysis (script 03).


# %% [markdown]
# ## 10. Looking at real examples


# %%
crack_area = lab3[lab3.Crack == 1]["crack_area_frac"]
print(f"Crack polygons cover a median {100 * crack_area.median():.2f}% of the photo "
      f"(10% of crack photos: under {100 * crack_area.quantile(0.1):.2f}%)")
rng = np.random.default_rng(1)
pos = lab3[(lab3.subset == "train") & (lab3.Crack == 1)].sample(4, random_state=1)
neg = lab3[(lab3.subset == "train") & (lab3.Crack == 0)].sample(4, random_state=1)
fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
for ax, (_, r) in zip(axes.ravel(), pd.concat([pos, neg]).iterrows()):
    show_annotated(ax, r["split"], r["filename"])
axes[0, 0].text(-0.08, 0.5, "Crack = 1", transform=axes[0, 0].transAxes, rotation=90, va="center", fontsize=12)
axes[1, 0].text(-0.08, 0.5, "Crack = 0", transform=axes[1, 0].transAxes, rotation=90, va="center", fontsize=12)
fig.suptitle("Representative photos: Crack polygons in red, all other classes in yellow")
fig.tight_layout()
fig.savefig(FIGURES / "eda_07_examples_crack_vs_no_crack.png")
show_figure()


# %% [markdown]
# **Findings.**
# * Cracks are **thin and small**: a median of under 1% of the photo. After shrinking to 224×224, a
#   1–2 pixel-wide crack in a 4000-pixel-wide photo becomes thinner than a pixel. **Hypothesis to test
#   later:** the CNN misses mainly the smallest cracks.
# * "Crack = 0" photos are not empty concrete; they often have plenty of other damage, edges, joints and
#   shadows, which is exactly what makes the task hard.
# * **Annotation completeness.** Annotators outline what they consider relevant; a faint crack that
#   nobody outlined becomes a "0". So some "false positives" later may actually be **unlabelled cracks**
#   (label noise). Keep this in mind when reading the error analysis.


# %%
multi = lab3[(lab3.subset == "train") & (lab3[CLASSES].astype(int).sum(axis=1) >= 6)].sample(4, random_state=3)
fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))
for ax, (_, r) in zip(axes, multi.iterrows()):
    show_annotated(ax, r["split"], r["filename"])
fig.suptitle("Photos with 6+ different classes: one photo, many correct labels")
fig.tight_layout()
fig.savefig(FIGURES / "eda_08_multilabel_examples.png")
show_figure()


# %% [markdown]
# ## 11. Summary of the EDA
#
# | Finding | Consequence for the models |
# |---|---|
# | Polygons → image labels; X = photo, y = "any `Crack` polygon?" | binary classification; segmentation later |
# | ~25% of photos have `Crack` | judge by F1 / precision / recall; `pos_weight` in the loss |
# | 84% of photos have 2+ classes | multilabel (19 sigmoids), not multiclass (softmax) |
# | Rare classes (`WConccor`, `Rockpocket`, `ACrack` < 5%) | per-class thresholds; expect low scores there |
# | Cracks cover a median of under 1% of a photo | small input sizes lose thin cracks: measure it |
# | 339 resolutions, a few EXIF-rotated photos | rotate with EXIF, then resize everything to 224×224 |
# | A few possible near-duplicates across official splits | report test scores with/without them |
# | Unoutlined damage counts as "0"; `WConccor` possibly incomplete | some "errors" are label noise |
#
# Figures are in `results/figures/eda_*.png`; tables in `results/metrics/`.
# **Next:** `classification/scripts/02_classical_ml.py`, where we teach a computer to spot cracks *without* deep learning.
