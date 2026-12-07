"""Read-only audit of the DACL10K data as the segmentation code uses it.

Checks (all written to results/metrics/dataset_audit.json plus a few CSVs and figures):
  1. split sizes, annotation presence, label names, polygon sanity
  2. exact (md5) and near-duplicate (dhash) overlap between train / val / test
  3. per-class statistics and how often classes overlap on the same pixel
  4. whether polygons survive rasterisation at 512 px, and how far the 512-px mask is from a
     mask drawn at the original resolution
  5. a figure with photo, network input and ground-truth overlay for every class

Nothing is written to the dataset folder. Run (CPU only):   python scripts/audit_dataset.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import CLASSES, RESULTS, load_table                       # noqa: E402
from src.data.segmentation import CLASS_INDEX, annotation_path, cache_dir, polygons_to_masks  # noqa: E402

SEVEN = ["Crack", "ACrack", "Efflorescence", "Rust", "Cavity", "Spalling", "ExposedRebars"]
IDX7 = [CLASS_INDEX[c] for c in SEVEN]
OTHER = [i for i in range(len(CLASSES)) if i not in IDX7]
SIZE = 512
OUT = {}


def shoelace(points):
    p = np.asarray(points, dtype=float)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


def annotation_checks(table):
    """Walk every labelled annotation file once."""
    rows, bad_labels, shape_types, few_points = [], Counter(), Counter(), 0
    for _, r in table.iterrows():
        d = json.loads(annotation_path(r["image_path"]).read_text())
        for s in d["shapes"]:
            shape_types[s.get("shape_type", "polygon")] += 1
            if s["label"] not in CLASS_INDEX:
                bad_labels[s["label"]] += 1
                continue
            if len(s["points"]) < 3:
                few_points += 1
                continue
            sx, sy = SIZE / d["imageWidth"], SIZE / d["imageHeight"]
            area512 = shoelace(s["points"]) * sx * sy
            rows.append((r["subset"], Path(r["image_path"]).stem, s["label"], area512))
    shapes = pd.DataFrame(rows, columns=["subset", "stem", "label", "area_512px2"])
    return shapes, dict(bad_labels), dict(shape_types), few_points


def mask_stats(stem):
    bits = np.load(cache_dir(SIZE) / f"{stem}.npy")
    m = np.unpackbits(bits, count=len(CLASSES) * SIZE * SIZE).reshape(len(CLASSES), -1).astype(bool)
    m7 = m[IDX7]
    n_classes_on_pixel = m7.sum(0)
    overlap = (m7[:, None, :] & m7[None, :, :]).sum(-1)                   # 7 x 7 pixel intersections
    any7 = n_classes_on_pixel > 0
    return {"px": m.sum(1), "overlap": overlap, "multi7": int((n_classes_on_pixel >= 2).sum()),
            "any7": int(any7.sum()), "other_only": int((m[OTHER].any(0) & ~any7).sum()),
            "any_other": int(m[OTHER].any(0).sum())}


def duplicates(table):
    """Exact md5 matches and nearest-neighbour dhash distance of val/test photos to the training set."""
    out = {}
    for a, b in [("val", "train"), ("test", "train"), ("test", "val")]:
        A, B = table[table["subset"] == a], table[table["subset"] == b]
        out[f"md5_shared_{a}_{b}"] = int(len(set(A["md5"]) & set(B["md5"])))
        hb = np.array([int(h, 16) for h in B["dhash"]], dtype=np.uint64)
        dist = []
        for h in A["dhash"]:
            x = np.uint64(int(h, 16)) ^ hb
            dist.append(min(bin(int(v)).count("1") for v in x))
        dist = np.array(dist)
        out[f"dhash_nearest_{a}_to_{b}"] = {f"<= {t} bits": int((dist <= t).sum()) for t in (0, 2, 4, 6, 8, 10)}
    return out


def raster_fidelity(table, n=120, seed=0):
    """512-px mask (what training/evaluation use) vs a mask drawn at the original resolution and
    shrunk with nearest-neighbour. Only photos up to ~4 MP are used to keep this cheap."""
    rng = np.random.default_rng(seed)
    pool = table[(table["subset"] == "val") & (table["width"] * table["height"] <= 4e6)]
    stems = rng.choice(pool.index.values, size=min(n, len(pool)), replace=False)
    inter, union = np.zeros(7), np.zeros(7)
    lost_classes = 0
    for i in stems:
        r = table.loc[i]
        d = json.loads(annotation_path(r["image_path"]).read_text())
        w, h = d["imageWidth"], d["imageHeight"]
        small = polygons_to_masks(d["shapes"], w, h, SIZE)[IDX7]
        canv = [Image.new("1", (w, h), 0) for _ in SEVEN]
        pens = [ImageDraw.Draw(c) for c in canv]
        for s in d["shapes"]:
            if s["label"] in SEVEN:
                pens[SEVEN.index(s["label"])].polygon([tuple(p) for p in s["points"]], outline=1, fill=1)
        big = np.stack([np.asarray(c.resize((SIZE, SIZE), Image.NEAREST), dtype=bool) for c in canv])
        inter += (small & big).sum((1, 2))
        union += (small | big).sum((1, 2))
        lost_classes += int(((big.sum((1, 2)) > 0) & (small.sum((1, 2)) == 0)).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"images": int(len(stems)), "iou_512_vs_fullres_nearest": dict(zip(SEVEN, np.round(inter / union, 4))),
                "classes_present_at_fullres_but_empty_at_512": lost_classes}


def figure(table, shapes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = np.array([[230, 25, 75], [245, 130, 48], [60, 180, 75], [0, 130, 200],
                       [145, 30, 180], [255, 225, 25], [70, 240, 240]]) / 255.0
    rng = np.random.default_rng(1)
    train = table[table["subset"] == "train"]
    fig, axes = plt.subplots(3, 7, figsize=(21, 9.6))
    chosen = []
    for k, c in enumerate(SEVEN):
        # a typical example: pick among the train images where this class covers 1-10% of the frame
        s = shapes[(shapes["subset"] == "train") & (shapes["label"] == c)].groupby("stem")["area_512px2"].sum() / SIZE ** 2
        cand = s[(s > 0.01) & (s < 0.10)].index.values
        stem = rng.choice(cand if len(cand) else s.index.values)
        row = train[train["image_path"].str.contains(stem)].iloc[0]
        chosen.append(stem)
        original = ImageOps.exif_transpose(Image.open(row["image_path"])).convert("RGB")
        original.thumbnail((640, 640))
        net_in = Image.open(cache_dir(SIZE) / f"{stem}.jpg").convert("RGB")
        bits = np.load(cache_dir(SIZE) / f"{stem}.npy")
        m = np.unpackbits(bits, count=len(CLASSES) * SIZE * SIZE).reshape(len(CLASSES), SIZE, SIZE).astype(bool)
        overlay = np.asarray(net_in, dtype=float) / 255
        stack = np.stack([m[CLASS_INDEX[cc]] for cc in SEVEN]).astype(float)           # (7, H, W)
        count = stack.sum(0)
        mix = np.einsum("chw,cx->hwx", stack, colors)
        on = count > 0
        # classes can overlap on a pixel: fill with the MEAN colour of the classes present there,
        # and draw every class outline in its own colour so no class is hidden by another
        overlay[on] = 0.5 * overlay[on] + 0.5 * (mix[on] / count[on][:, None])
        axes[0, k].imshow(original); axes[0, k].set_title(f"{c}\noriginal {row['width']}x{row['height']}", fontsize=10)
        axes[1, k].imshow(net_in); axes[1, k].set_title("network input 512x512", fontsize=9)
        axes[2, k].imshow(overlay); axes[2, k].set_title("ground truth (7 classes)", fontsize=9)
        for j in range(7):
            if stack[j].any():
                axes[2, k].contour(stack[j], levels=[0.5], colors=[colors[j]], linewidths=1.4)
        for a in axes[:, k]:
            a.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[j]) for j in range(7)]
    fig.legend(handles, SEVEN, loc="lower center", ncol=7, frameon=False, fontsize=11)
    fig.suptitle("DACL10K training examples: original photo, squashed 512 px input, ground-truth masks "
                 "(overlapping classes: mixed fill colour, each class outlined)", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    (RESULTS / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / "figures" / f"dataset_gt_examples.{ext}", dpi=140)
    return chosen


def main():
    table = load_table()
    labelled = table[table["subset"].isin(["train", "val", "test"])].reset_index(drop=True)
    OUT["subset_counts"] = table["subset"].value_counts().to_dict()
    OUT["label_names_expected_19"] = CLASSES
    OUT["seven_class_indices"] = {c: CLASS_INDEX[c] for c in SEVEN}
    print("annotations ...", flush=True)
    shapes, bad, types, few = annotation_checks(labelled)
    OUT["annotation"] = {"shape_types": types, "unknown_label_names": bad, "polygons_with_fewer_than_3_points": few,
                         "image_size_mismatch_between_json_and_file": int(
                             ((labelled["width"] != labelled["file_width"]) | (labelled["height"] != labelled["file_height"])).sum()),
                         "exif_orientation_counts": labelled["exif_orientation"].value_counts().to_dict(),
                         "images_with_zero_regions": labelled.groupby("subset").apply(lambda d: int((d["n_regions"] == 0).sum())).to_dict()}
    s7 = shapes[shapes["label"].isin(SEVEN)]
    vanish = s7.assign(tiny=s7["area_512px2"] < 1.0).groupby(["label"])["tiny"].agg(["sum", "count"])
    OUT["polygons_under_1px2_at_512"] = {k: {"tiny": int(v["sum"]), "total": int(v["count"])} for k, v in vanish.iterrows()}
    print("duplicates ...", flush=True)
    OUT["duplicates"] = duplicates(labelled)
    print("mask statistics ...", flush=True)
    stems = [Path(p).stem for p in labelled["image_path"]]
    res = Parallel(n_jobs=8, batch_size=16)(delayed(mask_stats)(s) for s in stems)
    labelled["stem"] = stems
    per_subset = {}
    for sub in ["train", "val", "test"]:
        idx = np.where(labelled["subset"].values == sub)[0]
        px = np.sum([res[i]["px"] for i in idx], 0)
        n_img = np.sum([res[i]["px"] > 0 for i in idx], 0)
        total = len(idx) * SIZE ** 2
        ov = np.sum([res[i]["overlap"] for i in idx], 0)
        any7 = sum(res[i]["any7"] for i in idx)
        per_subset[sub] = {
            "images": len(idx),
            "images_containing_class": {c: int(n_img[CLASS_INDEX[c]]) for c in SEVEN},
            "pixel_fraction_of_all_pixels": {c: round(float(px[CLASS_INDEX[c]] / total), 5) for c in SEVEN},
            "pixel_fraction_of_the_7class_foreground": {c: round(float(px[CLASS_INDEX[c]] / max(any7, 1)), 4) for c in SEVEN},
            "foreground_7class_fraction_of_all_pixels": round(any7 / total, 5),
            "pixels_with_2plus_of_the_7_classes_fraction_of_foreground": round(sum(res[i]["multi7"] for i in idx) / max(any7, 1), 5),
            "background_pixels_carrying_one_of_the_other_12_classes_fraction_of_background":
                round(sum(res[i]["other_only"] for i in idx) / (total - any7), 5),
            "overlap_pixels_matrix_rows_in_cols_fraction_of_row_class": {
                SEVEN[a]: {SEVEN[b]: round(float(ov[a, b] / max(ov[a, a], 1)), 4) for b in range(7) if b != a} for a in range(7)}}
    OUT["class_statistics"] = per_subset
    print("raster fidelity ...", flush=True)
    OUT["rasterisation_fidelity_val_sample"] = raster_fidelity(labelled)
    print("figure ...", flush=True)
    OUT["figure_examples"] = figure(labelled, shapes)
    (RESULTS / "metrics" / "dataset_audit.json").write_text(json.dumps(OUT, indent=2, default=str))
    print("done")


if __name__ == "__main__":
    main()
