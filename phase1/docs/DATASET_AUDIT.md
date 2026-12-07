# Dataset audit (Phase 2)

> Code paths in this document are those at audit time (before the 2026-11-05 restructure); `docs/REPOSITORY_LAYOUT.md` maps each old path to its new location.

Produced by `scripts/audit_dataset.py` (Slurm CPU job 8579294, read-only on the dataset). Raw numbers:
`results/metrics/dataset_audit.json`. Figure: `results/figures/dataset_gt_examples.{png,pdf}`.
Code reviewed: `src/dataset.py`, `src/seg_data.py`, `src/yolo_seg.py`.

## 1. Splits

| subset | photos | origin | annotations |
|---|---|---|---|
| train | 5,893 | 85 % of the official `train` split | present for all |
| val | 1,041 | random 15 % of the official `train` split, stratified on crack presence, seed 42 | present for all |
| test | 975 | the official `validation` split | **present for all 975** (9 photos have zero polygons, i.e. no damage) |
| unlabeled | 1,011 | official `testdev` | none (never scored) |
| dropped | 2 | one byte-identical duplicate inside train, one testdev copy of a train photo | |

Total 8,922 files, all readable. Zero polygons in 53 train, 9 val and 9 test photos (genuine backgrounds).

**The validation set is not an independent pool.** It is a random subset of the official training set, so
photos of the same structure can sit on both sides. Only `test` comes from a different pool. Consequences for
interpretation are in section 4.

## 2. Annotation integrity (all 7,909 labelled photos read)

* Every shape is a `polygon` (62,323 in total); no rectangles, lines or points.
* No unknown label names; no polygon with fewer than 3 points.
* Ten photos have a JSON size different from the file size. All are EXIF-rotated photos (orientation 6 or 8); the JSON
  stores the upright size. `seg_data.cache_one` applies the EXIF rotation first and raises an error if the upright size
  does not match the JSON, and the cache was built without errors, so these photos are handled correctly.
* Of 43,889 polygons in the 7 selected classes, only 7 (all Cavity) cover less than 1 px^2 at 512 px.

## 3. Class mapping, background and overlap semantics

The 19 DACL10K labels are read in the order of the dataset README. The seven selected classes sit at these indices:
Crack 0, ACrack 1, Efflorescence 3, Rust 4, Cavity 7, Spalling 8, ExposedRebars 12 (`seg_data.CLASS_INDEX`).
`Crack` is exactly `Crack`; `ACrack` is a separate class and is not merged.

* **There is no background class and no ignore class.** A pixel that belongs to none of the seven classes is a
  negative for all seven maps. Pixels belonging to the **other 12 DACL10K classes (Weathering, Wetspot, Graffiti,
  Hollowareas and others) are also treated as negatives**: 26 % of all "background" pixels carry one of those other
  labels (train 26.1 %, val 26.6 %, test 25.8 %). A model that correctly finds, say, a dark stain annotated as
  `Weathering` is penalised as a false positive. This is a property of the 7-class task, not a bug.
* **Classes overlap, so the task is multi-label, not multi-class.** 8.7 % of the foreground pixels in train carry two or
  more of the seven classes. The overlap is concentrated:

  | share of the row class that is also labelled as | Efflorescence | Rust | Spalling | ACrack |
  |---|---|---|---|---|
  | ExposedRebars (train) | 2.4 % | **95.3 %** | **80.0 %** | - |
  | ACrack | **19.5 %** | - | - | - |
  | Rust | 2.7 % | - | 11.3 % | - |
  | Spalling | - | 9.7 % | - | - |

  Exposed rebars are almost always also rust and usually inside a spalled area. A one-class-per-pixel (argmax) model
  could never score these correctly, which is why every model here uses independent per-class maps (sigmoid) and a
  per-class threshold. The overlap is kept, not resolved.

## 4. Class statistics and the split question

| class | train images | val images | test images | pixels, % of all pixels: train / val / test |
|---|---|---|---|---|
| Crack | 1,468 | 259 | 254 | 0.34 / 0.33 / 0.36 |
| ACrack | 269 | 63 | 42 | 1.31 / 2.14 / 1.22 |
| Efflorescence | 1,273 | 250 | 206 | 2.08 / 2.29 / 1.70 |
| Rust | 2,919 | 531 | 465 | 2.21 / 2.67 / 2.18 |
| Cavity | 1,025 | 163 | 167 | 0.87 / 0.48 / 0.74 |
| Spalling | 2,781 | 480 | 477 | 2.59 / 2.69 / 2.55 |
| ExposedRebars | 654 | 119 | 104 | 0.14 / 0.18 / 0.10 |

* Seven-class foreground is only **8.7 % of train pixels** (val 9.6 %, test 8.2 %): strong imbalance. ExposedRebars
  (0.14 %) and Crack (0.34 %) are the rarest in pixels; ACrack is the rarest in images.
* **Val and test differ in class mixture** (for example ACrack is 2.1 % of val pixels but 1.2 % of test pixels, Cavity
  0.5 % vs 0.7 %). Per-class scores on val will not transfer one-to-one to test.

### Overlap between splits

| check | val vs train | test vs train | test vs val |
|---|---|---|---|
| identical file bytes (md5) | 0 | 0 | 0 |
| perceptual hash (dhash, 64 bit) distance 0 | 2 | 1 | 2 |
| distance <= 4 bits | 35 (3.4 %) | 35 (3.6 %) | 21 |
| distance <= 8 bits | 163 (15.7 %) | 140 (14.4 %) | 84 |

Filenames are sequential ids (`dacl10k_v2_train_0000.jpg`), carry no site or sequence information, and nothing else in the
metadata identifies the structure, so **photos of the same bridge cannot be identified**; the dhash counts are the only
proxy. The share of near-duplicates of training photos is about the same for val and test (3.4 % vs 3.6 % at <= 4
bits), so this check does not show that val is easier than test. dhash is a weak detector: distances up to 8 bits
include many unrelated photos. The conclusion is limited to "no exact duplicates, a small and similar share of
near-duplicates on both sides".

## 5. Preprocessing, as implemented

| step | implementation | verdict |
|---|---|---|
| orientation | EXIF rotation applied, checked against the JSON size | correct |
| resize | whole photo squashed to **512 x 512** with bilinear interpolation; **aspect ratio is not preserved** (a 4:3 photo is stretched) | consistent for training and testing, but a deliberate distortion; thin cracks lose width |
| masks | polygons are drawn **directly at 512 x 512** (same scaling as the photo), so masks are never resampled and no interpolation is involved | satisfies the nearest-neighbour requirement trivially |
| channel order | PIL `convert("RGB")`, RGB | correct |
| normalisation | pixels / 255, then ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225); same for train, val and test | correct for ImageNet-pretrained encoders |
| augmentation (train only) | left-right flip p=0.5, **upside-down flip p=0.5**, brightness and contrast x U(0.8, 1.2); flips applied jointly to photo and masks | joint application verified in code; vertical flips are questionable for structures with gravity-dependent patterns (rust runs, efflorescence) but are not an error |
| val and test | no augmentation | correct |
| YOLO | labels written from the polygon coordinates (normalised) for the same 512 px photos; Ultralytics adds its own mosaic, scale, colour and flip augmentation | the `test` folder exists in the YOLO dataset directory but `train:`/`val:` are the only entries used in training |

### Is the 512 px mask a faithful ground truth?

On 120 random validation photos (up to 4 MP), a mask drawn at the **original** resolution and shrunk to 512 px with
nearest-neighbour was compared with the 512 px mask used in training and evaluation (IoU between the two):
Crack 0.951, ACrack 0.997, Efflorescence 0.976, Rust 0.975, Cavity 0.967, Spalling 0.988, ExposedRebars 0.930. No class
that exists at full resolution was empty at 512 px. So the 512 px masks are close to, but not identical with, the
full-resolution ground truth; thin classes (Crack, ExposedRebars) differ most. **Scoring at original resolution is
done in addition** (METRIC_AUDIT).

## 6. Visual check

`results/figures/dataset_gt_examples.png` shows, for one training photo per class, the original photo, the squashed
512 px network input, and the ground truth. Masks line up with the visible damage in all seven examples
(the crack trace, the rust patch, the exposed bar and the spalled area sit where the damage is). Overlapping classes
are drawn as a blended fill with every class outlined, because an earlier version of this figure painted classes in
order and hid ACrack under Efflorescence.

## 7. Verdict

* Split sizes, annotation presence (including all 975 test photos), label names and polygon sanity: **verified**.
* No exact duplicates across splits: **verified**. Same-structure leakage between train and val: **cannot be excluded or
  measured** with the available metadata; val is a random slice of the training pool.
* Overlapping labels are real and large for ExposedRebars; the multi-label representation is **justified and
  necessary**.
* Nothing found that invalidates the planned test evaluation. Caveats that must travel with every result: aspect-ratio
  squash, other-12-classes-as-background, and val/test class-mixture difference.
