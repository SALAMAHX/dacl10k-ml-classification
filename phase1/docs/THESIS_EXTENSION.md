# From image classification to 3D defect mapping on a UGV

This project classifies whole photos. The thesis goal is to **locate defects on a 3D reconstruction**
of a structure, using a UGV with a RealSense RGB camera and a Velodyne LiDAR. This document maps the
path between the two, and separates **established methods** (well documented in the literature) from
**open questions** that could become thesis contributions. Nothing here is claimed as novel; any
novelty must be confirmed by a literature review.

---

## 1. Pixel-level defect segmentation with U-Net

**What changes:** the output becomes a mask (19 × H × W) instead of 19 numbers.
DACL10K already provides the polygons we discarded (see `ML_LEARNING_GUIDE.md` §22).

**Established:**
* U-Net (Ronneberger et al., 2015): an encoder-decoder with skip connections. Our ResNet-18 can serve as the encoder.
* Losses for small structures: BCE + Dice, focal loss. Metric: mean IoU (the official DACL10K metric).
* The DACL10K paper (Flotzinger et al., WACV 2024) reports segmentation baselines on this dataset.

**Practical steps from this codebase:**
1. Add a `masks_for(json_path, size)` function next to `read_annotation` (rasterise polygons with
   `PIL.ImageDraw.polygon`, applying the same EXIF rotation).
2. Swap `build_resnet18` for an encoder-decoder; keep the `Dataset` / training loop structure.
3. Train at a higher resolution or on tiles (e.g. 512×512 crops), because cracks are thin; our
   classification experiments already showed that resolution matters.

## 2. Transformer-based segmentation (SegFormer)

**Established:** SegFormer (Xie et al., NeurIPS 2021) uses a hierarchical Transformer encoder
(self-attention captures long-range context, e.g. a crack continuing across the image) and a light
MLP decoder. Pretrained checkpoints exist (e.g. via Hugging Face `transformers`). Transformer-based
segmenters are among the strong entries in DACL10K-style benchmarks.

**Sensible comparison:** U-Net (ResNet-18 encoder) vs. SegFormer-B0/B1 at equal input size, reporting
per-class IoU, inference speed (FPS) and memory on the robot's computer. Speed matters for online UGV use.

## 3. Evaluation on images captured by the UGV

This is the most important step, and the one this project cannot do yet.

* **Domain shift:** DACL10K photos are mostly close-up, hand-held, from many cameras. UGV RealSense
  frames differ in resolution (often 1280×720 or less), viewing distance and angle, motion blur,
  exposure and lighting (under bridges), and the mix of defect types.
* **Minimum protocol:**
  1. Record runs; sample frames that are not near-duplicates (e.g. every *n*-th frame, or by pose distance).
  2. Label a test set of a few hundred frames, using the same class definitions (labelme polygons
     keep the same JSON format, so `read_annotation` works unchanged).
  3. Evaluate the DACL10K-trained model *as is* → measures the domain gap.
  4. Fine-tune on a disjoint set of UGV frames and evaluate again → measures how much in-domain data closes the gap.
  5. **Split by run / location, not by frame**: consecutive frames are near-copies (the same leakage
     issue the EDA found with look-alike photos).
* **Open questions:** how many labelled UGV frames are needed to adapt? Do augmentations that mimic the UGV
  (blur, noise, low resolution) close the gap without labels? Can self-training on unlabelled UGV
  video help?

## 4. Camera–LiDAR geometric projection

**Established geometry:** with the camera intrinsics $K$ (from RealSense calibration) and the
LiDAR→camera extrinsics $[R \mid t]$ (from target-based or targetless calibration), a LiDAR point
$X_L$ projects to pixel $(u, v)$ by

$$\tilde{x} = K\,(R\,X_L + t), \qquad u = \tilde{x}_1/\tilde{x}_3, \quad v = \tilde{x}_2/\tilde{x}_3 \quad(\tilde{x}_3 > 0).$$

Each LiDAR point that lands inside the image can then take the **segmentation class** (or per-class
probabilities) of its pixel. Requirements: time synchronisation (or motion compensation of the
spinning LiDAR sweep), lens-distortion correction, and handling occlusions (a point hidden behind
another surface must not receive its label).

**Open questions:** how do calibration errors of a few pixels affect thin structures like cracks, whose
masks are only a few pixels wide? Velodyne points are sparse compared with crack width, so labels may
be better transferred to a *mesh or surface* than to individual points.

## 5. Multi-view defect consistency

The UGV sees the same surface patch in many frames. Single-frame predictions are noisy (our
classifier's precision and recall are far from perfect), so combining views should help.

**Established ideas:** probabilistic fusion of per-view class probabilities on a map (e.g. Bayesian/log-odds updates
as in semantic SLAM and semantic occupancy mapping); voting across views; weighting views by distance
and viewing angle.

**Open questions:** which fusion rule works best for thin, view-dependent defects (cracks visible only
under some lighting or angles)? Can multi-view agreement be used to find label noise or to create
pseudo-labels for unlabelled UGV data?

## 6. Semantic 3D defect mapping

**Pipeline:**
1. SLAM (LiDAR or LiDAR-visual) → robot trajectory + point cloud of the structure.
2. Surface reconstruction (e.g. TSDF fusion or Poisson meshing) → a mesh.
3. Per frame: segmentation → masks; project onto the mesh with the poses and calibration from section 4.
4. Multi-view fusion (section 5) → one class distribution per surface element.
5. Outputs for inspectors: defect maps on the 3D model, defect areas in m², crack lengths, change
   detection between inspections.

**Established:** each block exists in the literature (SLAM, TSDF, semantic mapping, crack
segmentation). **Potential research questions** (to be checked against the literature before claiming novelty):
* end-to-end accuracy of defect *measurements* (crack length, spalling area) from a UGV vs. manual inspection;
* how errors propagate through segmentation → calibration → pose → fusion;
* how much a domain-adapted model (section 3) improves the final 3D map, not just per-image IoU.

---

## How this project feeds into the thesis

| this project | thesis use |
|---|---|
| `src/dataset.py` (JSON parsing, EXIF handling, splits, near-duplicate check) | reused for masks and UGV annotations |
| ResNet-18 transfer-learning experience (learning rates, overfitting, thresholds) | encoder choice and training recipe for segmentation |
| image-level classifier | cheap frame filter: run segmentation only on frames likely to contain damage |
| `src/predict.py` (`predict_array`) | starting point for an online ROS node |
| evaluation code (per-class F1/AP, thresholds chosen on val) | the same discipline for UGV evaluation |
