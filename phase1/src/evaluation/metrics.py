"""The one canonical segmentation scorer used by every model family.

Label representation: DACL10K classes can overlap on a pixel, so the target is one yes/no map per
class (multi-label), never one class number per pixel. Everything here follows from that.

Policies (also written in docs/METRIC_AUDIT.md):
  * Counts (tp, fp, fn, tn) are summed over every pixel of every image of the split FIRST; IoU and
    Dice are computed once at the end. Per-image scores are never averaged.
  * Background is not a class. Only the listed defect classes are scored, so there is no
    "background IoU" to inflate the mean. Pixels of the other 12 DACL10K classes count as negatives.
  * macro mIoU / Dice = unweighted mean over the classes that have a defined score.
  * A class with no pixels in the truth AND none predicted (tp+fp+fn == 0) is undefined (NaN) and is
    left out of the mean (reported in `classes_excluded`). Predicting a class that is absent from
    the truth scores 0 (tp=0, fp>0), so false alarms are penalised.
  * Precision with no predictions and recall with no truth pixels are NaN and left out of the means.
  * Micro (all classes pooled) and frequency-weighted IoU are extra numbers, always labelled as such.
  * The decision rule is a per-class probability threshold (default 0.5) because classes are
    independent sigmoids. Thresholds must be chosen on validation only.
  * Resizing: this module never resizes. Callers resize predictions to the ground-truth size
    (bilinear on probabilities) so that prediction and truth have identical shape.
"""
import numpy as np
import pandas as pd
import torch


class SegmentationMetrics:
    def __init__(self, class_names, thresholds=0.5, cooccurrence=False):
        self.class_names = list(class_names)
        n = len(self.class_names)
        self.thresholds = torch.as_tensor(thresholds, dtype=torch.float32)
        self.tp = np.zeros(n, dtype=np.int64)
        self.fp = np.zeros(n, dtype=np.int64)
        self.fn = np.zeros(n, dtype=np.int64)
        self.tn = np.zeros(n, dtype=np.int64)
        self.cooc = np.zeros((n + 1, n + 1), dtype=np.int64) if cooccurrence else None
        self.images = 0

    @torch.no_grad()
    def update(self, pred, truth):
        """pred, truth: bool tensors (batch, classes, H, W) of the SAME size."""
        assert pred.shape == truth.shape, f"shape mismatch {tuple(pred.shape)} vs {tuple(truth.shape)}"
        pred, truth = pred.bool(), truth.bool()
        d = (0, 2, 3)
        self.tp += (pred & truth).sum(d).cpu().numpy()
        self.fp += (pred & ~truth).sum(d).cpu().numpy()
        self.fn += (~pred & truth).sum(d).cpu().numpy()
        self.tn += (~pred & ~truth).sum(d).cpu().numpy()
        self.images += pred.shape[0]
        if self.cooc is not None:
            ones = torch.ones_like(pred[:, :1])
            g = torch.cat([truth, ~truth.any(1, keepdim=True)], 1).float().flatten(2)     # + background
            p = torch.cat([pred, ~pred.any(1, keepdim=True)], 1).float().flatten(2)
            self.cooc += torch.einsum("bgn,bpn->gp", g, p).round().long().cpu().numpy()
            del ones

    @torch.no_grad()
    def update_probs(self, prob, truth):
        """prob: float (batch, classes, H, W) in [0, 1]; applies the per-class thresholds."""
        t = self.thresholds.to(prob.device)
        t = t.view(1, -1, 1, 1) if t.ndim else t
        self.update(prob >= t, truth)

    # ------------------------------------------------------------------------------------
    def per_class(self):
        tp, fp, fn = (a.astype(float) for a in (self.tp, self.fp, self.fn))
        with np.errstate(divide="ignore", invalid="ignore"):
            return pd.DataFrame({
                "class": self.class_names,
                "iou": tp / (tp + fp + fn), "dice": 2 * tp / (2 * tp + fp + fn),
                "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                "tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
                "truth_pixels": self.tp + self.fn, "pred_pixels": self.tp + self.fp})

    def summary(self):
        t = self.per_class()
        tp, fp, fn = self.tp.sum().astype(float), self.fp.sum().astype(float), self.fn.sum().astype(float)
        weights = (self.tp + self.fn).astype(float)
        defined = t["iou"].notna().values
        wsum = weights[defined].sum()
        return {
            "images": self.images,
            "macro_miou": float(np.nanmean(t["iou"])) if defined.any() else float("nan"),
            "macro_dice": float(np.nanmean(t["dice"])) if defined.any() else float("nan"),
            "macro_precision": float(np.nanmean(t["precision"])),
            "macro_recall": float(np.nanmean(t["recall"])),
            "micro_iou_all_classes_pooled": float(tp / (tp + fp + fn)) if tp + fp + fn else float("nan"),
            "micro_dice_all_classes_pooled": float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else float("nan"),
            "frequency_weighted_iou": float(np.nansum(t["iou"].values * weights) / wsum) if wsum else float("nan"),
            "classes_scored": int(defined.sum()),
            "classes_excluded": [c for c, d in zip(self.class_names, defined) if not d],
            "per_class_iou": {c: (None if np.isnan(v) else round(float(v), 4)) for c, v in zip(t["class"], t["iou"])},
        }

    def cooccurrence_table(self):
        """Rows: truth class (+ background), columns: predicted class (+ background). A pixel with
        several labels is counted in every row/column that applies, so this is NOT a partition."""
        if self.cooc is None:
            raise ValueError("create the metrics object with cooccurrence=True")
        names = self.class_names + ["background"]
        return pd.DataFrame(self.cooc, index=[f"truth:{n}" for n in names], columns=[f"pred:{n}" for n in names])
