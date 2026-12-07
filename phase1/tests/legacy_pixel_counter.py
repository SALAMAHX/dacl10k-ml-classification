"""Frozen copy of the counter that produced every segmentation score reported before the 2026-11 audit
(was src/seg_metrics.py). It exists only as a reference for tests/test_metrics.py: the canonical scorer
src/evaluation/metrics.py must give identical counts."""
import numpy as np
import pandas as pd
import torch


class PixelCounter:
    def __init__(self, n_classes, threshold=0.5):
        self.threshold = threshold
        self.tp = np.zeros(n_classes, dtype=np.int64)
        self.fp = np.zeros(n_classes, dtype=np.int64)
        self.fn = np.zeros(n_classes, dtype=np.int64)

    @torch.no_grad()
    def update(self, prob, target):
        pred = prob >= self.threshold
        truth = target >= 0.5
        dims = (0, 2, 3)
        self.tp += (pred & truth).sum(dims).cpu().numpy()
        self.fp += (pred & ~truth).sum(dims).cpu().numpy()
        self.fn += (~pred & truth).sum(dims).cpu().numpy()

    def table(self, class_names):
        tp, fp, fn = self.tp.astype(float), self.fp.astype(float), self.fn.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return pd.DataFrame({"class": class_names, "iou": tp / (tp + fp + fn), "dice": 2 * tp / (2 * tp + fp + fn),
                                 "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                                 "tp": self.tp, "fp": self.fp, "fn": self.fn})

    def miou(self):
        union = self.tp + self.fp + self.fn
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.nanmean(self.tp / union))
