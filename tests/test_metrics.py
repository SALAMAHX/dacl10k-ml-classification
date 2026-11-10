"""Known-answer tests for the canonical scorer (src/evaluation/metrics.py)."""
import numpy as np
import pytest
import torch

from src.evaluation.instances import instances_to_semantic
from src.evaluation.metrics import SegmentationMetrics
from tests.legacy_pixel_counter import PixelCounter


def maps(n_classes, h=4, w=4):
    return torch.zeros(1, n_classes, h, w, dtype=torch.bool)


def test_perfect_prediction_scores_one():
    t = maps(2); t[0, 0, :2] = True; t[0, 1, 2:] = True
    m = SegmentationMetrics(["a", "b"]); m.update(t.clone(), t)
    s = m.summary()
    assert s["macro_miou"] == 1.0 and s["macro_dice"] == 1.0 and s["macro_precision"] == 1.0


def test_class_absent_everywhere_is_excluded_not_zero():
    t = maps(2); t[0, 0, :2] = True                       # class "b" never appears, never predicted
    m = SegmentationMetrics(["a", "b"]); m.update(t.clone(), t)
    s = m.summary()
    assert s["macro_miou"] == 1.0 and s["classes_excluded"] == ["b"] and s["classes_scored"] == 1


def test_false_alarm_on_absent_class_scores_zero():
    t = maps(2); t[0, 0, :2] = True
    p = t.clone(); p[0, 1, 0, :] = True                   # 4 false positives for class "b"
    m = SegmentationMetrics(["a", "b"]); m.update(p, t)
    s = m.summary()
    assert s["per_class_iou"]["b"] == 0.0 and s["macro_miou"] == 0.5


def test_misses_only_gives_zero_iou_recall_zero_precision_undefined():
    t = maps(1); t[0, 0, :2] = True
    m = SegmentationMetrics(["a"]); m.update(maps(1), t)
    tab = m.per_class()
    assert tab.loc[0, "iou"] == 0 and tab.loc[0, "recall"] == 0 and np.isnan(tab.loc[0, "precision"])


def test_overlapping_labels_are_counted_in_every_class():
    t = maps(2); t[0, :, 0, 0] = True                     # one pixel belongs to both classes
    p = maps(2); p[0, 0, 0, 0] = True                     # prediction only has class a there
    m = SegmentationMetrics(["a", "b"]); m.update(p, t)
    tab = m.per_class()
    assert (tab.loc[0, "tp"], tab.loc[1, "fn"], tab.loc[1, "tp"]) == (1, 1, 0)


def test_counts_are_pooled_over_the_dataset_not_averaged_per_image():
    big_t = maps(1, 100, 100); big_t[0, 0, :50] = True    # 5000 truth pixels, half found
    big_p = maps(1, 100, 100); big_p[0, 0, :25] = True
    small_t = maps(1, 10, 10); small_t[0, 0, :1] = True   # 10 truth pixels, all found
    m = SegmentationMetrics(["a"])
    m.update(big_p, big_t); m.update(small_t.clone(), small_t)
    pooled = (2500 + 10) / (5000 + 10)                    # = 0.501; mean of per-image scores would be 0.75
    assert m.summary()["macro_miou"] == pytest.approx(pooled)


def test_micro_and_frequency_weighted_values():
    t = maps(2, 2, 2); t[0, 0] = True; t[0, 1, 0, 0] = True          # a: 4 px, b: 1 px
    p = maps(2, 2, 2); p[0, 0, 0] = True; p[0, 1, 0, 0] = True       # a: 2 of 4 found, b: found
    m = SegmentationMetrics(["a", "b"]); m.update(p, t)
    s = m.summary()
    assert s["macro_miou"] == pytest.approx((0.5 + 1.0) / 2)
    assert s["micro_iou_all_classes_pooled"] == pytest.approx(3 / 5)
    assert s["frequency_weighted_iou"] == pytest.approx((0.5 * 4 + 1.0 * 1) / 5)


def test_per_class_thresholds():
    prob = torch.tensor([[[[0.6]], [[0.6]]]])                         # both classes at 0.6
    t = torch.ones(1, 2, 1, 1, dtype=torch.bool)
    m = SegmentationMetrics(["a", "b"], thresholds=[0.5, 0.7]); m.update_probs(prob, t)
    assert m.per_class()["tp"].tolist() == [1, 0]


def test_agrees_with_the_legacy_counter_used_for_the_reported_scores():
    g = torch.Generator().manual_seed(0)
    prob, truth = torch.rand(3, 7, 16, 16, generator=g), torch.rand(3, 7, 16, 16, generator=g) > 0.7
    old = PixelCounter(7); old.update(prob, truth.float())
    new = SegmentationMetrics([str(i) for i in range(7)]); new.update_probs(prob, truth)
    assert new.summary()["macro_miou"] == pytest.approx(old.miou())
    assert (new.tp == old.tp).all() and (new.fp == old.fp).all() and (new.fn == old.fn).all()


def test_cooccurrence_counts_background_and_overlap():
    t = maps(2, 1, 4); t[0, 0, 0, 0] = True; t[0, :, 0, 1] = True    # px0: a, px1: a+b, px2/3: background
    m = SegmentationMetrics(["a", "b"], cooccurrence=True); m.update(t.clone(), t)
    c = m.cooccurrence_table()
    assert c.loc["truth:a", "pred:a"] == 2 and c.loc["truth:b", "pred:a"] == 1
    assert c.loc["truth:background", "pred:background"] == 2


def test_instances_merge_same_class_keep_different_classes_overlapping_and_drop_low_confidence():
    a = torch.zeros(4, 4); a[0] = 1
    b = torch.zeros(4, 4); b[1] = 1
    c = torch.zeros(4, 4); c[0] = 1
    d = torch.zeros(4, 4); d[3] = 1
    out = instances_to_semantic(torch.stack([a, b, c, d]), [0, 0, 1, 1], 2, scores=[0.9, 0.8, 0.7, 0.1], conf=0.25)
    assert out[0].sum() == 8 and out[1].sum() == 4                  # same class OR'd; c overlaps a but stays in class 1
    assert not out[1, 3].any()                                      # the 0.1-confidence instance was dropped
