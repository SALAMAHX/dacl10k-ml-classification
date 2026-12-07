"""Checks with answers worked out by hand. Run: .venv/bin/python -m pytest tests -q"""
import numpy as np
import pytest
import torch

from src.data.dataset import CLASSES
from src.data.segmentation import polygons_to_masks
from src.evaluation.metrics import SegmentationMetrics
from src.training.segmentation import learning_rate_factor, make_optimizer, make_scheduler


def square(label, x0, y0, x1, y1):
    return {"label": label, "points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


def counter_for(pred, truth):
    pred, truth = torch.tensor(pred, dtype=torch.float32) >= 0.5, torch.tensor(truth, dtype=torch.float32) >= 0.5
    counter = SegmentationMetrics([str(i) for i in range(pred.shape[1])])
    counter.update(pred, truth)
    return counter


def test_iou_by_hand():
    # class 0: tp 1, fp 1, fn 1 -> IoU 1/3, Dice 2/4. class 1: perfect.
    pred = [[[[1, 1, 0]], [[1, 0, 0]]]]
    truth = [[[[1, 0, 1]], [[1, 0, 0]]]]
    counter = counter_for(pred, truth)
    table = counter.per_class()
    assert table["iou"].tolist() == pytest.approx([1 / 3, 1.0])
    assert table["dice"][0] == pytest.approx(0.5)
    assert counter.summary()["macro_miou"] == pytest.approx((1 / 3 + 1) / 2)


def test_counts_accumulate_over_images_not_per_image():
    # Image 1 is perfect with 1 pixel; image 2 has 3 misses. Whole-split IoU 1/4, per-image mean 0.5.
    counter = SegmentationMetrics(["a"])
    counter.update(torch.tensor([[[[1.0, 0, 0, 0]]]]) >= 0.5, torch.tensor([[[[1.0, 0, 0, 0]]]]) >= 0.5)
    counter.update(torch.tensor([[[[0.0, 0, 0, 0]]]]) >= 0.5, torch.tensor([[[[1.0, 1, 1, 0]]]]) >= 0.5)
    assert counter.summary()["macro_miou"] == pytest.approx(0.25)


def test_class_absent_everywhere_is_left_out_of_the_mean():
    counter = counter_for([[[[1, 0]], [[0, 0]]]], [[[[1, 0]], [[0, 0]]]])
    assert np.isnan(counter.per_class()["iou"][1])
    assert counter.summary()["macro_miou"] == pytest.approx(1.0)


def test_overlapping_classes_are_both_kept():
    shapes = [square("Rust", 0, 0, 50, 50), square("Crack", 0, 0, 50, 50)]
    masks = polygons_to_masks(shapes, 100, 100, 100)
    assert masks.shape == (len(CLASSES), 100, 100)
    both = masks[CLASSES.index("Rust")] & masks[CLASSES.index("Crack")]
    assert both.sum() > 2000


def test_polygons_of_one_class_merge():
    shapes = [square("Rust", 0, 0, 60, 60), square("Rust", 20, 20, 80, 80)]
    masks = polygons_to_masks(shapes, 100, 100, 100)
    assert masks[CLASSES.index("Rust")].sum() < 2 * 60 ** 2


def test_coordinates_scale_with_the_squash():
    masks = polygons_to_masks([square("Rust", 200, 100, 300, 200)], 400, 200, 100)
    rows, cols = np.where(masks[CLASSES.index("Rust")])
    assert rows.min() == 50 and rows.max() == 99
    assert cols.min() == 50 and cols.max() in (74, 75)


def test_learning_rate_schedule():
    assert learning_rate_factor(0, 2, 30) == pytest.approx(0.5)
    assert learning_rate_factor(1, 2, 30) == pytest.approx(1.0)
    assert learning_rate_factor(2, 2, 30) == pytest.approx(1.0)
    assert learning_rate_factor(29, 2, 30) < 0.01


def test_class_subset_keeps_only_the_requested_channels(tmp_path, monkeypatch):
    import src.data.segmentation as seg_data
    from PIL import Image
    monkeypatch.setattr(seg_data, "cache_dir", lambda size: tmp_path)
    shapes = [square("Rust", 0, 0, 4, 4), square("Crack", 4, 4, 8, 8)]
    np.save(tmp_path / "a.npy", np.packbits(polygons_to_masks(shapes, 8, 8, 8)))
    Image.new("RGB", (8, 8)).save(tmp_path / "a.jpg")
    _, y = seg_data.SegDataset(["a"], 8, classes=["Crack", "Rust"])[0]
    assert y.shape == (2, 8, 8)
    assert y[0, 6, 6] == 1 and y[0, 1, 1] == 0           # Crack channel first, as requested
    assert y[1, 1, 1] == 1 and y[1, 6, 6] == 0


def test_yolo_label_line_is_normalised_and_clipped():
    from src.training.yolo import polygon_line
    assert polygon_line(3, [[0, 0], [200, 50], [-5, 120]], 200, 100) == \
        "3 0.000000 0.000000 1.000000 0.500000 0.000000 1.000000"


def test_plateau_scheduler_halves_the_rate_only_after_patience_epochs_without_gain():
    import torch
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=0.01)
    scheduler = make_scheduler(optimizer, {"scheduler": "plateau", "plateau_factor": 0.5,
                                           "plateau_patience": 2})
    for miou in [0.2, 0.3, 0.3, 0.3]:          # gain, then two epochs without one: still waiting
        scheduler.step(miou)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.01)
    scheduler.step(0.3)                         # third epoch without a gain: reduce
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.005)


class _TinySegModel(torch.nn.Module):
    """Stand-in with the encoder/decoder split that smp models have."""
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(2, 2)
        self.decoder = torch.nn.Linear(2, 2)


def test_default_optimizer_is_plain_adam_with_one_rate():
    opt = make_optimizer(_TinySegModel(), {"lr": 1e-4})
    assert type(opt) is torch.optim.Adam
    assert [g["lr"] for g in opt.param_groups] == [1e-4, 1e-4]
    assert all(g["weight_decay"] == 0 for g in opt.param_groups)


def test_adamw_with_faster_decoder_covers_every_parameter_once():
    model = _TinySegModel()
    opt = make_optimizer(model, {"lr": 6e-5, "optimizer": "adamw", "weight_decay": 0.01,
                                 "decoder_lr_mult": 10})
    assert type(opt) is torch.optim.AdamW
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([6e-5, 6e-4])
    assert opt.param_groups[0]["weight_decay"] == 0.01
    in_groups = [id(p) for g in opt.param_groups for p in g["params"]]
    assert sorted(in_groups) == sorted(id(p) for p in model.parameters())
