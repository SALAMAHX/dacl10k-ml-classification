"""Score a trained YOLO11m-seg model with the same counter as the semantic models (validation by default).

Instances with confidence >= conf are converted to per-class masks by src/evaluation/instances.py (union per class,
classes may overlap). The full two-protocol evaluation is scripts/evaluate_models.py; this module gives the quick
512 x 512 score that scripts/run_benchmark.py writes after training.
"""
import torch
from ultralytics import YOLO

from src.data.dataset import RESULTS, load_table
from src.data.segmentation import SegDataset, config_classes, subset_stems
from src.evaluation.instances import instances_to_semantic
from src.evaluation.metrics import SegmentationMetrics
from src.evaluation.semantic import measure_speed, save_report
from src.training.utils import get_device
from src.training.yolo import dataset_dir, ultralytics_device


@torch.no_grad()
def evaluate_split(cfg, split):
    """Merge instance masks per class and score them like the semantic models."""
    weights = RESULTS / "yolo" / cfg["name"] / "weights" / "best.pt"
    model, classes, size = YOLO(str(weights)), config_classes(cfg), cfg["image_size"]
    truth = SegDataset(subset_stems(load_table(), split), size, classes=classes)
    counter = SegmentationMetrics(classes)
    for i, stem in enumerate(truth.stems):
        result = model.predict(str(dataset_dir(cfg) / "images" / split / f"{stem}.jpg"),
                               imgsz=size, conf=cfg["conf"], retina_masks=True, verbose=False,
                               device=ultralytics_device())[0]
        pred = torch.zeros(1, len(classes), size, size, dtype=torch.bool)
        if result.masks is not None:
            pred[0] = instances_to_semantic(result.masks.data.cpu(), result.boxes.cls.cpu().long(), len(classes),
                                            result.boxes.conf.cpu(), cfg["conf"])
        counter.update(pred, truth[i][1][None] >= 0.5)
    device = get_device()
    network = model.model.float().to(device)
    extra = {"parameters": sum(p.numel() for p in network.parameters()), "device": str(device),
             "conf": cfg["conf"], "peak_gpu_memory_mb": None,
             **measure_speed(network, device, size)}    # network only, without NMS
    return save_report(cfg["name"], split, counter, classes, extra)
