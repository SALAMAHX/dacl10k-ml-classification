"""Load a trained segmentation checkpoint and turn photos into per-class score maps.

The semantic models (U-Net, DeepLabV3+, SegFormer) give one sigmoid probability per class and pixel.
YOLO gives instances; its per-class "confidence map" holds, at each pixel, the highest confidence of
any predicted instance of that class whose mask covers the pixel (0 where none does). Thresholding it
at the YOLO confidence 0.25 reproduces the scored prediction of src/yolo_seg.py, but it is a
confidence, not a calibrated probability, so it should not be compared with the sigmoid maps as such.

No training and no scoring against the test split happens here.
"""
import json

import torch

from src.data.dataset import PROJECT_ROOT, RESULTS
from src.data.segmentation import cache_dir, config_classes
from src.models.segmentation import build_model

YOLO_NAME = "yolo7_yolo11m"

MODELS = {"U-Net": "seg7_unet_resnet50", "DeepLabV3+": "seg7_deeplabv3plus_resnet50",
          "SegFormer-B2": "seg7_segformer_b2", "SegFormer-B5": "seg7_tune_b5_adamw6e-5_dec10",
          "YOLO11m-seg": YOLO_NAME}


def load_semantic(name, device):
    """Best-epoch checkpoint of a semantic model, in eval mode on `device`."""
    checkpoint = torch.load(RESULTS / "checkpoints" / f"{name}.pt", map_location="cpu")
    model = build_model(checkpoint["config"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["class_names"]


@torch.no_grad()
def semantic_probs(model, x, device):
    """x: normalised batch (B, 3, H, W) -> probabilities (B, classes, H, W) on the CPU."""
    return torch.sigmoid(model(x.to(device))).cpu()


class YoloMaps:
    """Callable: list of photo stems -> confidence maps (B, classes, H, W) on the CPU."""

    def __init__(self, device, size=512):
        from ultralytics import YOLO
        config = json.loads((PROJECT_ROOT / "configs" / "experiments" / f"{YOLO_NAME}.json").read_text())
        self.classes, self.size, self.device = config_classes(config), size, device
        self.model = YOLO(str(RESULTS / "yolo" / YOLO_NAME / "weights" / "best.pt"))
        self.threshold = config["conf"]

    @torch.no_grad()
    def __call__(self, stems):
        maps = torch.zeros(len(stems), len(self.classes), self.size, self.size)
        for i, stem in enumerate(stems):
            result = self.model.predict(str(cache_dir(self.size) / f"{stem}.jpg"), imgsz=self.size,
                                        conf=0.001, retina_masks=True, verbose=False,
                                        device=self.device)[0]
            if result.masks is None:
                continue
            masks = (result.masks.data.cpu() > 0.5).float()
            for mask, c, conf in zip(masks, result.boxes.cls.cpu().long(), result.boxes.conf.cpu()):
                maps[i, c] = torch.maximum(maps[i, c], mask * conf)
        return maps
