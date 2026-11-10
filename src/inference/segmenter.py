"""One interface for every trained segmentation model: RGB photo in, per-class masks out.

    seg = Segmenter("results/checkpoints/seg7_tune_b5_adamw6e-5_dec10.pt")
    out = seg.predict(rgb_uint8_array)            # (H, W, 3), RGB
    out["masks"]      # bool (7, H, W) at the photo's own size
    out["timing_ms"]  # preprocessing / network / postprocessing, measured separately

The pipeline is the same one used for evaluation: the photo is squashed to 512 x 512, normalised with the ImageNet
mean and standard deviation, the network gives one probability map per class, and the maps are upsampled (bilinear)
to the photo's size before the per-class threshold. YOLO checkpoints (`best.pt`) are converted from instance masks to
per-class masks (union), with the documented confidence of 0.25.
"""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD

CLASSES = ["Crack", "ACrack", "Efflorescence", "Rust", "Cavity", "Spalling", "ExposedRebars"]
SIZE = 512


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


class Segmenter:
    def __init__(self, checkpoint, device=None, thresholds=0.5, conf=0.25):
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.thresholds = torch.as_tensor(thresholds, dtype=torch.float32, device=self.device)
        self.checkpoint, self.conf = str(checkpoint), conf
        self.is_yolo = Path(checkpoint).suffix == ".pt" and "yolo" in str(checkpoint).lower()
        if self.is_yolo:
            from ultralytics import YOLO
            self.net = YOLO(str(checkpoint))
        else:
            from src.models.segmentation import build_model
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if ck["config"]["image_size"] != SIZE:
                raise ValueError(f"{checkpoint}: trained at {ck['config']['image_size']} px, this interface uses {SIZE}")
            if list(ck["class_names"]) != CLASSES:
                raise ValueError(f"{checkpoint}: unexpected classes {ck['class_names']}")
            self.net = build_model(ck["config"], pretrained=False)
            self.net.load_state_dict(ck["state_dict"])
            self.net.to(self.device).eval()
            self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
            self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def predict(self, rgb):
        """rgb: uint8 array (H, W, 3). Returns {"masks", "probs" (None for YOLO), "timing_ms"}."""
        h, w = rgb.shape[:2]
        t0 = time.perf_counter()
        small = np.array(Image.fromarray(rgb).resize((SIZE, SIZE), Image.BILINEAR))
        if self.is_yolo:
            _sync(self.device); t1 = time.perf_counter()
            r = self.net.predict(small[:, :, ::-1], imgsz=SIZE, conf=self.conf, retina_masks=True, verbose=False,
                                 device=0 if self.device.type == "cuda" else "cpu")[0]
            _sync(self.device); t2 = time.perf_counter()
            sem = torch.zeros(len(CLASSES), SIZE, SIZE, device=self.device)
            if r.masks is not None:
                for m, c in zip(r.masks.data, r.boxes.cls.long()):
                    sem[int(c)] = torch.maximum(sem[int(c)], m.to(self.device).float())
            probs = None
            masks = F.interpolate(sem[None], size=(h, w), mode="bilinear", align_corners=False)[0] >= 0.5
        else:
            x = torch.from_numpy(small).to(self.device).permute(2, 0, 1)[None].float() / 255.0
            x = (x - self.mean) / self.std
            _sync(self.device); t1 = time.perf_counter()
            prob = torch.sigmoid(self.net(x))
            _sync(self.device); t2 = time.perf_counter()
            probs = F.interpolate(prob, size=(h, w), mode="bilinear", align_corners=False)[0]
            t = self.thresholds.view(-1, 1, 1) if self.thresholds.ndim else self.thresholds
            masks = probs >= t
        _sync(self.device); t3 = time.perf_counter()
        return {"masks": masks.cpu().numpy(), "probs": None if probs is None else probs.cpu().numpy(),
                "timing_ms": {"preprocess": 1000 * (t1 - t0), "network": 1000 * (t2 - t1),
                              "postprocess": 1000 * (t3 - t2)}}
