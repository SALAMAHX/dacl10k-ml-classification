"""Turn YOLO instance predictions into semantic (one yes/no map per class) masks.

Policy: keep instances with confidence >= conf (applied by the caller through predict(conf=...));
each instance mask is binarised at 0.5; masks of the same class are merged with a logical OR; masks of
different classes are NOT made exclusive, so overlapping classes stay overlapping, as in the ground
truth. Native YOLO box/mask mAP is never compared with semantic mIoU.
"""
import torch


def instances_to_semantic(masks, classes, n_classes, scores=None, conf=0.0):
    """masks: (N, H, W) float/bool, classes: (N,) int, returns bool (n_classes, H, W)."""
    height, width = (masks.shape[-2:] if len(masks) else (0, 0))
    out = torch.zeros(n_classes, height, width, dtype=torch.bool)
    for i in range(len(masks)):
        if scores is not None and float(scores[i]) < conf:
            continue
        c = int(classes[i])
        out[c] |= masks[i] > 0.5
    return out
