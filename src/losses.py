"""Training loss: BCE + soft Dice over the 19 independent sigmoid channels, masked by the valid-pixel map v (B,1,H,W)."""
import torch, torch.nn.functional as F


def bce(lg, y, v):
    """Mean binary cross-entropy over valid pixels and classes."""
    l = F.binary_cross_entropy_with_logits(lg.float(), y, reduction="none")
    return (l * v).sum() / v.expand_as(l).sum().clamp(min=1)


def soft_dice(lg, y, v, eps=1.0):
    """1 - mean over classes of the soft Dice, with sums over the whole batch (B, H, W) per class, so that images without a class do not
    produce 0/0 terms."""
    p = torch.sigmoid(lg.float()) * v; t = y * v
    inter = (p * t).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + t.sum((0, 2, 3))
    return 1 - ((2 * inter + eps) / (den + eps)).mean()


def bce_dice(lg, y, v, dice_w=1.0):
    return bce(lg, y, v) + dice_w * soft_dice(lg, y, v)
