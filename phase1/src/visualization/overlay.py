"""Draw per-class masks on a photo with one fixed colour per defect class."""
import numpy as np

CLASSES = ["Crack", "ACrack", "Efflorescence", "Rust", "Cavity", "Spalling", "ExposedRebars"]
COLORS = np.array([[230, 25, 75], [245, 130, 48], [60, 180, 75], [0, 130, 200],
                   [145, 30, 180], [255, 225, 25], [70, 240, 240]], dtype=float) / 255.0


def overlay(rgb, masks, alpha=0.5, outlines=True, ax=None):
    """rgb uint8 (H, W, 3); masks bool (7, H, W). Overlapping classes are filled with the MEAN of their colours and
    every class is outlined in its own colour, so no class is hidden by another. Returns a float image in [0, 1]."""
    img = rgb.astype(float) / 255.0
    stack = masks.astype(float)
    count = stack.sum(0)
    mix = np.einsum("chw,cx->hwx", stack, COLORS)
    on = count > 0
    img[on] = (1 - alpha) * img[on] + alpha * (mix[on] / count[on][:, None])
    if ax is not None and outlines:
        for j in range(len(CLASSES)):
            if masks[j].any():
                ax.contour(masks[j].astype(float), levels=[0.5], colors=[COLORS[j]], linewidths=1.2)
    return img
