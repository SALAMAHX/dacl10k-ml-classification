"""Small helpers shared by every training script (classification and segmentation)."""
import random

import numpy as np
import torch


def set_seed(seed):
    """Same seed -> same shuffling and same initial head weights (GPU maths may still vary slightly)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():          # Apple-silicon GPU
        return torch.device("mps")
    return torch.device("cpu")
