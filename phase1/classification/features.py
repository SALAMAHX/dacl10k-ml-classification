"""Handcrafted image features for the classical (scikit-learn) baselines.

A classical model cannot look at raw pixels well, so WE decide what to measure:
  - mean grey level        : how bright the photo is
  - grey standard deviation: how much contrast it has
  - edge density (Canny)   : fraction of pixels lying on a sharp edge (cracks are thin edges)
  - mean edge strength     : average Sobel gradient magnitude
  - HOG                    : histograms of edge directions in small cells (local shape)
"""
from pathlib import Path

import numpy as np
from skimage.feature import canny, hog
from skimage.filters import sobel

from src.data.dataset import load_image

FEATURE_SIZE = 128                       # photos are shrunk to 128 x 128 grey for features
SIMPLE_FEATURE_NAMES = ["grey_mean", "grey_std", "edge_density", "edge_strength"]


def handcrafted_features(path, size=FEATURE_SIZE):
    """One photo -> one 1-D feature vector (4 simple numbers + 1,764 HOG numbers)."""
    grey = np.asarray(load_image(path, size).convert("L"), dtype=np.float32) / 255.0
    edges = canny(grey, sigma=2.0)                     # True where Canny finds an edge
    simple = [grey.mean(), grey.std(), edges.mean(), sobel(grey).mean()]
    hog_vector = hog(grey, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    return np.concatenate([simple, hog_vector]).astype(np.float32)


def extract_features(paths, cache_path=None, n_jobs=4):
    """Features for many photos (in parallel), cached to an .npy file after the first run."""
    from joblib import Parallel, delayed
    if cache_path and Path(cache_path).exists():
        return np.load(cache_path)
    features = np.stack(Parallel(n_jobs=n_jobs)(delayed(handcrafted_features)(p) for p in paths))
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, features)
    return features
