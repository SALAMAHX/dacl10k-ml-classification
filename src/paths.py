"""Data and output locations. Override with environment variables; the defaults are folders inside the repository (ignored by git)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("DACL_RAW", ROOT / "data" / "raw"))          # dacl10k v2 images + samples.json (Hugging Face: Voxel51/dacl10k)
CACHE = Path(os.environ.get("DACL_CACHE", ROOT / "data" / "sq640_19"))  # 640 x 640 cache written by scripts/prepare_data.py
RUNS = Path(os.environ.get("DACL_RUNS", ROOT / "runs"))                 # one folder per training run (config, metrics, checkpoints)
