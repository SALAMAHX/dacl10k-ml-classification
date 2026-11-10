"""# 05 — Inference: using a trained model on new images

Training produces a **checkpoint**: a `.pt` file holding the learned weights and everything needed to
use them correctly: class names, thresholds, image size and the normalisation numbers. `classification/predict.py`
needs only that file and an image; no dataset, no training code.

This script:
1. loads the best binary and multilabel checkpoints,
2. predicts on labelled test photos (so we can compare against the truth) and on unlabelled testdev photos,
3. **verifies** that a reloaded checkpoint gives exactly the same scores as during evaluation,
4. runs the command-line tool, and shows how a RealSense camera frame would be passed in.

Run from the project folder: .venv/bin/python classification/scripts/05_inference.py
or cell by cell in VS Code (the # %% lines mark the cells).
"""

# %%
import sys
from pathlib import Path

try:
    PROJECT = Path(__file__).resolve().parents[2]       # run as a whole script
except NameError:                                       # run cell by cell: no __file__
    PROJECT = Path.cwd().parent if Path.cwd().name == "scripts" else Path.cwd()
sys.path.insert(0, str(PROJECT))           # so `import src...` finds our project code
FIGURES, METRICS = PROJECT / "results" / "figures", PROJECT / "results" / "metrics"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 100, "axes.grid": False})
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
import json, subprocess
import torch
from src.data.dataset import CLASSES, load_table, make_loader
from classification.evaluate import predict_loader
from classification.predict import load_checkpoint, predict_array, predict_file, save_visualization
from src.training.utils import get_device

df = load_table()
test = df[df.subset == "test"]
binary_runs = pd.read_csv(METRICS / "binary_runs.csv")
best_binary = binary_runs.sort_values("val F1", ascending=False).iloc[0]["run"]
ml = [json.loads(p.read_text()) for p in METRICS.glob("multilabel_*_summary.json")]
best_multi = max(ml, key=lambda s: s["best_val_f1"])["name"]
CKPT = PROJECT / "results" / "checkpoints"
print("best binary checkpoint (by validation F1):    ", best_binary)
print("best multilabel checkpoint (by validation F1):", best_multi)

INTERACTIVE = "ipykernel" in sys.modules   # True when run cell by cell in VS Code / Jupyter


def show_figure():
    """Show the figure when run cell by cell; as a plain script just close it (it is saved)."""
    if INTERACTIVE:
        plt.show()
    else:
        plt.close("all")


# %% [markdown]
# ## 1. What is inside a checkpoint?


# %%
binary_model, binary_meta = load_checkpoint(CKPT / f"{best_binary}.pt")      # CPU is fine for single images
multi_model, multi_meta = load_checkpoint(CKPT / f"{best_multi}.pt")
for k, v in binary_meta.items():
    if k not in ("state_dict", "config"):
        print(f"{k:<22s} {v}")
print(f"{'state_dict':<22s} {len(binary_meta['state_dict'])} weight tensors")


# %% [markdown]
# `load_checkpoint` rebuilds an *empty* ResNet-18 with the right number of outputs, then fills in the
# saved weights. `preprocessing` records the exact steps (EXIF-rotate, RGB, resize, ImageNet mean/std);
# `classification/predict.py` reuses the training code's own functions, so inference can't drift from training.


# %% [markdown]
# ## 2. Predictions on labelled test photos


# %%
examples = pd.concat([test[test.Crack == 1].sample(2, random_state=5), test[test.Crack == 0].sample(2, random_state=5)])
out_dir = PROJECT / "results" / "predictions"
for _, r in examples.iterrows():
    b = predict_file(binary_model, binary_meta, r["image_path"])[0]          # (class, prob, yes/no)
    m = predict_file(multi_model, multi_meta, r["image_path"])
    true = [c for c in CLASSES if r[c] == 1]
    print(f"{r['filename']}:  true Crack={int(r['Crack'])}  ->  binary model P(Crack)={b[1]:.2f} ({'YES' if b[2] else 'no'})")
    print(f"    multilabel predicted: {[c for c, p, yes in m if yes]}")
    print(f"    multilabel truth:     {true}\n")
    save_visualization(r["image_path"], m, out_dir / f"{Path(r['filename']).stem}_multilabel.png")
print("picture saved to", str(out_dir / f"{Path(examples.iloc[0]['filename']).stem}_multilabel.png"))


# %% [markdown]
# ## 3. Unlabelled photos (official testdev): predictions only, no scores possible


# %%
for _, r in df[df.subset == "unlabeled"].sample(3, random_state=2).iterrows():
    b = predict_file(binary_model, binary_meta, r["image_path"])[0]
    m = predict_file(multi_model, multi_meta, r["image_path"])
    print(f"{r['filename']}: P(Crack)={b[1]:.2f} | multilabel: {[c for c, p, yes in m if yes]}")
print("\n(no ground truth exists for testdev, so these predictions cannot be scored)")


# %% [markdown]
# ## 4. Verification: does a reloaded checkpoint reproduce the evaluation scores?
#
# Script 03 evaluated the model in batches through a `DataLoader`. Here we reload the checkpoint from
# disk and predict photo by photo through `predict.py`'s path. If the preprocessing or weights differed
# in any way, the probabilities would not match.


# %%
sample = test.sample(32, random_state=0)
device = get_device()
gpu_model, meta = load_checkpoint(CKPT / f"{best_binary}.pt", device)
_, batch_probs, _ = predict_loader(gpu_model, make_loader(sample, ["Crack"], batch_size=16, image_size=meta["image_size"], num_workers=0), device)
single_probs = np.array([predict_file(binary_model, binary_meta, p)[0][1] for p in sample["image_path"]])
difference = np.abs(batch_probs.ravel() - single_probs).max()
print(f"largest difference between batch (GPU) and single-image (CPU) probabilities: {difference:.2e}")
assert difference < 1e-3, "reloaded checkpoint does not reproduce evaluation"
print("checkpoint reload test passed")


# %% [markdown]
# ## 5. The command-line tool (what you would run on the robot's computer)


# %%
cmd = [sys.executable, str(PROJECT / "src" / "predict.py"), "--checkpoint", str(CKPT / f"{best_multi}.pt"),
       "--image", examples.iloc[1]["image_path"], "--out", str(out_dir)]
print(" ".join(Path(c).name if i in (0, 1) else c for i, c in enumerate(cmd)), "\n")
print(subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT).stdout)


# %% [markdown]
# ## 6. RealSense frames
#
# A RealSense colour stream delivers each frame as a `numpy` array of shape (H, W, 3), typically 640×480
# or 1280×720. `predict_array` accepts exactly that. **Colour order matters:** if the stream is configured as
# `rs.format.bgr8` (common with OpenCV), pass `bgr=True`; for `rs.format.rgb8`, leave it `False`. A
# wrong colour order silently hurts accuracy.
#
# ```python
# import pyrealsense2 as rs
# pipeline, config = rs.pipeline(), rs.config()
# config.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)
# pipeline.start(config)
# frame = np.asanyarray(pipeline.wait_for_frames().get_color_frame().get_data())   # (720, 1280, 3) RGB
# print(predict_array(multi_model, multi_meta, frame, bgr=False)[:5])
# ```
#
# Saved frames (`.png` / `.jpg`) work directly with `classification/predict.py --image frames_folder/`.
# Below we *simulate* the API with a DACL10K photo resized to 640×480. This tests that the code path
# works; it says **nothing** about accuracy on real UGV imagery.


# %%
from PIL import Image
frame = np.asarray(Image.open(examples.iloc[0]["image_path"]).convert("RGB").resize((640, 480)))
print("simulated frame:", frame.shape, frame.dtype)
for name, p, yes in predict_array(multi_model, multi_meta, frame)[:5]:
    print(f"  {name:<14s} {p:.3f} {'YES' if yes else ''}")


# %% [markdown]
# **Before trusting the model on the UGV:** UGV frames differ from DACL10K (camera, resolution, distance
# to the wall, motion blur, lighting, viewing angle). That is **domain shift**, and its effect is
# unknown until we label a few hundred UGV frames and evaluate on them. See `THESIS_EXTENSION.md`, section 3.
