#!/bin/bash
# One-time setup on a LOGIN node (they have internet; compute nodes do not).
# Usage, from the project folder:   bash cluster/setup_env.sh /path/to/dacl10k_v2_devphase
set -e
DATA_ROOT="$(realpath "${1:?give the dataset folder (the one with images/ and annotations/)}")"
test -d "$DATA_ROOT/images" && test -d "$DATA_ROOT/annotations" || { echo "no images/ or annotations/ in $DATA_ROOT"; exit 1; }
source cluster/env.sh

# 1. Python packages. torch comes from the Alliance wheelhouse (built for its GPUs);
#    OpenCV comes from the opencv module loaded in env.sh, so pip does not install it.
test -d "$VENV" || virtualenv --no-download "$VENV"
source "$VENV/bin/activate"
pip install --no-index --upgrade pip
pip install --no-index torch torchvision
pip install -r requirements.txt

# 2. Where the dataset is on this machine.
echo "{\"data_root\": \"$DATA_ROOT\"}" > configs/dataset/local.json

# 3. Every pretrained weight file the jobs will need, while there is internet.
HF_HUB_OFFLINE=0 YOLO_OFFLINE=0 python cluster/download_weights.py

python -c "import torch, cv2, segmentation_models_pytorch, ultralytics; print('torch', torch.__version__, '| CUDA build', torch.version.cuda)"
echo "setup done. Next: sbatch cluster/prepare.sh"
