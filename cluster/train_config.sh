#!/bin/bash
# GPU job: train one config (any configs/experiments/seg*.json) with its own settings, then score it on validation.
# Usage, from the project folder (one job per config runs them side by side):
#   sbatch --account=<allocation>_gpu --partition=gpubase_bygpu_b2 --gres=gpu:a100:1 --time=0-11:00 \
#          --job-name=bs8 cluster/train_config.sh configs/experiments/seg7_segformer_b2_plateau_bs8.json
# Resubmitting after a time limit continues from the last finished epoch.
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-12:00
#SBATCH --output=results/logs/slurm-%x-%j.out
source cluster/env.sh
set -e
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv
NAME=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['name'])" "$1")
python -m src.training.segmentation "$1" --resume
python -m src.evaluation.semantic "results/checkpoints/$NAME.pt"
