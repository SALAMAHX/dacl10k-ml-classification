#!/bin/bash
# GPU job: post-training analysis of one checkpoint on the validation split (src/seg_posthoc.py):
# flip TTA, cross-validated per-class thresholds, validation loss, FP16 and int8 quantisation.
#   sbatch --account=<allocation>_gpu --partition=gpubase_bygpu_b2 --gres=gpu:a100:1 --time=0-03:00 \
#          --job-name=ph_<name> cluster/posthoc.sh results/checkpoints/<name>.pt
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=results/logs/slurm-%x-%j.out
source cluster/env.sh
set -e
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m src.evaluation.posthoc "$1"
