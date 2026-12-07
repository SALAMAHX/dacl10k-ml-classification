#!/bin/bash
# GPU job: train and score one YOLO config (configs/experiments/yolo7_*.json) on validation.
# Usage, from the project folder:
#   sbatch --account=<allocation>_gpu --partition=gpubase_bygpu_b2 --gres=gpu:a100:1 --time=0-04:00 \
#          --job-name=y_adamw3e-4 cluster/train_yolo_config.sh configs/experiments/yolo7_tune_adamw3e-4.json
# Resubmitting after a time limit continues from the last finished epoch.
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-04:00
#SBATCH --output=results/logs/slurm-%x-%j.out
source cluster/env.sh
set -e
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/run_benchmark.py --require-gpu --config "$1"
