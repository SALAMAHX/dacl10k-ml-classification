#!/bin/bash
# GPU job: canonical evaluation of trained models (scripts/evaluate_models.py), one pass over a split.
#   sbatch --account=<allocation>_gpu --partition=gpubase_bygpu_b2 --gres=gpu:a100:1 --time=0-03:00 \
#          --job-name=canon_val cluster/evaluate.sh --split val --models <experiment ids...>
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=results/logs/slurm-%x-%j.out
source cluster/env.sh
set -e
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/evaluate_models.py "$@"
