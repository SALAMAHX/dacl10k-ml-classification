#!/bin/bash
# GPU job: run any project script. Usage:
#   sbatch --account=<allocation>_gpu --partition=gpubase_bygpu_b2 --gres=gpu:a100:1 --time=0-01:00 \
#          --job-name=<name> cluster/gpu_script.sh scripts/make_qualitative.py
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=results/logs/slurm-%x-%j.out
source cluster/env.sh
set -e
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv
python "$@"
