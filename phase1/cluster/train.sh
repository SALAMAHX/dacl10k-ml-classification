#!/bin/bash
# GPU job: train + score one or more benchmark models (segformer, deeplab, unet, yolo).
# Usage, from the project folder (one job per model runs them side by side):
#   sbatch --account=<allocation> --job-name=segformer cluster/train.sh segformer
# No model names = all four, one after another. Resubmitting the same command after a job hits
# its time limit continues from the last finished epoch.
# Set for Narval (A100 40 GB). On Rorqual, Fir or Nibi (H100s) add --gpus-per-node=h100:1 to the
# sbatch line instead.
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-12:00
#SBATCH --output=results/logs/slurm-%x-%j.out
source cluster/env.sh
set -e
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/run_benchmark.py --require-gpu ${1:+--models "$@"}
