#!/bin/bash
# CPU job, once: build the 512 px photo + mask cache and run the tests (no GPU needed).
# Usage, from the project folder:   sbatch --account=def-YOURPI cluster/prepare.sh
#SBATCH --job-name=dacl10k-prepare
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=0-02:00
#SBATCH --output=results/logs/slurm-%x-%j.out
source cluster/env.sh
set -e
source "$VENV/bin/activate"
python -m src.data.segmentation 512
python -m pytest tests -q
python scripts/run_benchmark.py --plan
