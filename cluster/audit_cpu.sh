#!/bin/bash
# CPU job: run a read-only audit script. Usage: sbatch --account=<allocation>_cpu --partition=cpubase_bycore_b1 \
#   --time=0-01:00 cluster/audit_cpu.sh scripts/audit_dataset.py
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=results/logs/slurm-%x-%j.out
source cluster/env.sh
set -e
source "$VENV/bin/activate"
python "$@"
