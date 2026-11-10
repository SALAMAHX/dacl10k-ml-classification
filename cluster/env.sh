# Shared settings for the cluster scripts (sourced, not run). Edit here, not in each script.
# Module names: `module spider python` / `module spider opencv` list what a cluster offers.
module load StdEnv/2023 python/3.12 opencv

VENV="$HOME/envs/dacl10k"            # Python packages, created once by cluster/setup_env.sh
export HF_HUB_OFFLINE=1              # compute nodes have no internet: use the pre-downloaded weights
export YOLO_OFFLINE=1
