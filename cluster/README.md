# Training on the Digital Research Alliance of Canada clusters

The benchmark runs unchanged on the Alliance GPUs: `src/training/utils.py::get_device` picks CUDA whenever
PyTorch can see a GPU, and the jobs below pass `--require-gpu`, so a job that got no GPU stops at once
instead of training on CPU. The log's first lines show which GPU was used (`nvidia-smi` and
`device: cuda NVIDIA H100 ...`).

## Where the GPUs are

GPUs exist only on **compute nodes**, which you reach by submitting a job (`sbatch`). Login nodes
have no GPU, so never train there.

| cluster | GPU | request in a job | login host |
|---|---|---|---|
| Rorqual | H100 80 GB | `--gpus-per-node=h100:1` | `rorqual.alliancecan.ca` |
| Fir | H100 80 GB | `--gpus-per-node=h100:1` | `fir.alliancecan.ca` |
| Nibi | H100 80 GB | `--gpus-per-node=h100:1` | `nibi.alliancecan.ca` |
| Narval | A100 40 GB | `--gpus-per-node=a100:1` | `narval.alliancecan.ca` |
| Trillium | H100 80 GB | GPU nodes of 4 H100s; see SciNet's Trillium docs | see SciNet's docs |

One model at 512 px, batch 8, needs well under 40 GB, so any of these is enough. A smaller slice
of an H100 (`--gpus-per-node=h100_3g.40gb:1`) often starts sooner. Check the current GPU types on a
cluster with `sinfo -o "%G" | grep gpu`.

You need an Alliance account sponsored by your supervisor. Their allocation name looks like
`def-<supervisor>`; `sshare -U` on a login node lists the accounts you can use. Pass it to every
`sbatch` as `--account=def-...`.

## Steps

**1. Copy code and data from the Mac** (SSH asks for your Alliance password and second factor).
Project space (`~/projects/def-<supervisor>/$USER`) is backed up; scratch is purged after 60 days.

```bash
CL=USERNAME@rorqual.alliancecan.ca
DEST=projects/def-SUPERVISOR/USERNAME
rsync -av --exclude .venv --exclude results/cache --exclude results/yolo --exclude '*.pt' \
      --exclude configs/dataset/local.json ~/Desktop/dacl10k_ml_classification/ $CL:$DEST/dacl10k_ml_classification/
rsync -av "$HOME/Desktop/ML PROJECT 2/data/dacl10k/dacl10k_v2_devphase/" $CL:$DEST/dacl10k_v2_devphase/
```

**2. Set up once, on the login node** (installs packages, writes `configs/dataset/local.json`, downloads the
pretrained weights, because compute nodes have no internet):

```bash
cd ~/projects/def-SUPERVISOR/$USER/dacl10k_ml_classification
bash cluster/setup_env.sh ~/projects/def-SUPERVISOR/$USER/dacl10k_v2_devphase
```

**3. Build the 512 px cache and run the tests** (CPU job, about 10–30 min):

```bash
sbatch --account=def-SUPERVISOR cluster/prepare.sh
```

**4. Train**, one GPU job per model so they run side by side:

```bash
for m in segformer deeplab unet yolo; do
  sbatch --account=def-SUPERVISOR --job-name=$m cluster/train.sh $m
done
```

Each job may run for up to 12 h. If one reaches the limit, submit the same line again: training
continues after the last finished epoch (YOLO from its own `last.pt`).

**5. Follow progress and get the results**

```bash
squeue -u $USER                                  # waiting (PD) or running (R)
tail -f results/logs/seg7_segformer_b2.log       # one line per epoch
python scripts/run_benchmark.py --plan                   # done / partial / new per model
```

Copy `results/metrics/`, `results/logs/` and `results/yolo/*/results.csv` back to the Mac with
`rsync` in the other direction. Checkpoints (`results/checkpoints/*.pt`) are only needed for the
final test evaluation and for inference.

## What runs in a job

`cluster/train.sh` loads the modules from `cluster/env.sh`, activates the environment, prints the
GPU, then runs `run_benchmark.py --require-gpu --models <name>`. For a semantic model that means
`src/training/segmentation.py` (30 epochs, best epoch kept by validation mIoU, a resume checkpoint after every
epoch) followed by `src/evaluation/semantic.py` on the validation split. For YOLO it means
`src/training/yolo.py` and `src/evaluation/yolo.py` (label conversion, Ultralytics training, scoring with the same pixel IoU). The
test split is never touched.

## Not yet tried on a cluster

These scripts were checked on a Mac (syntax, weight download, the GPU guard), not on an Alliance
cluster. Things that can differ from cluster to cluster:

* module names and versions in `cluster/env.sh` (`module spider python`, `module spider opencv`);
* whether a package in `requirements.txt` is in the Alliance wheelhouse (pip then fetches it from
  PyPI, which works on login nodes);
* real training time per model on an H100 or A100: read it from the first epoch's line in the log.


## Added in the 2026-11 audit

* `cluster/evaluate.sh`: canonical evaluation of any set of checkpoints (`scripts/evaluate_models.py`), validation or test.
* `cluster/gpu_script.sh`: run any project script on a GPU (figures, the inference benchmark, qualitative comparison).
* `cluster/audit_cpu.sh`: run a read-only audit script on CPU (`scripts/audit_dataset.py`).
* `cluster/train_yolo_config.sh`: train and score one YOLO config.
* **Nodes are shared with other users' jobs.** Timing measured while another job is active varies (the same SegFormer-B5 gave
  34 ms on an idle GPU and 57 ms in a contended run). Benchmark on an idle GPU and report the spread.
* The project folder is limited to 500 K files (72 % used at audit time); keep an eye on `results/cache/` and the YOLO dataset copies.
