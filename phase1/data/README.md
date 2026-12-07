# data/ — how to get the DACL10K dataset

The dataset is **not** stored on GitHub (about 5 GB, license CC BY-NC 4.0).
Git ignores everything in this folder except this file.

## Steps (run from the project folder)

1. Download (about 5 GB):
   ```bash
   curl -L -C - -o data/dacl10k_v2_devphase.zip \
     https://dacl10k.s3.eu-central-1.amazonaws.com/dacl10k-challenge/dacl10k_v2_devphase.zip
   ```
2. Check the download. The output must be
   `dcbcd5fb82699076a2c7f3a72492a9ef798870e0ca1f0c9399360f273ea95260`:
   ```bash
   shasum -a 256 data/dacl10k_v2_devphase.zip
   ```
3. Unzip:
   ```bash
   mkdir -p data/dacl10k && unzip -q data/dacl10k_v2_devphase.zip -d data/dacl10k
   ```

## Result

```
data/dacl10k/dacl10k_v2_devphase/
├── annotations/
│   ├── train/        6,935 .json files
│   └── validation/     975 .json files
└── images/
    ├── train/        6,935 .jpg files
    ├── validation/     975 .jpg files
    └── testdev/      1,012 .jpg files (no labels, not used)
```

The notebook also creates `data/cache/images_224.npy` (all photos resized to 224×224, about 1.2 GB)
so that later runs are faster. It is rebuilt automatically if deleted.

Source: <https://github.com/phiyodr/dacl10k-toolkit>. Citation: J. Flotzinger, P. J. Rösch and
T. Braml, "dacl10k: Benchmark for Semantic Bridge Damage Segmentation," WACV 2024.
