# Data

The dataset is not included in this repository. Everything in `data/` except this file is ignored by git.

## dacl10k v2

The dataset is dacl10k (Flotzinger et al., WACV 2024): 9,920 bridge-inspection images with polygon labels for 19 classes (13 damage types and 6 bridge components).

| Split | Images | Labels | Used here as |
|---|---|---|---|
| train | 6,935 | public | training |
| validation | 975 | public | **all reported results** |
| test | 2,010 | not public | not used |

Download it in either of two ways:

```bash
python scripts/prepare_data.py --download      # Hugging Face mirror Voxel51/dacl10k (FiftyOne format) -> data/raw/, then builds the cache
```

Or get it from the official toolkit at https://github.com/phiyodr/dacl10k-toolkit. The scripts expect the FiftyOne layout: `samples.json` and `data/*.jpg`.

**Licence:** the dacl10k authors release the data under **CC BY-NC 4.0** (non-commercial use, attribution required). The Hugging Face mirror's card states CC BY 4.0. Follow the stricter, original licence and cite:

> J. Flotzinger, P. J. Rösch, T. Braml. *dacl10k: Benchmark for Semantic Bridge Damage Segmentation.* WACV 2024. arXiv:2309.00460.

## Layout after preparation

```
data/raw/            samples.json, data/*.jpg            ($DACL_RAW)
data/sq640_19/       train_img.npy, train_t32.npy, train_names.csv,
                     validation_img.npy, validation_t32.npy, validation_names.csv, meta.json   ($DACL_CACHE, about 23 GB)
```

Set `DACL_RAW`, `DACL_CACHE` and `DACL_RUNS` to keep the data, the cache or the training runs somewhere else, for example on a larger disk.
