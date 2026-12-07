"""Lightweight end-to-end check on CPU with a tiny synthetic dataset (no download, no GPU, no pretrained weights needed).

  python scripts/smoke_test.py

Creates 6 train + 4 validation synthetic images with polygons in a temporary folder, then runs: prepare_data -> dataset_stats -> train
(U-Net, 2 optimizer steps, flip and zoom_flip_color, defect-aware crops, resume) -> evaluate -> failure_analysis -> inference_tta_thresholds
-> predict -> make_figures (from the committed results/), and checks the configs. It verifies that the code runs end to end, not the reported numbers."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, cv2, yaml


def synthetic(raw, rng):
    (raw / "data").mkdir(parents=True); samples = []
    for split, n in [("train", 6), ("validation", 4)]:
        for i in range(n):
            h, w = rng.integers(500, 900), rng.integers(700, 1200); img = rng.integers(60, 200, (h, w, 3), dtype=np.uint8)
            x0, y0 = rng.uniform(.1, .5, 2); polys = [{"label": "Crack", "points": [[[x0, y0], [x0 + .3, y0 + .02], [x0 + .3, y0 + .03], [x0, y0 + .01]]]},
                                                      {"label": "Spalling", "points": [[[.6, .6], [.65, .6], [.65, .64], [.6, .64]]]},
                                                      {"label": "Bearing", "points": [[[.1, .7], [.4, .7], [.4, .95], [.1, .95]]]}]
            for p in polys:
                cv2.fillPoly(img, [np.round(np.array(p["points"][0]) * [w, h]).astype(np.int32)], (20, 20, 20))
            f = f"data/{split}_{i}.jpg"; cv2.imwrite(str(raw / f), img)
            samples.append({"filepath": f, "tags": [split], "semseg_ground_truth_filled": {"polylines": polys}})
    json.dump({"samples": samples}, open(raw / "samples.json", "w"))


def run(env, *args):
    print(">", " ".join(args), flush=True); subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)


def main():
    for f in (ROOT / "configs").rglob("*.yaml"):
        cfg = yaml.safe_load(open(f)); assert cfg, f
        if f.name != "checkpoints.yaml":
            assert set(cfg) <= {"name", "model", "aug", "crops", "cutmix", "epochs", "bs", "accum", "lr", "dec_lr_factor", "wd", "warmup", "warmup_start",
                                "seed", "init", "save_best", "min_delta", "eval_bs"}, f
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); raw, cache, runs = t / "raw", t / "cache", t / "runs"; synthetic(raw, np.random.default_rng(0))
        env = {**os.environ, "DACL_RAW": str(raw), "DACL_CACHE": str(cache), "DACL_RUNS": str(runs), "PYTHONUTF8": "1"}
        common = ["--device", "cpu", "--pretrained", "0", "--bs", "2", "--accum", "1", "--max_steps", "2", "--eval_bs", "2", "--warmup", "1"]
        run(env, "scripts/prepare_data.py", "--jobs", "1")
        run(env, "scripts/dataset_stats.py", "--out", str(t / "stats"))
        run(env, "scripts/train.py", "--config", "configs/benchmark/unet_r50.yaml", *common, "--epochs", "1")
        run(env, "scripts/train.py", "--config", "configs/benchmark/unet_r50.yaml", *common, "--epochs", "2", "--resume")
        run(env, "scripts/train.py", "--model", "unet", "--name", "crops", "--aug", "flip", "--crops", "defect", *common, "--epochs", "1")
        run(env, "scripts/evaluate.py", "--keys", "unet_best,unet_ep80", "--device", "cpu", "--out", str(t / "eval"))
        run(env, "scripts/failure_analysis.py", "--keys", "unet_ep80", "--device", "cpu", "--out", str(t / "fail"))
        run(env, "scripts/inference_tta_thresholds.py", "--keys", "unet_ep80", "--device", "cpu", "--out", str(t / "tta"))
        run(env, "scripts/predict.py", "--checkpoint", str(runs / "unet_r50_s42" / "ckpt" / "latest.pt"), "--model", "unet", "--input", str(raw / "data"),
            "--output", str(t / "pred"), "--device", "cpu", "--tta")
        with np.load(t / "pred" / "validation_0.npz") as m: assert m["masks"].shape[0] == 19
        import pandas as pd
        c = pd.read_csv(t / "eval" / "comparison.csv"); assert len(c) == 2 and c.miou19.between(0, 1).all()
        assert len(pd.read_csv(runs / "unet_r50_s42" / "metrics.csv")) == 2, "resume did not add epoch 2"
        run(env, "scripts/make_figures.py", "--out", str(t / "figs"))              # figures from the committed results/
        assert len(list((t / "figs").glob("fig*.pdf"))) == 13
    import runpy
    for s in ("cropping_study", "inference_resolution"):                    # need DINOv2 checkpoints and the real data: import check only
        runpy.run_path(str(ROOT / "scripts" / f"{s}.py"), run_name="import_check")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
