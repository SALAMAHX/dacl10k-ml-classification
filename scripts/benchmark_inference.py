"""Accuracy-independent cost of the final models: size, FLOPs, latency, throughput, memory.

For every model in configs/final_models.json, on the GPU this job runs on:
  * parameters and fp32 weight size (MB)
  * FLOPs of one 512 x 512 forward pass (torch FlopCounterMode: convolutions and matrix products only, 2 x MACs)
  * batch-1 NETWORK latency: 30 warm-up passes, then 200 passes timed with CUDA events; median, 5th/95th percentile, std
  * batch-8 network throughput (images / second)
  * peak GPU memory during batch-1 inference
  * END-TO-END time on one real photo of median size (preprocess / network / postprocess, each synchronised):
    decoding the JPEG is NOT included, the photo is already an RGB array
Everything is measured in two rounds in the same job so that run-to-run variability is visible. Results are
A100 numbers: they are not UGV deployment times.

    python scripts/benchmark_inference.py
"""
import csv
import json
import platform
import statistics as st
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import load_table                                           # noqa: E402
from src.inference.segmenter import Segmenter                                # noqa: E402

RES = ROOT / "results"
dev = torch.device("cuda")


def raw_network(seg):
    net = seg.net.model if seg.is_yolo else seg.net
    return net.float().to(dev).eval()


@torch.no_grad()
def time_network(net, batch, warmup, runs):
    x = torch.randn(batch, 3, 512, 512, device=dev)
    for _ in range(warmup):
        net(x)
    torch.cuda.synchronize()
    ms = []
    for _ in range(runs):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); net(x); b.record(); torch.cuda.synchronize()
        ms.append(a.elapsed_time(b))
    return ms


def stats(ms):
    q = np.percentile(ms, [5, 95])
    return {"median": round(st.median(ms), 2), "p5": round(float(q[0]), 2), "p95": round(float(q[1]), 2), "std": round(st.pstdev(ms), 2)}


def main():
    final = json.loads((ROOT / "configs" / "experiments" / "final_models.json").read_text())["models"]
    registry = {r["experiment_id"]: r for r in csv.DictReader(open(RES / "experiment_registry.csv"))}
    table = load_table()
    sizes = table[table["subset"] == "val"].assign(mp=lambda d: d["width"] * d["height"])
    med = sizes.iloc[(sizes["mp"] - sizes["mp"].median()).abs().argsort().iloc[0]]
    photo = np.array(Image.open(med["image_path"]).convert("RGB"))
    env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "python": platform.python_version(),
           "gpu_utilisation_before": subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                                                   capture_output=True, text=True).stdout.strip(),
           "end_to_end_photo": f"{med['width']}x{med['height']} ({med['mp'] / 1e6:.1f} MP, median validation photo)"}
    results = {}
    for m in final:
        row = registry[m["experiment_id"]]
        seg = Segmenter(ROOT / row["checkpoint_path"], device="cuda")
        net = raw_network(seg)
        params = sum(p.numel() for p in net.parameters())
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            net(torch.randn(1, 3, 512, 512, device=dev))
        out = {"parameters_millions": round(params / 1e6, 2), "fp32_size_mb": round(params * 4 / 2 ** 20, 1),
               "gflops_512px": round(fc.get_total_flops() / 1e9, 1), "rounds": []}
        for rnd in range(2):
            torch.cuda.reset_peak_memory_stats()
            lat = time_network(net, 1, 30, 200)
            peak = torch.cuda.max_memory_allocated() / 2 ** 20
            thr = time_network(net, 8, 10, 30)
            e2e = [seg.predict(photo)["timing_ms"] for _ in range(40)][5:]
            out["rounds"].append({
                "batch1_network_ms": stats(lat), "batch8_images_per_s": round(8000 / st.median(thr), 1),
                "peak_gpu_memory_mb": round(peak, 0),
                "end_to_end_ms": {k: round(st.median(e[k] for e in e2e), 2) for k in ("preprocess", "network", "postprocess")}})
        results[m["label"]] = out
        print(m["label"], json.dumps(out["rounds"][0]["batch1_network_ms"]), json.dumps(out["rounds"][1]["batch1_network_ms"]), flush=True)
        del seg, net
        torch.cuda.empty_cache()
    (RES / "metrics" / "benchmark_inference.json").write_text(json.dumps({"environment": env, "models": results}, indent=2))
    print("wrote results/metrics/benchmark_inference.json")


if __name__ == "__main__":
    main()
