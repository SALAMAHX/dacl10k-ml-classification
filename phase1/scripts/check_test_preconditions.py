"""Gate before the held-out test split is opened. Reads only; never touches the test images or labels.

Passes only if every condition in docs/TEST_PROTOCOL.md holds. Writes results/metrics/test/PRECONDITIONS.json.
    python scripts/check_test_preconditions.py
"""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "passed": bool(ok), "detail": detail})
    print(("PASS  " if ok else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


final = json.loads((ROOT / "configs" / "experiments" / "final_models.json").read_text())["models"]
registry = {r["experiment_id"]: r for r in csv.DictReader(open(RES / "experiment_registry.csv"))}
manifest = {}
for line in (RES / "archive" / "manifest_2026-11-05" / "sha256_checkpoints.txt").read_text().splitlines():
    digest, path = line.split(maxsplit=1)
    manifest[path.strip()] = digest

check("five final models are listed", len(final) == 5, ", ".join(m["experiment_id"] for m in final))
for m in final:
    r = registry.get(m["experiment_id"])
    ok = r is not None and r["status"].startswith("completed") and Path(ROOT / r["checkpoint_path"]).exists()
    check(f"{m['experiment_id']}: completed run with a checkpoint on disk", ok)
    if ok:
        now = sha256(ROOT / r["checkpoint_path"])
        check(f"{m['experiment_id']}: checkpoint hash equals the pre-audit manifest", now == manifest.get(r["checkpoint_path"]), now[:12])

blind = sorted(p.name for p in (RES / "metrics").rglob("*") if "_test" in p.name or "test_" in p.name or p.parent.name == "test" and p.name != "PRECONDITIONS.json")
check("no test-split result file exists yet (still blind)", not blind, ", ".join(blind[:3]))
canon = RES / "metrics" / "canonical" / "val" / "canonical_summary.json"
if canon.exists():
    res = json.loads(canon.read_text())["results"]
    worst = max(abs(res[m["experiment_id"]]["cached512"]["macro_miou"] - float(registry[m["experiment_id"]]["val_miou"])) for m in final)
    check("canonical scorer reproduces the reported validation mIoU of all five final models (<= 1e-4)", worst <= 1e-4, f"worst {worst:.1e}")
else:
    check("canonical validation re-evaluation exists", False)
audit = json.loads((RES / "metrics" / "dataset_audit.json").read_text())
check("975 test photos with annotation files", audit["subset_counts"].get("test") == 975)
for doc in ("DATASET_AUDIT", "METRIC_AUDIT", "TRAINING_AUDIT", "EXPERIMENT_AUDIT", "FINAL_SELECTION", "TEST_PROTOCOL"):
    check(f"docs/{doc}.md exists", (ROOT / "docs" / f"{doc}.md").exists())
t = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], capture_output=True, text=True, cwd=ROOT)
check("unit tests pass", t.returncode == 0, t.stdout.strip().splitlines()[-1] if t.stdout else t.stderr[-200:])
ok = all(c["passed"] for c in checks)
out = RES / "metrics" / "test"; out.mkdir(parents=True, exist_ok=True)
(out / "PRECONDITIONS.json").write_text(json.dumps({"all_passed": ok, "checks": checks}, indent=2))
print("\nALL PRECONDITIONS PASSED" if ok else "\nBLOCKED: do not open the test split")
sys.exit(0 if ok else 1)
