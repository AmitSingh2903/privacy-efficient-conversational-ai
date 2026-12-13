"""Independent consistency checks for the internal workspace (requires private caches)."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np
from sklearn.metrics import average_precision_score

from scripts.reporting import select, arm


def verify(profile):
    directory = Path("results")/profile
    records = select(profile)
    with (directory/"table2.csv").open() as f:
        saved = {(row["run"],row["snr"]): row for row in csv.DictReader(f)}
    scores, histories = 0, {}
    for r in records:
        cfg = r["config"]
        path = Path(r["folder"])
        assert (path/"inference.pt").exists()
        assert json.loads((path/"run.json").read_text())["config_sha256"] == r["hash"]
        for condition, row in r["metrics"].items():
            d = dict(np.load(path/(condition+".npz")))
            key = (cfg["history"], cfg["horizon"])
            digest = hashlib.sha256()
            for k in ("ids", "times", "units", "y"):
                digest.update(d[k].tobytes())
            assert histories.setdefault(key, digest.digest()) == digest.digest(), "Mismatched labels or cuts"
            assert np.isfinite(d["p"]).all()
            measured = average_precision_score(d["y"][:,2:], d["p"][:,2:])
            assert np.isclose(measured, row["rare_ap"])
            assert np.isclose(measured, float(saved[(r["hash"][:12],condition)]["rare_ap"]))
            if "update_rate" in row:
                assert np.isclose(row["update_rate"], d["mask"].mean())
            scores += 1
    assert scores == len(saved)
    for figure in (Path("figures")/profile).glob("*.png"):
        for ext in ("pdf", "svg", "png"):
            assert figure.with_suffix("."+ext).stat().st_size > 500
    print(profile, len(records), "runs,", scores, "checked scores")


if __name__ == "__main__":
    for profile in ("development", "pilot"):
        verify(profile)
    assert hashlib.sha256(Path("results/benchmark_results.csv").read_bytes()).hexdigest() == (
        "6885f1136a7eea8032c0640e7c846977720718e8d55a6e79f2d58b59ceb0f2ea")
