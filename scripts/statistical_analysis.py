"""Paired cluster bootstrap. Model differences are evaluated on identical windows."""
import argparse
import json
from pathlib import Path

import numpy as np


def holm(p):
    idx = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[idx] = np.maximum.accumulate((len(idx)-np.arange(len(idx)))*np.array(p)[idx]).clip(0, 1)
    return adjusted


def ap_evaluator(y, p, group):
    # Cache tie endpoints so bootstrap multiplicities replicate whole clusters.
    ranks = []
    for a, b in zip(y.T, p.T):
        order = np.argsort(-b, kind="stable")
        ends = np.flatnonzero(np.r_[np.diff(b[order]) != 0, True])
        ranks.append((group[order], a[order], ends))

    def calculate(mult):
        scores = []
        for g, a, ends in ranks:
            w = mult[g]
            hits = np.cumsum(w*a)[ends]
            if not hits[-1]:
                return np.full(len(ranks), np.nan)
            precision = hits / np.cumsum(w)[ends].clip(1)
            scores.append(np.sum(precision*np.diff(hits, prepend=0))/hits[-1])
        return np.array(scores)
    return calculate


def contrasts(m):
    diff = m["B7"] - m["B3"]
    return np.array([diff[2:].mean()-diff[:2].mean(), (m["B10"]-m["B7"])[2:].mean()])


def analyze(reports, snr="0", repeats=2000):
    by_seed = {}
    reference = None
    for r in reports:
        cfg = r["config"]
        if cfg["model"] not in {"B3", "B7", "B10"} or snr not in r["metrics"]:
            continue
        with np.load(Path(r["folder"])/f"{snr}.npz") as data:
            key = [data[k] for k in ("units", "ids", "times", "y")]
            if reference is None:
                reference = key
            if not all(np.array_equal(a, b) for a, b in zip(key, reference)):
                raise ValueError("Unpaired windows")
            units, group = np.unique(key[0], return_inverse=True)
            bucket = by_seed.setdefault(cfg["seed"], {})
            if cfg["model"] in bucket:
                raise ValueError("Ambiguous comparison. Select one configuration per arm.")
            bucket[cfg["model"]] = ap_evaluator(data["y"], data["p"], group)
    complete = {k:v for k,v in by_seed.items() if len(v)==3}
    if not complete:
        return {"status": "pending matched arms"}
    n = len(units)
    def effect(mult):
        return np.stack([contrasts({k:f(mult) for k,f in arm.items()}) for arm in complete.values()])
    obs = effect(np.ones(n))
    if not np.isfinite(obs).all():
        return {"status": "missing event support"}
    center = obs.mean(0)
    result = dict(groups=n, seeds=list(complete), order=["RQ2", "RQ3"], individual=obs.tolist(),
                  mean=center.tolist(), sd=obs.std(0, ddof=1).tolist() if len(obs)>1 else None)
    if n < 10:
        return dict(result, status="insufficient independent groups")
    rng = np.random.default_rng(7521)
    boot = np.array([effect(rng.multinomial(n, np.ones(n)/n)).mean(0) for _ in range(repeats)])
    valid = boot[np.isfinite(boot).all(1)]
    if len(valid) < repeats*0.95:
        return dict(result, status="insufficient valid resamples")
    p = (1+(abs(valid-center) >= abs(center)).sum(0))/(len(valid)+1)
    return dict(result, status="exploratory cluster bootstrap", replicates=len(valid),
                ci95=np.percentile(valid, [2.5, 97.5], axis=0).T.tolist(), holm=holm(p).tolist())


if __name__ == "__main__":
    from scripts.reporting import select, primary, destination
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="pilot")
    args = parser.parse_args()
    summary = analyze(primary(select(args.profile)))
    print(summary)
    (destination(args.profile)/"statistics.json").write_text(json.dumps(summary, indent=2))
