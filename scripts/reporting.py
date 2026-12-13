from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.statistical_analysis import analyze

NAMES = ["hold", "shift", "overlap_onset", "short_listener"]


def destination(profile):
    folder = Path("results")/profile
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def select(profile):
    digest = hashlib.sha256()
    for path in sorted(Path("src").rglob("*.py")):
        digest.update(path.read_bytes())
    records = []
    current = hashlib.sha256((Path("data/manifests")/(profile+".json")).read_bytes()).hexdigest()
    for f in sorted((Path("runs")/profile).glob("*/result.json")):
        row = json.loads(f.read_text())
        cfg = row["config"]
        if cfg["source"] == digest.hexdigest() and cfg["manifest"] == current:
            records.append(row)
    if not records:
        raise ValueError("No completed runs for this source and manifest")
    return records


def arm(cfg):
    parts = [cfg["model"]]
    for key, default in [("gate", None), ("budget", 0.35), ("modality", "both"),
                         ("missing", None), ("history", 4), ("horizon", 500), ("category", "gaussian"),
                         ("augment", "none"), ("epsilon", 4), ("variance", "learned"),
                         ("separate", False), ("aux", 0.25), ("memory", False), ("train_snrs", ["clean"])]:
        if cfg.get(key, default) != default:
            parts.append(f"{key}={cfg[key]}")
    return " ".join(parts)


def primary(records):
    base = [r for r in records if arm(r["config"]) == r["config"]["model"] and
            r["config"]["model"] in ["B3", "B7", "B10"]]
    policy = {(r["config"]["epochs"], r["config"]["device"], r["config"]["lr"],
               r["config"]["batch"], r["config"]["patience"]) for r in base}
    if len(policy) > 1:
        raise ValueError("Choose one training policy for primary inference")
    return base


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf8") as stream:
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def tables(profile, records):
    dest = destination(profile)
    groups = defaultdict(list)
    groups[1] = records[0]["stats"]
    per_seed = defaultdict(list)
    for r in records:
        cfg = r["config"]
        key = dict(arm=arm(cfg), seed=cfg["seed"], run=r["hash"][:12])
        cost = r["efficiency"]
        groups[7].append(dict(**key, **cost, head_s=r["head_seconds"],
                              avg_epoch_s=np.mean([e["seconds"] for e in r["epochs"]]) if r["epochs"] else None))
        base = r["metrics"].get("clean", {}).get("rare_ap")
        curve = sorted((float(s), v["rare_ap"]) for s, v in r["metrics"].items()
                       if s != "clean" and v["rare_ap"] is not None)
        area = None
        if len(curve)>1:
            x, y = np.array(curve).T
            area = np.trapezoid(y, x)/(x[-1]-x[0])
        for s, m in r["metrics"].items():
            row = dict(**key, snr=s, macro_ap=m["macro_ap"], rare_ap=m["rare_ap"],
                       macro_f1=m["macro_f1"], weighted_f1=m["weighted_f1"],
                       update_rate=m.get("update_rate"))
            groups[2].append(row)
            per_seed[(key["arm"], s)].append(row)
            for label, values in m["labels"].items():
                groups[3].append(dict(**key, snr=s, label=label, **values,
                                      **{"event_"+k:v for k,v in m["timing"][label].items()},
                                      pre_event_update=m.get("last_200ms", {}).get(label)))
            if base and m["rare_ap"] is not None:
                drop = base-m["rare_ap"]
                groups[4].append(dict(**row, drop=drop, relative_drop=drop/base, normalized_area=area))
            if cfg["model"] in ("B3", "B6", "B7", "B8", "B9", "B10"):
                groups[5].append(dict(**row, budget=cfg["budget"], modality=cfg["modality"]))
            if r["generator"]:
                groups[6].append(dict(**row, **r["generator"]))
            groups[9].append(dict(**row, design="local "+json.loads(
                (Path("data/manifests")/(profile+".json")).read_text())["unit"]+"-group split"))
    summary = analyze(primary(records))
    (dest/"statistics.json").write_text(json.dumps(summary, indent=2))
    for (name,s), rows in per_seed.items():
        values = [r["rare_ap"] for r in rows if r["rare_ap"] is not None]
        if values:
            groups[8].append(dict(arm=name, snr=s, seeds=len(values), mean=np.mean(values),
                                  sd=np.std(values, ddof=1) if len(values)>1 else None))
    for j, name in enumerate(summary.get("order", [])):
        ci = summary.get("ci95", [[None]*2]*2)[j]
        groups[8].append(dict(arm=name, snr="0", mean=summary["mean"][j], lo=ci[0], hi=ci[1],
                              holm=summary.get("holm", [None]*2)[j], status=summary["status"]))
    for k in range(1,10):
        write_csv(dest/f"table{k}.csv", groups[k])
    write_csv(dest/"privacy_utility.csv", [
        {key: value for key, value in item.items() if key != "training_only_diagnostics"}
        for item in groups[6]])
    (dest/"runs.json").write_text(json.dumps(records, indent=2))
    return summary


def errors(profile, records):
    dest = destination(profile)
    examples, totals = [], []
    for snr in ("clean", "0"):
        by_name = {arm(r["config"]): r for r in records if r["config"]["seed"] == 42 and snr in r["metrics"]}
        data = {k: dict(np.load(Path(r["folder"])/(snr+".npz"))) for k,r in by_name.items()}
        if "B10" not in data:
            continue
        d = data["B10"]
        y = d["y"].astype(bool)
        pred = d["p"] >= d["threshold"]
        cases = {"short listener miss": y[:, 3] & ~pred[:, 3],
                 "false shift": pred[:, 1] & ~y[:, 1],
                 "overlap alone called shift": y[:, 2] & ~y[:, 1] & pred[:, 1],
                 "confident false alarm": ((d["p"] > .9) & ~y).any(1),
                 "no final updates on rare miss": (d["mask"][:, -4:].sum(1)==0) & (y[:, 2:] & ~pred[:, 2:]).any(1)}
        for name, other in data.items():
            if name == "B10" or not all(np.array_equal(other[k], d[k]) for k in ("ids","times","y")):
                continue
            better = (other["p"] >= other["threshold"]) == y
            cases[name+" correct on B10 error"] = (better & (pred != y)).any(1)
            if name.startswith(("B8", "B9")) and "B7" in data:
                base = data["B7"]
                cases[name+" augmentation loss"] = (((base["p"]>=base["threshold"]) == y) & ~better).any(1)
        for reason, selected in cases.items():
            totals.append(dict(snr=snr, case=reason, count=int(selected.sum()), windows=len(y)))
            for i in np.flatnonzero(selected)[:3]:
                examples.append(dict(snr=snr, case=reason, recording=int(d["ids"][i]),
                                     frame=int(d["times"][i]), labels=y[i].tolist(),
                                     probabilities=d["p"][i].tolist()))
    write_csv(dest/"errors.csv", totals)
    write_csv(Path("runs")/profile/"review_errors.csv", examples)
