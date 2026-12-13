import argparse
import csv
import json
from pathlib import Path
from collections import Counter
import random
import soundfile as sf
import numpy as np
from src.data.seamless import VISUAL

from src.data.seamless import Seamless
from src.data.candor import Candor
from src.data.noxi import NoXi
from src.data.events import NAMES
from src.data.preprocessing import prepare, paths, sha
from src.data.splits import split, validate_split
from src.data.validation import stats


def review(records, dest, hz):
    pool = {k: [] for k in NAMES + ["excluded"]}
    counts = Counter()
    for r in records:
        for item in json.loads((paths(r, hz) / "events.json").read_text()):
            counts[item["reason"] or "assigned"] += 1
            if r["part"] not in {"train", "smoke"}:
                continue
            row = dict(record=r["id"], **item, context_start=max(0, item["t"]-4),
                       context_end=min(r["n"]/hz, item["end"]+2), protocol="docs/annotation_protocol.md",
                       reviewer="", verdict="")
            pool[(item["labels"] or ["excluded"])[-1]].append(row)
    rng = random.Random(42)
    cases = [x for group in pool.values() for x in rng.sample(group, min(len(group), 40))]
    if cases:
        with dest.with_suffix(".review.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cases[0]))
            w.writeheader()
            w.writerows(cases)
    return dict(reasons=dict(counts), review_cases=len(cases))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="seamless", choices=["seamless", "candor", "noxi"])
    p.add_argument("--profile", default="smoke")
    p.add_argument("--label", default="naturalistic")
    p.add_argument("--official", default="train")
    p.add_argument("--name")
    p.add_argument("--unit", default="participant", choices=["participant", "conversation", "dyad"])
    p.add_argument("--limit", type=int)
    p.add_argument("--hz", type=int, choices=[20, 25], default=20)
    args = p.parse_args()
    source = {"seamless": Seamless(args.label, args.official), "candor": Candor(), "noxi": NoXi()}[args.dataset]
    raw = source.records(args.profile)[:args.limit]
    reserved_ids = {r["id"] for r in raw[:12]}
    excluded = []
    for r in raw:
        duration = min(sf.info(Path(r["path"])/"audio"/(i+".wav")).duration for i in r["ids"])
        if duration < 12:
            excluded.append(dict(id=r["id"], reason="duration under 12 seconds", seconds=duration))
        elif any(len({len(np.load(Path(r["path"])/"movement"/k/(i+".npy"), mmap_mode="r"))
                      for k in VISUAL}) != 1 for i in r["ids"]):
            excluded.append(dict(id=r["id"], reason="inconsistent visual lengths", seconds=duration))
    raw = [r for r in raw if r["id"] not in {x["id"] for x in excluded}]
    if len(raw) == 1:
        records = [dict(raw[0], part="smoke", group="smoke")]
    else:
        reserved = reserved_ids if len(raw) >= 24 else set()
        records = split(raw, args.unit, train_only=reserved)
    target = Path("data/manifests") / ((args.name or args.profile) + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(records):
        r.update(prepare(r, args.hz))
        folder = paths(r, args.hz)
        r["checks"] = {f: sha(folder/f) for f in ("events.npy", "clean.npy", "motion.npy", "masks.npy")}
        print(i+1, "/", len(records), flush=True)
    validate_split(records, args.unit)
    result = dict(records=records, unit=args.unit, config=vars(args), excluded=excluded,
                  stats=stats(records), audit=review(records, target, args.hz))
    print(result["stats"], result["audit"])
    target.write_text(json.dumps(result, indent=2))
    target.with_suffix(".sha256").write_text(sha(target))


if __name__ == "__main__":
    main()
