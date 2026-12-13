import json
from pathlib import Path
import numpy as np

from .preprocessing import paths, sha
from .splits import validate_split
from .events import NAMES, windows


def manifest(profile):
    path = Path("data/manifests") / (profile + ".json")
    if sha(path) != path.with_suffix(".sha256").read_text():
        raise ValueError("Manifest checksum mismatch")
    data = json.loads(path.read_text())
    validate_split(data["records"], data["unit"])
    for r in data["records"]:
        folder = paths(r, r["hz"])
        for k, expected in r["checks"].items():
            if sha(folder / k) != expected:
                raise ValueError("Stale cache. Re-run preparation")
    return data


def stats(records):
    rows = []
    for part in sorted({r["part"] for r in records}):
        group = [r for r in records if r["part"] == part]
        targets = np.concatenate([windows(np.load(paths(r, r["hz"])/"events.npy"), hz=r["hz"])[1]
                                  for r in group])
        rows.append(dict(split=part, conversations=len(group), participants=len({i for r in group for i in r["people"]}),
                         groups=len({r["group"] for r in group}), hours=sum(r["n"]/r["hz"] for r in group)/3600,
                         windows=len(targets), **dict(zip(NAMES, targets.sum(0).astype(int).tolist()))))
    return rows
