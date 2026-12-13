"""Selective subset of Meta's get_path_list_for_file_id_s3, with resumable transfers."""
import csv
import json
import random
import re
import shutil
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .base import Adapter

ROOT = Path("data/private")
INDEX = "https://raw.githubusercontent.com/facebookresearch/seamless_interaction/main/assets/filelist.csv"
HOST = "https://dl.fbaipublicfiles.com/seamless_interaction"
VISUAL = ("alignment_head_rotation", "gaze_encodings", "FAUValue", "is_valid")
PROFILES = {"smoke": 1, "pilot": 96, "main": 600, "extended": 1600}


def fetch(url, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() and path.stat().st_size:
        return path
    tmp = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        start = tmp.stat().st_size if tmp.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
        try:
            with urllib.request.urlopen(req, timeout=50) as response:
                append = response.status == 206
                expected = int(response.headers.get("Content-Length", 0))
                with tmp.open("ab" if append else "wb") as f:
                    shutil.copyfileobj(response, f)
                if expected and tmp.stat().st_size != expected + (start if append else 0):
                    raise IOError("incomplete transfer")
            return tmp.replace(path)
        except OSError as exc:
            if getattr(exc, "code", None) == 416:
                tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def person(fid):
    # Conservatively merge letter suffixes to prevent alias leakage.
    return fid.split("_")[0] + "_" + re.sub("[A-Za-z]+$", "", fid.split("_")[-1])


def candidates(label, split):
    index = fetch(INDEX, ROOT / "filelist.csv")
    groups = defaultdict(list)
    with index.open() as stream:
        for row in csv.DictReader(stream):
            if (row["label"], row["split"], row["has_imitator_movement"]) == (label, split, "1"):
                fid = row["file_id"]
                if not re.fullmatch(r"V\d+_S\d+_I\d+_P\d+[A-Za-z]*", fid):
                    continue
                groups[fid.rsplit("_", 1)[0]].append(fid)
    pairs = [sorted(v) for v in groups.values() if len(v) == 2 and len(set(map(person, v))) == 2]
    random.Random(31415).shuffle(pairs)
    # Distribute first draws over participants, then allow additional sessions.
    seen, first, rest = set(), [], []
    for pair in pairs:
        people = set(map(person, pair))
        if seen & people:
            rest.append(pair)
        else:
            first.append(pair)
            seen.update(people)
    return first + rest


class Seamless(Adapter):
    def __init__(self, label="naturalistic", official="train"):
        self.label, self.official = label, official
        self.path = ROOT / label / official

    def records(self, profile):
        return json.loads((self.path / (profile + ".json")).read_text())

    def download(self, profile, limit=None):
        count = limit or PROFILES[profile]
        output = self.path / (profile + ".json")
        records = []
        paths = [("audio", "wav"), ("metadata/vad", "jsonl")]
        paths += [("movement/" + k, "npy") for k in VISUAL]
        prefix = f"{HOST}/{self.label}/{self.official}"
        with ThreadPoolExecutor(max_workers=6) as pool:
            for pair in candidates(self.label, self.official):
                jobs = []
                for fid in pair:
                    for folder, ext in paths:
                        rel = f"{folder}/{fid}.{ext}"
                        jobs.append(pool.submit(fetch, f"{prefix}/{rel}", self.path / rel))
                try:
                    for job in jobs:
                        job.result()
                except OSError as exc:
                    print("Unavailable", pair[0], str(exc), flush=True)
                    if len(records) == 0:
                        raise
                    continue
                records.append(dict(id=pair[0].rsplit("_", 1)[0], ids=pair,
                                    people=list(map(person, pair)), path=str(self.path)))
                tmp = output.with_suffix(".tmp")
                tmp.write_text(json.dumps(records, indent=2))
                tmp.replace(output)
                print(len(records), "/", count, flush=True)
                if len(records) >= count:
                    return
        raise RuntimeError(f"Only {len(records)} complete pairs available")
