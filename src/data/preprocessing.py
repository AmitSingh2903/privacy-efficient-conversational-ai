"""Cache per-record features only. No preprocessing statistics cross recordings."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .alignment import visual, reference
from .events import events
from ..features.audio import acoustic, corrupt, read, SR

CACHE = Path("data/cache")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def paths(r, hz=20):
    return CACHE / str(hz) / r["id"]


def prepare(r, hz=20):
    root = Path(r["path"])
    dest = paths(r, hz)
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / "metadata.json"
    sources = [root / "audio" / (i + ".wav") for i in r["ids"]]
    inputs = sources + [root / "metadata/vad" / (i + ".jsonl") for i in r["ids"]]
    for i in r["ids"]:
        inputs.extend(sorted((root / "movement").glob("*/" + i + ".npy")))
    fingerprint = [sha(p) for p in inputs]
    if marker.exists() and json.loads(marker.read_text())["sources"] == fingerprint:
        return json.loads(marker.read_text())
    start = time.perf_counter()
    a, b = [read(p) for p in sources]
    if abs(len(a)-len(b)) > SR//hz:
        raise ValueError("Pair durations disagree")
    n = min(len(a), len(b)) // (SR//hz)
    size = n * (SR//hz)
    mono = (a[:size] + b[:size]) * 0.5
    audio = acoustic(mono, hz)
    motion, ok = zip(*(visual(root, i, n, hz) for i in r["ids"]))
    active = np.column_stack([reference(p, n, hz) for p in inputs[2:4]])
    y, audit = events(active, hz)
    data = dict(clean=audio, motion=np.column_stack(motion), masks=np.column_stack(ok),
                events=y, activity=active)
    for key, x in data.items():
        if len(x) != n or not np.isfinite(x).all():
            raise ValueError("Invalid frame arrays")
        np.save(dest / key, x)
    (dest / "events.json").write_text(json.dumps(audit))
    meta = dict(n=n, hz=hz, hashes=fingerprint[:2], sources=fingerprint,
                available=np.mean(data["masks"], 0).tolist(), event_counts=y.sum(0).tolist(),
                seconds=time.perf_counter()-start)
    marker.write_text(json.dumps(meta))
    return meta


def audio_view(r, snr="clean", hz=20, category="gaussian", separate=False):
    folder = paths(r, hz)
    if snr == "clean" and not separate:
        return np.load(folder / "clean.npy", mmap_mode="r")
    key = f"frame-v2-{r['id']}-{r['part']}-{category}"
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    noise = None
    if category != "gaussian" and snr != "clean":
        base = Path("data/noise")
        pool = sorted((base / r["part"] / category).glob("*.wav"))
        if not pool:
            raise FileNotFoundError("No authorized noise recordings for " + key)
        noise = pool[seed % len(pool)]
        other = {sha(p) for p in base.glob("*/*/*.wav") if p.parents[1].name != r["part"]}
        if sha(noise) in other:
            raise ValueError("Noise recording shared across splits")
        key += sha(noise)[:12]
    tag = hashlib.sha256((key + str(snr) + str(separate) + str(r["hashes"])).encode()).hexdigest()[:20]
    target = folder / (tag + ".npy")
    if not target.exists() or not target.with_suffix(".json").exists():
        size = r["n"] * (SR//hz)
        waves = [read(Path(r["path"]) / "audio" / (i + ".wav"))[:size] for i in r["ids"]]
        if not separate:
            waves = [(waves[0]+waves[1])*0.5]
        out, measured = [], []
        for j, wave in enumerate(waves):
            if snr != "clean":
                wave, achieved = corrupt(wave, float(snr), seed + j, noise, hz)
                measured.append(achieved)
            out.append(acoustic(wave, hz))
        np.save(target, np.column_stack(out))
        target.with_suffix(".json").write_text(json.dumps(dict(snr=snr, achieved_db=measured,
            seed=seed, category=category, part=r["part"], separate=separate)))
    return np.load(target, mmap_mode="r")
