"""All timestamps are seconds relative to the start of the paired clip."""

import json
import numpy as np

HZ = 20


def asof(values, ends, grid, max_age=0.08):
    if not len(ends) or np.any(np.diff(ends) <= 0):
        raise ValueError("Empty or unsorted timestamps")
    idx = np.searchsorted(ends, grid, side="right") - 1
    valid = (idx >= 0) & (grid - ends[idx] <= max_age)
    return np.where(valid[:, None], values[idx], 0), valid


def visual(root, fid, n, rate=HZ):
    directory = root / "movement"
    def read(key):
        return np.load(directory / key / (fid + ".npy"), mmap_mode="r")
    valid = read("is_valid").reshape(-1).astype(bool)
    motion = np.column_stack([read(k) for k in ("alignment_head_rotation", "gaze_encodings", "FAUValue")])
    duration = n / rate
    fps = min((30, 30000/1001), key=lambda f: abs(len(valid)/f - duration))
    if abs(len(valid)/fps - duration) > 0.12 or len(motion) != len(valid):
        raise ValueError("Video duration does not match audio")
    grid = (np.arange(n) + 1) / rate
    # Treat each feature as available at frame end and lag by one source frame.
    aligned, ok = asof(np.column_stack([motion, valid]), (np.arange(len(valid)) + 2)/fps, grid)
    good = ok & (aligned[:, -1] > 0) & np.isfinite(aligned).all(axis=1)
    x = np.where(good[:, None], aligned[:, :-1], 0).astype("float32")
    dx = np.diff(x, axis=0, prepend=x[:1])
    dx[~(good & np.roll(good, 1))] = 0
    return np.column_stack((x, dx)), good


def reference(path, n, rate=HZ):
    active = np.zeros(n, bool)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        a, b = row["start"], row["end"]
        if not 0 <= a <= b <= n/rate + 0.15:
            raise ValueError("VAD segment outside recording")
        active[round(a*rate):round(b*rate)] = True
    return active
