"""VAD proxy labeling. This module is never called by feature extraction."""

import numpy as np

NAMES = ["hold", "shift", "overlap_onset", "short_listener"]


def events(activity, hz=20, min_ms=100, gap_ms=150, floor_ms=1000, short_ms=700):
    def frames(ms):
        return max(1, round(ms*hz/1000))

    y = np.zeros((len(activity), 4), np.uint8)
    log = []
    for speaker in (0, 1):
        target, other = activity[:, speaker], activity[:, 1-speaker]
        boundaries = np.flatnonzero(np.diff(np.r_[False, target, False].astype(int)))
        for t, end in boundaries.reshape(-1, 2):
            reason = ""
            look = activity[max(0, t-frames(floor_ms)):t]
            exclusive = np.flatnonzero(look.sum(1) == 1)
            if end-t < frames(min_ms):
                reason = "too_short"
            elif t == 0 or end == len(activity):
                reason = "censored"
            elif other[t] and not other[t-1]:
                reason = "joint_onset"
            else:
                if other[t] and other[t-1] and other[t:t+frames(min_ms)].all():
                    y[t, 2] = 1
                if len(exclusive):
                    previous = look[exclusive[-1]].argmax()
                    if not other[t] and not look[-frames(gap_ms):].any():
                        y[t, int(previous != speaker)] = 1
                    if previous != speaker and end-t <= frames(short_ms):
                        y[t, 3] = 1
                if not y[t].any():
                    reason = "unassigned"
            log.append(dict(t=float(t/hz), end=float(end/hz), channel=speaker,
                            labels=[NAMES[k] for k in np.flatnonzero(y[t])], reason=reason))
    return y, log


def windows(events, history=4, horizon=500, hz=20, stride=0.5):
    h, p = round(history*hz), round(horizon*hz/1000)
    if min(h, p, round(stride*hz)) < 1:
        raise ValueError("Durations must span at least one frame")
    # Keep a 2 s warm-up before the earliest history.
    cut = np.arange(2*hz+h, len(events)-p+1, round(stride*hz))
    labels = np.array([events[t:t+p].max(0) for t in cut], dtype=np.float32).reshape(-1, 4)
    return cut, labels
