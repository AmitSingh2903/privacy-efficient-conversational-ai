"""Memory-efficient indexing. Fit training statistics once per condition."""
import numpy as np
import torch
from torch.utils.data import Dataset

from .events import windows
from .preprocessing import paths, audio_view


def make_frame(r, cfg, snr, category="gaussian"):
    hz = r["hz"]
    folder = paths(r, hz)
    motion = np.load(folder / "motion.npy", mmap_mode="r")
    valid = np.load(folder / "masks.npy", mmap_mode="r")
    audio = audio_view(r, snr, hz, category, cfg.get("separate", False))
    if snr != "clean":
        import json
        from pathlib import Path
        measured = json.loads(Path(audio.filename).with_suffix(".json").read_text())["achieved_db"]
        if not np.allclose(measured, float(snr), atol=1e-4):
            raise ValueError("Measured waveform SNR differs from target")
    return np.column_stack([audio, motion, np.ones(len(audio), dtype="float32"), valid]).astype("float32")


def fit(frames):
    d = frames[0].shape[1]-119
    count, total, sq = (np.zeros(d+116) for _ in range(3))
    for f in frames:
        mask = np.repeat(f[:, -3:], (d, 58, 58), axis=1)
        z = f[:, :-3].astype(float)
        count += mask.sum(0)
        total += (mask*z).sum(0)
        sq += (mask*z*z).sum(0)
    mean = total/count.clip(1)
    std = np.sqrt(np.maximum(sq/count.clip(1)-mean**2, 1e-6))
    return mean.astype("float32"), std.astype("float32")


class Histories(Dataset):
    def __init__(self, records, cfg, part, norm=None, snr="clean", category="gaussian"):
        self.items, self.frames, targets = [], [], []
        self.records = [r for r in records if r["part"] == part]
        if not self.records or (norm is None and part != "train"):
            raise ValueError("Require a populated split and training-only normalization")
        self.hz = self.records[0]["hz"]
        self.h = round(cfg["history"]*self.hz)
        for i, r in enumerate(self.records):
            noise = cfg.get("train_snrs", ["clean"]) if part == "train" else [snr]
            cond = noise[i % len(noise)]
            self.frames.append(make_frame(r, cfg, cond, category))
            y = np.load(paths(r, self.hz)/"events.npy", mmap_mode="r")
            cuts, labels = windows(y, cfg["history"], cfg["horizon"], self.hz, cfg.get("stride", 0.5))
            self.items.extend((i, int(t)) for t in cuts)
            targets.append(labels)
        self.y = torch.from_numpy(np.concatenate(targets))
        self.norm = fit(self.frames) if norm is None else norm
        d = self.frames[0].shape[1]-119
        for i, x in enumerate(self.frames):
            x[:, :-3] = ((x[:, :-3]-self.norm[0])/self.norm[1]).clip(-8, 8)
            modality = cfg.get("modality", "both")
            missing = cfg.get("missing") if part == "test" else None
            if modality == "visual" or missing == "audio":
                x[:, -3] = 0
            if modality == "audio" or missing == "visual":
                x[:, -2:] = 0
            x[:, :-3] *= np.repeat(x[:, -3:], (d, 58, 58), axis=1)
            self.frames[i] = torch.from_numpy(x)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        i, t = self.items[idx]
        return self.frames[i][t-self.h:t], self.y[idx]
