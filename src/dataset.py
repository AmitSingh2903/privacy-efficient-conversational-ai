"""Paired synthetic windows with feature-domain, single-microphone noise."""

import math

import torch
from torch.utils.data import Dataset

CLASSES = (
    "Normal Speech / Hold",
    "Clean Turn Shift",
    "Rare Interruption / Overlap",
    "Rare Backchannel / Hesitant Cue",
)
PROPORTIONS = (0.75, 0.15, 0.05, 0.05)
SNRS = ("clean", "10dB", "0dB")
FEATURES = ("energy", "pitch", "pause_duration", "head_motion", "gaze")


class TurnTakingDataset(Dataset):
    """A seed identifies the same speakers, events and unit noise at every SNR."""

    def __init__(self, size=1600, seq_len=40, snr="clean", seed=42):
        if size < 1 or seq_len < 8 or snr not in SNRS:
            raise ValueError("Expected positive size, >=8 frames and clean/10dB/0dB")
        rng = torch.Generator().manual_seed(seed)
        counts = torch.tensor(PROPORTIONS, dtype=torch.float64) * size
        whole = counts.floor().long()
        whole[(counts - whole).argsort(descending=True)[:size - whole.sum()]] += 1
        labels = torch.arange(4).repeat_interleave(whole)
        self.y = labels[torch.randperm(size, generator=rng)]

        def normal(*shape):
            return torch.randn(*shape, generator=rng)

        t = torch.linspace(0, 1, seq_len)[None, :, None]
        center = 0.35 + 0.30 * torch.rand(size, 1, 1, generator=rng)
        width = 0.06 + 0.06 * torch.rand(size, 1, 1, generator=rng)
        phase = (t - center) / width
        pulse = torch.exp(-0.5 * phase.square())
        after = torch.sigmoid(3 * (phase - 1))
        # Standardized proxy measurements. Holds have a small dip, shifts a
        # pause, overlaps an energy burst and backchannels a brief nod.
        cue = torch.tensor([
            [-0.24,  0.08, 0.17,  0.10,  0.05],
            [-0.95, -0.68, 1.10,  0.35,  0.80],
            [ 0.90,  0.75, 0.00, -0.45,  0.52],
            [-0.38,  0.57, 0.57,  0.96, -0.31],
        ])
        recovery = torch.tensor([
            [ 0.00,  0.00, 0.00,  0.00,  0.00],
            [-0.48, -0.28, 0.44, -0.14,  0.42],
            [ 0.21,  0.32, 0.00,  0.18, -0.30],
            [ 0.02, -0.20, 0.14, -0.28,  0.08],
        ])
        speaker = torch.tensor([1.0, 0.65, 0.10, 0.0, 0.0]) + 0.16 * normal(size, 1, 5)
        rhythm = 0.12 * torch.sin(12 * t + 3 * normal(size, 1, 5))
        x = speaker + rhythm + 0.13 * normal(size, seq_len, 5)
        x += pulse * (cue[self.y, None] + 0.24 * normal(size, 1, 5))
        x += after * (recovery[self.y, None] + 0.14 * normal(size, 1, 5))
        x[..., :3].clamp_(min=0)
        if snr != "clean":
            audio = x[..., :3]
            noise = normal(*audio.shape)
            dims = (1, 2)
            scale = audio.norm(dim=dims, keepdim=True) / noise.norm(dim=dims, keepdim=True)
            audio.add_(noise * scale / math.pow(10, float(snr[:-2]) / 20))
        self.x = x

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]
