"""Bidirectional encoders returning (sequence embedding, fraction updated)."""

import torch
from torch import nn
from torch.nn import functional as F


class DenseRNN(nn.Module):
    def __init__(self, hidden_size=16):
        super().__init__()
        self.gru = nn.GRU(5, hidden_size, batch_first=True, bidirectional=True)

    def forward(self, x):
        _, h = self.gru(x)
        return torch.cat((h[0], h[1]), dim=-1), x.new_ones(())


class BiSparseRNN(nn.Module):
    """Rank frames, compact in temporal order, then run a fused two-way GRU."""

    def __init__(self, hidden_size=16, active_fraction=0.325):
        super().__init__()
        if not 0 < active_fraction <= 1:
            raise ValueError("active_fraction must lie in (0, 1]")
        self.active_fraction = active_fraction
        self.fusion = nn.Sequential(nn.Linear(5, 16), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(10, 12), nn.Tanh(), nn.Linear(12, 1))
        self.gru = nn.GRU(16, hidden_size, batch_first=True, bidirectional=True)

    def forward(self, x):
        audio = x[..., :3].transpose(1, 2)
        smooth = F.avg_pool1d(audio, 5, stride=1, padding=2, count_include_pad=False)
        cues = torch.cat((smooth.transpose(1, 2), x[..., 3:]), dim=-1)
        deviation = (cues - cues.mean(dim=1, keepdim=True)).abs()
        logits = self.gate(torch.cat((cues, deviation), dim=-1)).squeeze(-1)
        # A motion prior gives the gate useful rankings even before training.
        logits = logits + deviation.mean(dim=-1)
        k = max(1, round(x.size(1) * self.active_fraction))
        indices = logits.topk(k, dim=1).indices.sort(dim=1).values
        selected = cues.gather(1, indices.unsqueeze(-1).expand(-1, -1, cues.size(-1)))
        frames = self.fusion(selected)
        if self.training:
            # Straight-through multiplier: exactly one in the forward pass.
            # Softmax couples selected scores to the omitted frames as well.
            soft = (logits.softmax(dim=1) * k).gather(1, indices)
            frames = frames * (1 + (soft - soft.detach())).unsqueeze(-1)
        _, h = self.gru(frames)
        rate = frames.size(1) / x.size(1)
        return torch.cat((h[0], h[1]), dim=-1), x.new_tensor(rate)
