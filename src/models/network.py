"""Four independent event logits. Every input ends at the forecast cut."""
import torch
from torch import nn
from torch.nn import functional as F

MODELS = {f"B{i}" for i in range(11)}


def compact(x, score, budget, mode):
    n, steps = score.shape
    k = max(1, round(steps*budget))
    if mode == "periodic":
        idx = ((torch.arange(1, k+1, device=x.device)*steps//k)-1).expand(n, -1)
    else:
        idx = score.topk(k, 1).indices.sort(1).values
    mask = torch.zeros_like(score).scatter_(1, idx, 1)
    chosen = x.gather(1, idx[..., None].expand(-1, -1, x.size(2)))
    if mode in ("learned", "aware"):
        weights = (score.softmax(1)*k).gather(1, idx)
        chosen = chosen * (1 + (weights - weights.detach()))[..., None]
    return chosen, mask


class Forecast(nn.Module):
    def __init__(self, model="B10", audio_dim=24, width=32, budget=0.35, gate=None,
                 memory=False, seed=42):
        super().__init__()
        if model not in MODELS or not 0 < budget <= 1:
            raise ValueError("Unknown model or invalid budget")
        self.model, self.audio_dim, self.budget = model, audio_dim, budget
        self.sparse = model in {"B6", "B7", "B8", "B9", "B10"}
        self.gate = gate or ("aware" if model == "B10" else "learned")
        if self.gate not in ("periodic", "learned", "aware", "energy", "random"):
            raise ValueError(self.gate)
        self.seed = seed
        self.register_buffer("prior", torch.zeros(4))
        if model == "B0":
            return
        if model == "B1":
            self.head = nn.Linear((audio_dim+119)*4, 4)
            return
        self.audio = nn.Linear(audio_dim, width//2)
        self.video = nn.Linear(116, width//2)
        self.fuse = nn.Linear(width+3, width)
        if self.sparse and self.gate == "aware":
            self.reliability = nn.Sequential(nn.Linear(7, 12), nn.SiLU(), nn.Linear(12, 2))
            self.context = nn.GRU(width, 4, batch_first=True) if memory else None
            self.scorer = nn.Sequential(nn.Linear(width*2+7+(4 if memory else 0), 16),
                                        nn.Tanh(), nn.Linear(16, 1))
            self.aux_head = nn.Linear(width, 2)
        elif self.sparse and self.gate == "learned":
            self.scorer = nn.Sequential(nn.Linear(width, 16), nn.Tanh(), nn.Linear(16, 1))
        if model == "B4":
            self.core = nn.Sequential(nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
                                      nn.Conv1d(width, width, 5, dilation=3, padding=6), nn.GELU())
        elif model == "B5":
            self.core = nn.TransformerEncoderLayer(width, 4, 96, dropout=0, batch_first=True)
        else:
            bi = model not in {"B2", "B6"}
            self.core = nn.GRU(width, 28 if bi else 44, batch_first=True, bidirectional=bi)
            width = self.core.hidden_size * (1 + int(bi))
        self.head = nn.Linear(width, 4)

    def project(self, x):
        a, v, masks = x.split([self.audio_dim, 116, 3], -1)
        u = self.audio(a).tanh() * masks[..., :1]
        w = self.video(v).tanh() * masks[..., 1:].amax(-1, keepdim=True)
        info = None
        if self.sparse and self.gate == "aware":
            def change(z):
                return z.diff(dim=1, prepend=z[:, :1]).abs().mean(-1, keepdim=True)
            info = torch.cat([a[..., 3:4], a[..., 5:6], change(u), change(w), masks], -1)
            reliability = self.reliability(info).sigmoid()
            u = u * reliability[..., :1]
            w = w * reliability[..., 1:]
        return self.fuse(torch.cat([u, w, masks], -1)).tanh(), info

    def stream(self, x, hidden=None):
        """Causal B2 step on one or more consecutive observed frames."""
        if self.model != "B2":
            raise ValueError("Only B2 supports hidden-state streaming")
        _, state = self.core(self.project(x)[0], hidden)
        return self.head(state[-1]), state

    def forward(self, x):
        n, t, _ = x.shape
        mask = x.new_ones(n, t)
        aux = None
        if self.model == "B0":
            return self.prior.expand(n, -1), mask, aux, None
        if self.model == "B1":
            z = torch.cat([x.mean(1), x.std(1, unbiased=False), x.amax(1), x[:, -1]], -1)
            return self.head(z), mask, aux, z
        frames, info = self.project(x)
        if self.sparse:
            if self.gate == "aware":
                pieces = [frames, frames.diff(dim=1, prepend=frames[:, :1]), info]
                if self.context is not None:
                    states, _ = self.context(frames)
                    pieces.append(F.pad(states[:, :-1], (0, 0, 1, 0)))
                score = self.scorer(torch.cat(pieces, -1)).squeeze(-1)
                if self.training:
                    aux = self.aux_head((score.softmax(1)[..., None]*frames).sum(1))
            elif self.gate == "learned":
                score = self.scorer(frames).squeeze(-1)
            elif self.gate == "random":
                # Stable random ranks keyed by the observed history, independent of batching.
                phase = (x[:, :1, :8].sum(-1) * 97 + self.seed).remainder(997)
                score = (torch.sin(phase + torch.arange(t, device=x.device)*12.9898)*43758.5).frac().abs()
            else:
                score = x[..., 0]
            frames, mask = compact(frames, score, self.budget, self.gate)
        if self.model == "B4":
            z = self.core(frames.transpose(1, 2)).mean(2)
        elif self.model == "B5":
            pos = torch.arange(t, device=x.device)[:, None]
            freq = 10000**(-torch.arange(0, frames.size(-1), 2, device=x.device)/frames.size(-1))
            phase = pos*freq
            z = self.core(frames + torch.cat([phase.sin(), phase.cos()], -1)).mean(1)
        else:
            _, h = self.core(frames)
            z = h.transpose(0, 1).reshape(n, -1)
        return self.head(z), mask, aux, z
