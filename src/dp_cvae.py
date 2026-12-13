"""A class-conditional Gaussian VAE and a full-batch Gaussian DP optimizer."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.func import functional_call, grad, vmap
from torch.nn import functional as F


class DPCVAE(nn.Module):
    def __init__(self, embedding_dim=32, latent_dim=6, classes=4):
        super().__init__()
        self.classes = classes
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(embedding_dim + classes, 24), nn.Tanh(), nn.Linear(24, 2 * latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + classes, 24), nn.Tanh(), nn.Linear(24, embedding_dim)
        )
        self.centers = nn.Parameter(torch.zeros(classes, embedding_dim))
        self.prior_logvar = nn.Parameter(torch.zeros(classes, latent_dim))
        self.decoder_logvar = nn.Parameter(torch.full((classes, embedding_dim), -2.5))

    def decode(self, z, condition):
        location = condition @ self.centers
        return location + self.decoder(torch.cat((z, condition), dim=-1))

    def forward(self, x, condition, innovation):
        """Negative ELBO per record, omitting the Gaussian constant."""
        stats = self.encoder(torch.cat((x, condition), dim=-1))
        mu, logvar = stats.chunk(2, dim=-1)
        logvar = logvar.clamp(-6, 3)
        prior = condition @ self.prior_logvar.clamp(-6, 3)
        obs = condition @ self.decoder_logvar.clamp(-6, 2)
        z = mu + (0.5 * logvar).exp() * innovation
        error = x - self.decode(z, condition)
        nll = 0.5 * (obs + error.square() * (-obs).exp()).sum(dim=-1)
        kl = 0.5 * (prior - logvar + (logvar.exp() + mu.square()) * (-prior).exp() - 1)
        return nll + kl.sum(dim=-1)

    @torch.no_grad()
    def sample(self, labels):
        condition = F.one_hot(labels, self.classes).to(self.centers)
        prior = condition @ self.prior_logvar.clamp(-6, 3)
        obs = condition @ self.decoder_logvar.clamp(-6, 2)
        z = torch.randn_like(prior) * (0.5 * prior).exp()
        return self.decode(z, condition) + torch.randn_like(obs) * (0.5 * obs).exp()

    @torch.no_grad()
    def augment(self, x, y):
        """Use only with public class counts. Return original + generated data."""
        counts = torch.bincount(y, minlength=self.classes)
        labels = torch.arange(self.classes, device=y.device).repeat_interleave(counts.max() - counts)
        return torch.cat((x, self.sample(labels))), torch.cat((y, labels))


@dataclass
class PrivacyAccountant:
    """Replace-one adjacency. Each full pass releases one noisy gradient sum."""

    noise_multiplier: float = 6.0
    delta: float = 1e-5
    steps: int = 0

    def __post_init__(self):
        if not 0 < self.delta < 1 or not 0 < self.noise_multiplier < math.inf:
            raise ValueError("Expected delta in (0,1) and a positive finite noise multiplier")

    @property
    def epsilon(self):
        rho = self.steps / (2 * self.noise_multiplier ** 2)
        return rho + 2 * math.sqrt(rho * math.log(1 / self.delta))


def clip_per_sample(grads, bound):
    """Clip the joint L2 norm across all parameters for each record."""
    squared = sum(g.flatten(1).square().sum(1) for g in grads.values())
    scales = (bound / squared.sqrt().clamp_min(1e-12)).clamp(max=1)
    return {name: g * scales.view(-1, *([1] * (g.ndim - 1))) for name, g in grads.items()}


class PrivateTrainer:
    """Accumulate clipped microbatches, perturb once, then apply Adam."""

    def __init__(self, model, clip=1.0, noise_multiplier=6.0, chunk_size=128, lr=0.025):
        if not 0 < clip < math.inf or chunk_size < 1:
            raise ValueError("Expected a positive finite clip and positive chunk size")
        self.model = model
        self.clip = clip
        self.chunk_size = chunk_size
        self.accountant = PrivacyAccountant(noise_multiplier)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        # Never seed the Gaussian mechanism from the public benchmark seed.
        self.noise_rng = torch.Generator(device=model.centers.device)
        self.noise_rng.seed()

        def loss(params, x, condition, innovation):
            return functional_call(model, params, (x, condition, innovation))

        self.per_sample = vmap(grad(loss), in_dims=(None, 0, 0, 0))

    @torch.no_grad()
    def step(self, embeddings, labels):
        if len(labels) == 0 or len(embeddings) != len(labels):
            raise ValueError("Expected one label per embedding and at least one embedding")
        params = dict(self.model.named_parameters())
        totals = {name: torch.zeros_like(p) for name, p in params.items()}
        conditions = F.one_hot(labels, self.model.classes).to(embeddings)
        for x, c in zip(embeddings.split(self.chunk_size), conditions.split(self.chunk_size)):
            innovation = x.new_empty(len(x), self.model.latent_dim).normal_()
            grads = self.per_sample(params, x, c, innovation)
            for name, g in clip_per_sample(grads, self.clip).items():
                totals[name].add_(g.sum(dim=0))

        # Replacing one clipped record changes the sum by at most 2C.
        std = 2 * self.clip * self.accountant.noise_multiplier
        for name, p in params.items():
            noise = torch.empty_like(p).normal_(std=std, generator=self.noise_rng)
            p.grad = (totals[name] + noise) / len(labels)
        self.accountant.steps += 1
        self.optimizer.step()
        return self.accountant.epsilon
