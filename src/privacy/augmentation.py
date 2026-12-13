import math
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics.pairwise import rbf_kernel, euclidean_distances

from ..dp_cvae import DPCVAE, PrivateTrainer


def calibrate(n, steps, epsilon):
    if n < 2 or steps < 1 or epsilon <= 0:
        raise ValueError("Invalid population, steps or budget")
    delta = n**-2
    log = math.log(1/delta)
    root = epsilon/(math.sqrt(log + epsilon) + math.sqrt(log))
    sigma = math.sqrt(steps/2)/root
    # Independent minimization of the continuous RDP conversion.
    from scipy.optimize import minimize_scalar
    result = minimize_scalar(lambda alpha: steps*alpha/(2*sigma**2) + log/(alpha-1),
                             bounds=(1.000001, 1e6), method="bounded")
    if abs(result.fun - epsilon) > 1e-5:
        raise ArithmeticError("Privacy conversion mismatch")
    return delta, sigma


def quality(reference, generated):
    if len(reference) < 2:
        return {"status": "insufficient support"}
    a, b = reference[:512].cpu().numpy(), generated[:512].cpu().numpy()
    dist = euclidean_distances(b, a).min(1)
    gamma = 1 / max(1e-6, float(np.median(euclidean_distances(a)**2)))
    def k(x, y):
        return rbf_kernel(x, y, gamma=gamma).mean()
    return dict(nn=float(dist.mean()), near_copy=float((dist < 1e-5).mean()),
                diversity=float(np.mean(b.std(0))), mmd2=float(k(a, a)+k(b, b)-2*k(a, b)))


def generate(z, y, cfg):
    # Every multi-hot combination has a predefined bit-mask code, including silence.
    codes = (y.long() * y.new_tensor([1, 2, 4, 8], dtype=torch.long)).sum(1)
    model = DPCVAE(z.size(1), classes=16).to(z.device)
    if cfg.get("variance", "learned") == "fixed":
        for name in ("prior_logvar", "decoder_logvar"):
            p = getattr(model, name)
            delattr(model, name)
            model.register_buffer(name, torch.zeros_like(p))
    steps = cfg.get("vae_steps", 20)
    info = {"parameters": sum(p.numel() for p in model.parameters()), "steps": steps}
    if cfg["augment"] == "private":
        delta, m = calibrate(len(y), steps, cfg["epsilon"])
        trainer = PrivateTrainer(model, noise_multiplier=m)
        trainer.accountant.delta = delta
        for _ in range(steps):
            trainer.step(z, codes)
        info.update(epsilon=trainer.accountant.epsilon, delta=delta, multiplier=m,
                    unit="one fixed embedding-label record, replace-one", n=len(y))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=0.025)
        for _ in range(steps):
            opt.zero_grad()
            for x, c in zip(z.split(128), codes.split(128)):
                loss = model(x, F.one_hot(c, 16).float(), x.new_empty(len(x), 6).normal_())
                (loss.sum()/len(z)).backward()
            opt.step()
    # Fixed quotas avoid querying private label counts for generation.
    labels = codes.new_tensor([4, 8]).repeat_interleave(max(1, len(z)//10))
    synth = model.sample(labels)
    info["training_only_diagnostics"] = {str(k): quality(z[codes == k], synth[labels == k])
                                          for k in (4, 8)}
    targets = ((labels[:, None] >> torch.arange(4, device=z.device)) & 1).float()
    return synth, targets, info
