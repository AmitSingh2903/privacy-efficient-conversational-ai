import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..data.events import NAMES
from ..data.preprocessing import paths, sha
from ..data.validation import manifest
from ..data.windows import Histories
from ..evaluation.efficiency import profile, sync
from ..evaluation.metrics import ap, score, thresholds, timing
from ..models.network import Forecast
from ..privacy.augmentation import generate

DEFAULT = dict(profile="pilot", model="B10", seed=42, history=4, horizon=500, epochs=5,
               batch=128, patience=3, lr=0.002, budget=0.35, aux=0.25, device="auto",
               snrs=["clean", 20, 10, 5, 0], epsilon=4, modality="both")


def source_hash():
    source = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py")):
        source.update(path.read_bytes())
    return source.hexdigest()


LOADED_SOURCE = source_hash()


def provenance():
    if source_hash() != LOADED_SOURCE:
        raise RuntimeError("Source changed in this process. Restart before continuing.")
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True) if __import__("shutil").which("git") else None
    return dict(git=git.stdout.strip() if git and not git.returncode else None,
                source=LOADED_SOURCE, python=sys.version, platform=platform.platform(),
                hardware=torch.cuda.get_device_name() if torch.cuda.is_available() else platform.processor(),
                versions={d.metadata["Name"]: d.version for d in metadata.distributions()})


def save(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def checkpoint(path, state):
    tmp = path.with_suffix(".part")
    torch.save(state, tmp)
    tmp.replace(path)


def restore(path, model, opt):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    return state


@torch.no_grad()
def predict(model, data, device, embeddings=False):
    model.eval()
    probs, masks, vectors = [], [], []
    for x, _ in DataLoader(data, batch_size=256):
        logits, m, _, z = model(x.to(device))
        probs.append(logits.sigmoid().cpu())
        masks.append(m.cpu())
        if embeddings:
            vectors.append(z)
    if embeddings:
        return torch.cat(vectors)
    return torch.cat(probs).numpy(), torch.cat(masks).numpy()


def fit(model, train, val, cfg, directory, device):
    if cfg["model"] == "B0":
        model.prior.copy_(train.y.mean(0).clamp(1e-5, 1-1e-5).logit())
        return []
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    best, last = directory/"best.pt", directory/"last.pt"
    epochs, high, wait = [], -1, 0
    if last.exists():
        state = restore(last, model, opt)
        epochs, high, wait = state["epochs"], state["high"], state["wait"]
    method = cfg["augment"]
    weights = ((len(train)-train.y.sum(0))/train.y.sum(0).clamp(min=1)).to(device)
    sampler = None
    if method == "oversample":
        sampler = WeightedRandomSampler(1 + 4*train.y[:, 2:].amax(1), len(train))
    loader = DataLoader(train, batch_size=cfg["batch"], sampler=sampler, shuffle=sampler is None)
    accum = cfg.get("accumulation", 1)
    for epoch in range(len(epochs), cfg["epochs"]):
        if wait >= cfg["patience"]:
            break
        model.train()
        sync(device)
        start = perf_counter()
        opt.zero_grad()
        for j, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            logits, _, aux, _ = model(x)
            raw = F.binary_cross_entropy_with_logits(logits, y, reduction="none",
                                                      pos_weight=weights if method == "weighted" else None)
            if method == "focal":
                raw = raw * (1-(-raw).exp()).square()
            loss = raw.mean()
            if aux is not None:
                loss = loss + cfg["aux"]*F.binary_cross_entropy_with_logits(aux, y[:, 2:], pos_weight=weights[2:])
            (loss/min(accum, len(loader) - (j//accum)*accum)).backward()
            if (j+1) % accum == 0 or j+1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                opt.step()
                opt.zero_grad()
        sync(device)
        seconds = perf_counter()-start
        metric = float(np.nanmean(ap(val.y.numpy(), predict(model, val, device)[0])))
        epochs.append(dict(epoch=epoch+1, seconds=seconds, val_ap=metric))
        if metric > high:
            high, wait = metric, 0
            checkpoint(best, model.state_dict())
        else:
            wait += 1
        checkpoint(last, dict(epochs=epochs, high=high, wait=wait, model=model.state_dict(),
                              optimizer=opt.state_dict(), rng=torch.get_rng_state(),
                              cuda=torch.cuda.get_rng_state() if device.type == "cuda" else None))
        print(cfg["model"], epochs[-1], flush=True)
    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    return epochs


def tune_head(model, train, cfg, device):
    # Same number of further optimizer steps for all recurrent arms.
    if cfg["model"] in {"B0", "B1", "B4", "B5"}:
        return {}
    z = predict(model, train, device, True)
    y = train.y.to(device)
    info = {}
    if cfg["augment"] in {"private", "cvae"}:
        samples, labels, info = generate(z, y, cfg)
        z, y = torch.cat([z, samples]), torch.cat([y, labels])
    opt = torch.optim.Adam(model.head.parameters(), lr=0.003)
    for _ in range(5):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(model.head(z), y).backward()
        opt.step()
    return info


def run(settings):
    cfg = {**DEFAULT, **settings}
    cfg.setdefault("augment", {"B8": "cvae", "B9": "private"}.get(cfg["model"], "none"))
    if cfg["profile"] == "smoke":
        raise ValueError("Smoke checks alignment only. Prepare independent training and evaluation splits.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed = cfg["seed"]
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if cfg["device"] == "auto":
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(cfg["device"])
    env = provenance()
    data = manifest(cfg["profile"])
    records = data["records"]
    cfg["manifest"] = sha(Path("data/manifests")/(cfg["profile"]+".json"))
    cfg["source"] = env["source"]
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    folder = Path("runs") / cfg["profile"] / (cfg["model"]+"-"+key[:12])
    folder.mkdir(parents=True, exist_ok=True)
    result = folder/"result.json"
    if result.exists():
        print("Reusing", folder)
        return json.loads(result.read_text())
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    save(folder/"run.json", dict(config=cfg, config_sha256=key, environment=env))
    train = Histories(records, cfg, "train", category=cfg.get("train_category", "gaussian"))
    val = Histories(records, cfg, "val", train.norm)
    np.savez(folder/"normalization.npz", mean=train.norm[0], std=train.norm[1])
    model = Forecast(cfg["model"], audio_dim=48 if cfg.get("separate") else 24,
                     budget=cfg["budget"], gate=cfg.get("gate"), memory=cfg.get("memory", False), seed=seed).to(device)
    epochs = fit(model, train, val, cfg, folder, device)
    aug_start = perf_counter()
    info = tune_head(model, train, cfg, device)
    sync(device)
    head_seconds = perf_counter()-aug_start
    cut = thresholds(val.y.numpy(), predict(model, val, device)[0])
    checkpoint(folder/"inference.pt", model.state_dict())
    cost = profile(model, next(iter(DataLoader(val, batch_size=64)))[0].to(device), cfg["history"])
    metrics = {}
    for snr in cfg["snrs"]:
        test = Histories(records, cfg, "test", train.norm, snr, cfg.get("category", "gaussian"))
        y = test.y.numpy()
        p, masks = predict(model, test, device)
        ids, times = np.array(test.items).T
        units = np.array([r["group"] for r in test.records])[ids]
        m = score(y, p, cut, len(y)*cfg.get("stride", 0.5)/60)
        reference = [np.load(paths(r, test.hz)/"events.npy") for r in test.records]
        m["timing"] = timing(test.items, reference, p >= cut, test.hz, cfg["horizon"])
        if "recurrent_steps" in cost:
            m["update_rate"] = float(masks.mean())
            m["last_200ms"] = {name: float(masks[y[:, k]>0, -round(test.hz*0.2):].mean())
                               for k, name in enumerate(NAMES) if y[:, k].any()}
        np.savez_compressed(folder/f"{snr}.npz", y=y, p=p, mask=masks.astype("uint8"), units=units,
                            ids=ids, times=times, threshold=cut)
        metrics[str(snr)] = m
        print(folder, snr, m["rare_ap"], flush=True)
    report = dict(config=cfg, hash=key, metrics=metrics, stats=data["stats"], folder=folder.as_posix(),
                  epochs=epochs, efficiency=cost, generator=info, head_seconds=head_seconds,
                  preprocessing_s=sum(r["seconds"] for r in records), thresholds=cut.tolist())
    save(result, report)
    return report
