"""Frozen-model evaluation on compatible exports. Never fit on target windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.validation import manifest
from src.data.windows import Histories
from src.evaluation.metrics import score
from src.models.network import Forecast
from src.training.engine import predict, save


def transfer(folder, target_profile, snr="clean", known=False):
    row = json.loads((folder/"result.json").read_text())
    cfg = row["config"]
    origin, other = manifest(cfg["profile"]), manifest(target_profile)
    training = [r for r in origin["records"] if r["part"] == "train"]
    ids = {i for r in origin["records"] for i in r["hashes"]}
    seen = {i for r in training for i in r["people"]}
    if known and other["config"]["dataset"] != origin["config"]["dataset"]:
        raise ValueError("Cross-dataset identity equivalence unverified")
    candidates = []
    for r in other["records"]:
        if ids.intersection(r["hashes"]):
            raise ValueError("Target contains a source recording")
        if r["hz"] != training[0]["hz"]:
            raise ValueError("Frame rate mismatch")
        if other["config"]["dataset"] == origin["config"]["dataset"]:
            shared = seen.intersection(r["people"])
            if known and len(shared) != 2 or not known and shared:
                continue
        candidates.append(dict(r, part="test"))
    if not candidates:
        raise ValueError("No eligible recordings for this generalization setting")
    norm = np.load(folder/"normalization.npz")
    test = Histories(candidates, cfg, "test", (norm["mean"], norm["std"]), snr)
    model = Forecast(cfg["model"], audio_dim=48 if cfg.get("separate") else 24,
                     budget=cfg["budget"], gate=cfg.get("gate"), memory=cfg.get("memory", False),
                     seed=cfg["seed"])
    model.load_state_dict(torch.load(folder/"inference.pt", map_location="cpu", weights_only=True))
    p, _ = predict(model, test, torch.device("cpu"))
    results = score(test.y.numpy(), p, np.array(row["thresholds"]), len(p)*cfg.get("stride", .5)/60)
    out = dict(source=row["hash"], target=target_profile, snr=snr, known=known,
               recordings=len(candidates), windows=len(test), metrics=results)
    save(folder/f"transfer-{target_profile}-{known}-{snr}.json", out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--known", action="store_true")
    args = parser.parse_args()
    print(transfer(args.folder, args.target, known=args.known))
