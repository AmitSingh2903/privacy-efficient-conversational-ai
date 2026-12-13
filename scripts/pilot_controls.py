from src.training.engine import run

if __name__ == "__main__":
    arms = [dict(model="B7", gate=g) for g in ("energy", "periodic", "random")]
    arms += [dict(model="B10", modality=m) for m in ("audio", "visual")]
    for cfg in arms:
        run(dict(cfg, profile="pilot", epochs=2))
