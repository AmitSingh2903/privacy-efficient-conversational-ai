from src.training.engine import run

if __name__ == "__main__":
    settings = [dict(model="B10", modality=m) for m in ("audio", "visual")]
    settings += [dict(model="B7", gate=g) for g in ("periodic", "energy", "random")]
    settings += [dict(model="B7", budget=b) for b in (.1, .2, .5, .75, 1.)]
    settings += [dict(model="B9", epsilon=e) for e in (1, 2, 8, 16)]
    settings += [dict(model="B7", augment=a) for a in ("oversample", "weighted", "focal")]
    settings += [dict(model=m, variance="fixed") for m in ("B8", "B9")]
    settings += [dict(model="B10", aux=0.), dict(model="B10", train_snrs=["clean", 20, 10, 5, 0])]
    settings += [dict(model="B10", missing=k) for k in ("audio", "visual")]
    settings += [dict(model="B10", horizon=h) for h in (200, 1000)]
    settings.append(dict(model="B10", separate=True))
    for cfg in settings:
        run(dict(cfg, profile="development", epochs=2))
