import argparse
from scripts.run_benchmark import SEEDS
from src.training.engine import run


def plan():
    for budget in (1., .75, .5, .35, .2, .1):
        for gate in ("learned", "aware", "periodic", "energy", "random"):
            yield "budget", dict(model="B10" if gate == "aware" else "B7", gate=gate, budget=budget)
    for modality in ["audio", "visual", "both"]:
        yield "fusion", dict(model="B10", modality=modality)
    for absent in ("audio", "visual"):
        yield "missing", dict(model="B10", missing=absent)
    for horizon in (200, 1000):
        yield "horizon", dict(model="B10", horizon=horizon)
    for seconds in (1, 2, 8):
        yield "history", dict(model="B10", history=seconds)
    yield "training", dict(model="B10", train_snrs=["clean", 20, 10, 5, 0])
    yield "channel", dict(model="B10", separate=True)
    yield "unseen", dict(model="B10", train_snrs=["clean", 10], train_category="office", category="traffic")
    yield "gate", dict(model="B10", aux=0.)
    yield "gate", dict(model="B10", memory=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="pilot")
    parser.add_argument("--stage", default="budget")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--budgets", type=float, nargs="+")
    args = parser.parse_args()
    for name, settings in plan():
        if name == args.stage and (not args.budgets or settings.get("budget") in args.budgets):
            for seed in (SEEDS if args.profile == "main" else [42]):
                run(dict(settings, seed=seed, epochs=args.epochs, profile=args.profile))
