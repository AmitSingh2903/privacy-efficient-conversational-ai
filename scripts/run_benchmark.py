"""Stage the primary comparisons before expanding the model family."""
import argparse
from src.training.engine import run

SEEDS = [42, 123, 456, 789, 2026]


def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="pilot")
    parser.add_argument("--models", nargs="+", default=["B3", "B7", "B10", "B0", "B1", "B2", "B4", "B5", "B6"])
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    seeds = args.seeds or (SEEDS if args.profile in {"main", "extended"} else [42])
    common = dict(profile=args.profile, device=args.device,
                  epochs=args.epochs or (2 if args.profile in {"development", "pilot"} else 5))
    if args.compact:
        common["snrs"] = ["clean", 0]
    return args, seeds, common


if __name__ == "__main__":
    args, seeds, common = parse()
    for seed in seeds:
        for model in args.models:
            run(dict(common, seed=seed, model=model))
