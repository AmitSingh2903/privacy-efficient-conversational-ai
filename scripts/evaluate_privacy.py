import argparse
from src.training.engine import run
from scripts.run_benchmark import SEEDS

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="pilot")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--vae-steps", type=int, default=20)
    parser.add_argument("--budgets", nargs="+", type=float, default=[1, 2, 4, 8, 16])
    args = parser.parse_args()
    for seed in (SEEDS if args.profile == "main" else [42]):
        common = dict(seed=seed, profile=args.profile, epochs=args.epochs, vae_steps=args.vae_steps)
        for method in ("none", "oversample", "weighted", "focal"):
            run(dict(common, model="B7", augment=method))
        for variance in ("learned", "fixed"):
            run(dict(common, model="B8", variance=variance))
            for eps in args.budgets:
                run(dict(common, model="B9", variance=variance, epsilon=eps))
