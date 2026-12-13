"""Every new training job measures batch-one and batched inference."""
from scripts.run_benchmark import parse
from src.training.engine import run

if __name__ == "__main__":
    args, seeds, common = parse()
    for model in args.models:
        print(model, run(dict(common, model=model, seed=seeds[0]))["efficiency"])
