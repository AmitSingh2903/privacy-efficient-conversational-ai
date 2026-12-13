import argparse
from pathlib import Path
import yaml
from src.training.engine import run

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--profile")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"])
    args = vars(p.parse_args())
    cfg = yaml.safe_load(args.pop("config").read_text())
    run({**cfg, **{k: v for k, v in args.items() if v}})
