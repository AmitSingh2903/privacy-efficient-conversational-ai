from pathlib import Path
import json
from src.training.engine import provenance
from src.data.preprocessing import sha

if __name__ == "__main__":
    target = Path("results/audit.json")
    paths = [p for folder in ("scripts", "src", "tests", "configs") for p in Path(folder).rglob("*")
             if p.suffix in (".py", ".yaml") and not p.name.startswith("paper_")]
    paths.extend([Path("requirements.txt"), Path("results/benchmark_results.csv"),
                  Path("docs/legacy_readme.md")])
    result = dict(provenance(), files={p.as_posix(): sha(p) for p in paths})
    if result["files"]["results/benchmark_results.csv"] != "6885f1136a7eea8032c0640e7c846977720718e8d55a6e79f2d58b59ceb0f2ea":
        raise ValueError("Historical CSV has changed")
    target.write_text(json.dumps(result, indent=2))
    print(target, result["source"], result["git"])
