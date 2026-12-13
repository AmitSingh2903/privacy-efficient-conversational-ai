# Reproduction on Windows or CUDA Linux

From the repository root, commands use Python 3.10.0 and torch 2.7.1+cu118 on the local workstation. Activate the environment first, or substitute its full python.exe path. On Windows use the block below. For Linux use python3 -m venv .venv and source .venv/bin/activate, choosing a compatible PyTorch wheel. T4 execution is supported by device selection but unverified here.

```powershell
git clone https://github.com/AmitSingh2903/privacy-efficient-conversational-ai.git
Set-Location privacy-efficient-conversational-ai
py -3.10 -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m scripts.audit_repository
python -m pytest -q
python src/benchmark.py --output results/reproduction/new_legacy.csv
python -m scripts.download_data --dataset seamless --profile smoke
python -m scripts.prepare_data --dataset seamless
python -m scripts.validate_data
python -m scripts.reproduce --profile pilot --download
```

The pilot command fetches selected assets and performs preparation, validation, training and reporting. Omit --download with the local acquisition manifest present. The same scientific run can be split into steps.

```powershell
python -m scripts.download_data --dataset seamless --profile pilot
python -m scripts.prepare_data --profile pilot
python -m scripts.validate_data --profile pilot
python -m scripts.run_benchmark --profile pilot --epochs 2 --models B3 B7 B10 --seeds 42 123
python -m scripts.run_benchmark --profile pilot --epochs 2 --models B0 B1 B2 B6
python -m scripts.pilot_controls
python -m scripts.generate_report --profile pilot
python -m scripts.prepare_data --profile pilot --name development --limit 12
python -m scripts.run_benchmark --profile development --models B3 B7 B10 B0 B1 B2 B4 B5 B6 B8 B9
python -m scripts.development_ablations
python -m scripts.generate_report --profile development
python -m scripts.verify_artifact
```

### Other entry points

```powershell
python -m scripts.train --config configs/bigru.yaml
python -m scripts.train --config configs/bisparse.yaml
python -m scripts.train --config configs/reliability_aware.yaml
python -m scripts.run_ablations --profile pilot --stage budget --epochs 2
python -m scripts.evaluate_privacy --profile pilot --epochs 2
python -m scripts.benchmark_efficiency --profile pilot --epochs 2 --models B3 B7 B10
python -m scripts.statistical_analysis --profile pilot
python -m scripts.generate_figures --profile pilot
python -m scripts.generate_tables --profile pilot
python -m scripts.download_data --dataset seamless --profile main
python -m scripts.prepare_data --profile main
python -m scripts.run_benchmark --profile main
```

Use separate manifest names for alternative split policies or optimization budgets. Analysis rejects mismatched primary training policies. Other ablation stages are fusion, missing, history, horizon, training, channel, unseen and gate. Unseen noise requires the licensed noise pools. Use a clean Python process after source edits. Run metadata includes source digest, configuration, environment, manifest digest and Git HEAD when available. Original historical measurements predate the Git checkout. Checkpoints resume at epoch boundaries. CVAE training is recomputed after interruption. A completed run reuses its output. Repeated private fits require fresh noise and additional accounting. No seed guarantees bitwise GPU identity.

All commands run locally. Latency reflects machine load. Do not use profile development to select pilot thresholds. Keep historical output paths intact. Use a new output path for each legacy rerun.
