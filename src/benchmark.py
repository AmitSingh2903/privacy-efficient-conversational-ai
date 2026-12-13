"""Train once on mixed SNRs and evaluate on three paired held-out conditions."""

import argparse
import copy
import csv
import sys
from pathlib import Path
from time import perf_counter

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

if __package__:
    from .dataset import SNRS, TurnTakingDataset
    from .dp_cvae import DPCVAE, PrivateTrainer
    from .sparse_rnn import BiSparseRNN, DenseRNN
else:
    from dataset import SNRS, TurnTakingDataset
    from dp_cvae import DPCVAE, PrivateTrainer
    from sparse_rnn import BiSparseRNN, DenseRNN

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "benchmark_results.csv"
MODES = ("baseline_dense_rnn", "bi_sparse_rnn_only", "dp_sparse_turntaking")
FIELDS = ("mode", "snr", "accuracy_pct", "macro_f1", "rare_class_f1",
          "state_update_pct", "privacy_epsilon", "avg_latency_ms")
BATCH = 128


def mixed_training_set(size, seed):
    # One view per event. The three test sets instead reuse every test event.
    data = TurnTakingDataset(size, seed=seed)
    for offset, snr in enumerate(SNRS[1:], start=1):
        noisy = TurnTakingDataset(size, snr=snr, seed=seed)
        data.x[offset::3] = noisy.x[offset::3]
    return data


def train_encoder(encoder, x, y, epochs, seed):
    head = nn.Linear(2 * encoder.gru.hidden_size, 4).to(x.device)
    optimizer = torch.optim.Adam([*encoder.parameters(), *head.parameters()], lr=0.008)
    order = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for ids in torch.randperm(len(y), generator=order).to(y.device).split(BATCH):
            embedding, _ = encoder(x[ids])
            loss = nn.functional.cross_entropy(head(embedding), y[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    encoder.eval()
    with torch.no_grad():
        features = torch.cat([encoder(batch)[0] for batch in x.split(BATCH)])
    return head, features


def fit_head(initial, x, y, epochs):
    # Same initialization and number of full-batch steps for the sparse ablation.
    head = copy.deepcopy(initial)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.025)
    for _ in range(epochs):
        loss = nn.functional.cross_entropy(head(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return head.eval()


@torch.inference_mode()
def evaluate(mode, snr, encoder, head, x, y, epsilon, repeats):
    def predict():
        logits, updates = [], x.new_zeros(())
        for batch in x.split(BATCH):
            features, rate = encoder(batch)
            logits.append(head(features))
            updates += rate * len(batch)
        return torch.cat(logits), updates / len(x)

    def sync():
        if x.is_cuda:
            torch.cuda.synchronize(x.device)

    predict()  # Warm up kernels and allocations outside the timed region.
    sync()
    start = perf_counter()
    for _ in range(repeats):
        logits, rate = predict()
    sync()
    latency = (perf_counter() - start) * 1000 / (repeats * len(x))
    pred = logits.argmax(1).cpu().numpy()
    scores = f1_score(y, pred, labels=[0, 1, 2, 3], average=None, zero_division=0)
    return dict(zip(FIELDS, (
        mode, snr, f"{100 * accuracy_score(y, pred):.2f}", f"{scores.mean():.4f}",
        f"{scores[2:].mean():.4f}", f"{100 * rate.item():.2f}",
        "N/A" if epsilon is None else f"{epsilon:.4f}", f"{latency:.6f}",
    )))


def run_benchmark(*, epochs=10, train_size=2000, test_size=600, seed=42,
                  device="auto", output=OUTPUT, repeats=10, noise_multiplier=6.0):
    if min(epochs, repeats) < 1 or min(train_size, test_size) < 20:
        raise ValueError("Need positive epochs/repeats and at least 20 examples per split")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(seed)
    print("Device:", torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
          file=sys.stderr, flush=True)
    train = mixed_training_set(train_size, seed)
    x, y = train.x.to(device), train.y.to(device)
    tests = {}
    for snr in SNRS:
        test = TurnTakingDataset(test_size, snr=snr, seed=seed + 1)
        tests[snr] = (test.x.to(device), test.y.numpy())

    rows = []
    for encoder_type, mode in [(DenseRNN, MODES[0]), (BiSparseRNN, MODES[1])]:
        encoder = encoder_type().to(device)
        initial, features = train_encoder(encoder, x, y, epochs, seed)
        head = fit_head(initial, features, y, epochs)
        for snr, (inputs, labels) in tests.items():
            rows.append(evaluate(mode, snr, encoder, head, inputs, labels, None, repeats))

    # Reuse the exact sparse encoder and its original head, without test feedback.
    model = DPCVAE(embedding_dim=features.size(1)).to(device)
    trainer = PrivateTrainer(model, noise_multiplier=noise_multiplier)
    for _ in range(5 * epochs):
        trainer.step(features, y)
    balanced, targets = model.augment(features, y)
    head = fit_head(initial, balanced, targets, epochs)
    for snr, (inputs, labels) in tests.items():
        rows.append(evaluate(MODES[2], snr, encoder, head, inputs, labels,
                             trainer.accountant.epsilon, repeats))
    if device.type == "cuda":
        print(f"Peak allocated: {torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB",
              file=sys.stderr)
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        for dest in (stream, sys.stdout):
            writer = csv.DictWriter(dest, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-multiplier", type=float, default=6.0)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        run_benchmark(**vars(args))
    except torch.cuda.OutOfMemoryError:
        if args.device != "auto":
            raise
    else:
        return
    print("Insufficient GPU memory. Retrying on CPU.", file=sys.stderr)
    torch.cuda.empty_cache()
    args.device = "cpu"
    run_benchmark(**vars(args))


if __name__ == "__main__":
    main()
