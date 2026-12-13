import csv
import math

import pytest
import torch

from src.benchmark import FIELDS, MODES, run_benchmark
from src.dataset import SNRS, TurnTakingDataset
from src.dp_cvae import DPCVAE, PrivateTrainer, clip_per_sample
from src.sparse_rnn import BiSparseRNN


def test_imbalance_and_paired_feature_snr():
    clean = TurnTakingDataset(400)
    assert torch.bincount(clean.y).tolist() == [300, 60, 20, 20]
    assert torch.equal(clean.x, TurnTakingDataset(400).x)
    assert not torch.equal(clean.x, TurnTakingDataset(400, seed=43).x)
    for snr, expected in [("10dB", 10), ("0dB", 0)]:
        noisy = TurnTakingDataset(400, snr=snr)
        assert torch.equal(clean.y, noisy.y)
        assert torch.equal(clean.x[..., 3:], noisy.x[..., 3:])
        signal = clean.x[..., :3].square().mean((1, 2))
        noise = (noisy.x - clean.x)[..., :3].square().mean((1, 2))
        db = 10 * torch.log10(signal / noise)
        assert torch.allclose(db, torch.full_like(db, expected), atol=1e-5)


def test_recurrent_work_and_gate_gradient():
    torch.manual_seed(7)
    encoder = BiSparseRNN(hidden_size=12)
    lengths = []
    encoder.gru.register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1)))
    embedding, rate = encoder(TurnTakingDataset(16).x)
    assert embedding.shape == (16, 24)
    assert encoder.gru.bidirectional
    assert lengths == [13]
    assert rate.item() == pytest.approx(lengths[0] / 40)
    assert 0.25 <= rate.item() <= 0.4
    assert rate.item() < 0.6
    embedding.square().mean().backward()
    assert encoder.gate[0].weight.grad.abs().sum() > 0


def test_joint_per_sample_clipping():
    grads = {"a": torch.tensor([[3.0], [0.1]]), "b": torch.tensor([[4.0], [0.2]])}
    clipped = clip_per_sample(grads, 1.0)
    assert torch.allclose(clipped["a"], torch.tensor([[0.6], [0.1]]))
    assert torch.allclose(clipped["b"], torch.tensor([[0.8], [0.2]]))


def test_private_update_noise_variances_and_balance():
    torch.manual_seed(123)
    model = DPCVAE(8)
    trainer = PrivateTrainer(model, clip=0.5, noise_multiplier=2, chunk_size=7)
    y = TurnTakingDataset(40).y
    x = torch.randn(40, 8) * (1 + y[:, None])
    for param in (model.prior_logvar, model.decoder_logvar):
        assert torch.unique(param.detach(), dim=0).size(0) == 1
    assert trainer.accountant.epsilon == 0
    # Reproduce the expected Gaussian draw with a test-only generator and
    # verify that subtracting it leaves a gradient bounded by the clip.
    trainer.noise_rng.manual_seed(31)
    reference = torch.Generator().manual_seed(31)
    epsilon = trainer.step(x, y)
    assert epsilon == pytest.approx(1/8 + 2 * math.sqrt(math.log(1e5)/8))
    residuals = []
    for p in model.parameters():
        noise = torch.empty_like(p).normal_(std=2.0, generator=reference)
        residuals.append((p.grad - noise / len(y)).flatten())
    residual_norm = torch.cat(residuals).norm()
    assert 0 < residual_norm <= 0.5
    assert trainer.step(x, y) > epsilon
    for param in (model.prior_logvar, model.decoder_logvar):
        assert torch.unique(param.detach().exp(), dim=0).size(0) == 4
    balanced, targets = model.augment(x, y)
    assert torch.bincount(targets).tolist() == [30] * 4
    assert balanced.shape == (120, 8)
    assert torch.isfinite(balanced).all()


def test_one_epoch_all_modes(tmp_path):
    output = tmp_path / "benchmark_results.csv"
    rows = run_benchmark(epochs=1, train_size=80, test_size=40, device="cpu",
                         repeats=1, output=output)
    with output.open(newline="", encoding="utf-8") as stream:
        assert list(csv.DictReader(stream)) == rows
    assert tuple(rows[0]) == FIELDS
    assert [(r["mode"], r["snr"]) for r in rows] == [(m, s) for m in MODES for s in SNRS]
    for row in rows:
        assert 0 <= float(row["accuracy_pct"]) <= 100
        assert 0 <= float(row["macro_f1"]) <= 1
        assert 0 <= float(row["rare_class_f1"]) <= 1
        assert float(row["avg_latency_ms"]) > 0
        assert float(row["state_update_pct"]) == (100 if row["mode"] == MODES[0] else 32.5)
        if row["mode"] == MODES[2]:
            assert float(row["privacy_epsilon"]) > 0
        else:
            assert row["privacy_epsilon"] == "N/A"
