import math
import json
import numpy as np
import pytest
import torch

from src.data.alignment import asof, reference
from src.data.events import events, windows
from src.data.splits import split, validate_split
from src.data.windows import Histories
from src.models.network import Forecast, compact
from src.evaluation.metrics import score, thresholds, timing
from src.privacy.augmentation import calibrate, generate
from src.features.audio import acoustic, corrupt, SR
from src.training.engine import checkpoint, restore, run


@pytest.mark.parametrize("snr", [-5, 0, 5, 10, 20])
def test_waveform_noise_and_prefix_invariance(snr):
    rng = np.random.default_rng(4)
    wave = rng.normal(size=4*SR).astype("float32") * 0.03
    a, achieved = corrupt(wave, snr, 15)
    assert achieved == pytest.approx(snr, abs=1e-4)
    assert 10*np.log10((wave**2).sum()/((wave-a)**2).sum()) == pytest.approx(snr, abs=1e-4)
    wave[SR:] = 0
    b, _ = corrupt(wave, snr, 15)
    np.testing.assert_array_equal(a[:SR], b[:SR])
    np.testing.assert_allclose(acoustic(a)[:20], acoustic(b)[:20], atol=1e-5)


def test_asof_and_timestamp_bounds(tmp_path):
    x, ok = asof(np.array([[10], [20]]), np.array([0.1, 0.2]), np.array([0.05, 0.15, 0.3]))
    assert x[:, 0].tolist() == [0, 10, 0]
    assert ok.tolist() == [False, True, False]
    p = tmp_path / "vad.jsonl"
    p.write_text('{"start":0.2,"end":0.4}')
    assert np.flatnonzero(reference(p, 20)).tolist() == [4, 5, 6, 7]
    with pytest.raises(ValueError):
        reference(p, 2)


def test_multilabel_and_horizon_boundary():
    a = np.zeros((200, 2), bool)
    a[100:130, 0] = True
    a[120:124, 1] = True
    a[135:155, 0] = True
    a[162:184, 1] = True
    y, log = events(a)
    assert y[120].tolist() == [0, 0, 1, 1]
    assert y[135, 0] and y[162, 1] and log
    cuts, z = windows(y)
    assert cuts[0] == 120 and z[0].tolist() == [0, 0, 1, 1]
    assert z[1, 0] == 1 and not z[0, 0]


def test_connected_split_and_duplicate_guards():
    rows = [dict(id=str(i), people=[a, b]) for i, (a,b) in enumerate(["ab","bc","de","fg","hi"])]
    records = split(rows)
    assert records == split(rows)
    assert len({r["part"] for r in records if "b" in r["people"]}) == 1
    with pytest.raises(ValueError):
        validate_split(records + records[:1], "participant")
    with pytest.raises(ValueError):
        split(rows[:2])
    assert len(split(rows, "conversation")) == len(rows)


@pytest.mark.parametrize("model", [f"B{i}" for i in range(11)])
def test_modes_and_masked_modalities(model):
    torch.manual_seed(3)
    net = Forecast(model).eval()
    x = torch.randn(3, 20, 143)
    x[..., -3:] = 1
    a, m, _, _ = net(x)
    assert a.shape == (3, 4) and torch.equal(a, net(x)[0])
    if net.sparse:
        assert torch.all(m.sum(1) == 7)
    if model == "B2":
        _, h = net.stream(x[:, :10])
        torch.testing.assert_close(net.stream(x[:, 10:], h)[0], a)
    if model == "B10":
        net.train()
        logits, _, aux, _ = net(x)
        (logits.sum()+aux.sum()).backward()
        assert net.scorer[0].weight.grad.abs().sum() > 0
        assert net.reliability[0].weight.grad.abs().sum() > 0


def test_compaction_matches_explicit_state_carry():
    x, score = torch.randn(2, 10, 4), torch.randn(2, 10)
    short, mask = compact(x, score, 0.3, "energy")
    rnn = torch.nn.GRU(4, 6, batch_first=True)
    h = torch.zeros(1, 2, 6)
    for i in range(10):
        h = torch.where(mask[:, i].bool()[None, :, None], rnn(x[:, i:i+1], h)[1], h)
    torch.testing.assert_close(h, rnn(short)[1])
    assert short.size(1) == 3


def test_synthetic_fixture_real_loader_and_leakage(tmp_path, monkeypatch):
    import soundfile as sf
    from src.data.preprocessing import prepare, paths, sha
    from src.data.validation import stats
    monkeypatch.chdir(tmp_path)
    rows = split([dict(id=str(i), people=[f"{i}a", f"{i}b"], ids=[f"{i}a", f"{i}b"], path="fixture")
                  for i in range(4)])
    root = tmp_path/"fixture"
    rng = np.random.default_rng(15)
    for r in rows:
        for j, fid in enumerate(r["ids"]):
            for folder in ("audio", "metadata/vad"):
                (root/folder).mkdir(parents=True, exist_ok=True)
            sf.write(root/"audio"/(fid+".wav"), rng.normal(0, .05, 10*SR), SR)
            segments = [[5, 7], [7.5, 8.5]] if not j else [[6, 6.3], [9, 9.8]]
            (root/"metadata/vad"/(fid+".jsonl")).write_text("\n".join(
                json.dumps(dict(start=a, end=b)) for a,b in segments))
            for name, dim in zip(["alignment_head_rotation", "gaze_encodings", "FAUValue", "is_valid"], [3,2,24,1]):
                path = root/"movement"/name
                path.mkdir(parents=True, exist_ok=True)
                np.save(path/fid, np.ones((300, dim)))
        r.update(prepare(r))
        r["checks"] = {"clean.npy": sha(paths(r)/"clean.npy")}
    cfg = dict(history=4, horizon=500, missing="audio")
    train = Histories(rows, cfg, "train")
    test = Histories(rows, cfg, "test", train.norm)
    assert test[0][0][:, :24].abs().sum() == 0
    assert test[0][0][:, -3].sum() == 0
    before = train[0][0].clone()
    train.frames[0][120:] = 999
    torch.testing.assert_close(train[0][0], before)
    with pytest.raises(ValueError):
        Histories(rows, cfg, "test")
    path = tmp_path/"data/manifests/fixture.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(records=rows, unit="participant", stats=stats(rows))))
    path.with_suffix(".sha256").write_text(sha(path))
    cfg.update(profile="fixture", model="B10", epochs=1, snrs=["clean"], device="cpu")
    first = run(cfg)
    assert first == run(cfg)
    assert first["metrics"]["clean"]["update_rate"] == pytest.approx(0.35)


def test_privacy_budgets_and_fixed_variance():
    for eps in (1, 2, 4, 8, 16):
        delta, m = calibrate(400, 5, eps)
        rho = 5/(2*m*m)
        assert rho+2*math.sqrt(rho*math.log(1/delta)) == pytest.approx(eps)
    z, labels = torch.randn(16, 6), torch.randint(0, 2, (16, 4)).float()
    fake, y, meta = generate(z, labels, dict(variance="fixed", augment="private", vae_steps=2, epsilon=2))
    assert meta["epsilon"] == pytest.approx(2)
    assert fake.shape == (2, 6) and y.sum().item() == 2


def test_metrics_and_checkpoint(tmp_path):
    y = np.tile(np.eye(4), (3, 1))
    p = y*.8+.1
    report = score(y, p, thresholds(y, p), 1)
    assert report["macro_f1"] == report["rare_ap"] == 1
    assert report["labels"]["hold"]["brier"] == pytest.approx(.01)
    assert timing([(0, 1), (0, 2)], [y], np.ones((2, 4)), 20, 100)["overlap_onset"]["matches"] == 1
    net = Forecast("B3")
    opt = torch.optim.Adam(net.parameters())
    original = net.head.weight.detach().clone()
    checkpoint(tmp_path/"step.pt", dict(model=net.state_dict(), optimizer=opt.state_dict(),
                                       rng=torch.get_rng_state(), cuda=None))
    with torch.no_grad():
        net.head.weight.zero_()
    restore(tmp_path/"step.pt", net, opt)
    torch.testing.assert_close(net.head.weight, original)
