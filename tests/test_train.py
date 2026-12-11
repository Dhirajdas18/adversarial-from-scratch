import json

import numpy as np
import pytest

from adv import data, torchnet, train

needs_data = pytest.mark.skipif(not data.available(), reason="CIFAR-10 not cached")
KW = {"seed": 0, "epochs": 2, "device": "cpu", "limit": 256}


@needs_data
def test_train_runs_and_saves(tmp_path):
    r = train.train(out=tmp_path / "runs", models=tmp_path / "models", **KW)
    assert [h["epoch"] for h in r["history"]] == [1, 2]
    assert all(0 <= h["val_acc"] <= 1 and np.isfinite(h["train_loss"]) for h in r["history"])
    p = torchnet.load_npz(tmp_path / "models" / "normal_s0.npz")
    assert p["c1.W"].shape == (32, 3, 3, 3)
    saved = json.loads((tmp_path / "models" / "normal_s0.json").read_text())
    assert saved["history"] == r["history"] and saved["epochs"] == 2


@needs_data
def test_resume_same_weights(tmp_path):
    a = tmp_path / "a"
    train.train(out=a / "runs", models=a / "models", stop_after=1, **KW)  # "killed" after 1
    assert not (a / "models" / "normal_s0.npz").exists()
    train.train(out=a / "runs", models=a / "models", **KW)  # resumes at epoch 2
    b = tmp_path / "b"
    train.train(out=b / "runs", models=b / "models", **KW)
    pa = torchnet.load_npz(a / "models" / "normal_s0.npz")
    pb = torchnet.load_npz(b / "models" / "normal_s0.npz")
    assert all(np.array_equal(pa[k], pb[k]) for k in pa)


@needs_data
def test_unknown_kind(tmp_path):
    with pytest.raises(ValueError):
        train.train(kind="nope", out=tmp_path, models=tmp_path, **KW)


def test_augment_is_a_shifted_crop():
    import torch

    x = torch.rand(64, 3, 32, 32)
    out = train._augment(x, torch.Generator().manual_seed(0))
    xp = torch.nn.functional.pad(x, (4, 4, 4, 4))
    for i in range(64):  # every output is one 32x32 window of the padded photo, maybe mirrored
        assert any(torch.equal(out[i], w) or torch.equal(out[i].flip(2), w)
                   for w in (xp[i, :, r:r + 32, c:c + 32] for r in range(9) for c in range(9)))
    assert not torch.equal(out, x)


@needs_data
def test_resume_refuses_other_settings(tmp_path):
    train.train(out=tmp_path / "runs", models=tmp_path / "models", stop_after=1, **KW)
    other = {**KW, "limit": 128}
    with pytest.raises(ValueError, match="different settings"):
        train.train(out=tmp_path / "runs", models=tmp_path / "models", **other)
    with pytest.raises(ValueError, match="different settings"):
        train.train(out=tmp_path / "runs", models=tmp_path / "models", **{**KW, "epochs": 3})


@needs_data
def test_train_mlp_runs_and_saves(tmp_path):
    from adv import mlp

    r = train.train("mlp", seed=0, epochs=1, device="cpu", limit=256, out=tmp_path / "runs",
                    models=tmp_path / "models")
    assert set(torchnet.load_npz(r["path"])) == set(mlp.KEYS)


def test_cli_accepts_every_training_kind():
    from unittest import mock

    from adv import cli

    for kind in train.KINDS:
        with mock.patch.object(train, "train") as t, \
                mock.patch("sys.argv", ["adv", "train", kind, "--seed", "1"]):
            cli.main()
        assert t.call_args.args[0] == kind
    with mock.patch("sys.argv", ["adv", "train", "nope"]), pytest.raises(SystemExit):
        cli.main()


def test_adversarial_training_step_equals_numpy():
    """Three PGD-training steps in PyTorch (float64) equal the same steps built from the NumPy
    pieces: attacks.pgd with the same random start, net.loss_grads on the attacked batch, and
    net.sgd_step."""
    import torch

    from adv import attacks, net

    rng = np.random.default_rng(0)
    p = net.init(0, np.float64)
    model = torchnet.from_numpy(p)
    opt = torchnet.sgd(model, 0.05)
    gen, gen_np = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    state = None
    a = train.ADV
    for _ in range(3):
        x = rng.random((4, 3, 32, 32))
        y = rng.integers(0, 10, 4)
        train._step(model, opt, torch.tensor(x), torch.tensor(y), "pgd", gen)
        d0 = ((torch.rand(x.shape, generator=gen_np) * 2 - 1) * a["eps"]).double().numpy()
        xa = attacks.pgd(p, x, y, a["eps"], a["alpha"], a["steps"], delta0=d0)
        _, g, _ = net.loss_grads(p, xa, y)
        p, state = net.sgd_step(p, g, state, 0.05)
    q = torchnet.to_numpy(model)
    assert all(np.allclose(p[k], q[k], atol=1e-10, rtol=0) for k in p)


@needs_data
def test_pgd_training_records_robust_accuracy_and_resumes(tmp_path):
    kw = {**KW, "kind": "pgd"}
    a, b = tmp_path / "a", tmp_path / "b"
    train.train(out=a / "runs", models=a / "models", stop_after=1, **kw)
    r = train.train(out=a / "runs", models=a / "models", **kw)
    train.train(out=b / "runs", models=b / "models", **kw)
    assert all(0 <= h["val_robust"] <= h["val_acc"] + 1e-9 for h in r["history"])
    pa = torchnet.load_npz(a / "models" / "pgd_s0.npz")
    pb = torchnet.load_npz(b / "models" / "pgd_s0.npz")
    assert all(np.array_equal(pa[k], pb[k]) for k in pa)
    meta = json.loads((a / "models" / "pgd_s0.json").read_text())
    assert meta["adv"] == train.ADV
