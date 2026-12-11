import numpy as np
import torch

from adv import attacks, net, tattacks, torchnet

RNG = np.random.default_rng(2)


def photos(n=6):
    return RNG.random((n, 3, 32, 32)), RNG.integers(0, 10, n)


def test_fgsm_numpy_equals_torch_float64():
    p = net.init(0, np.float64)
    x, y = photos()
    ours = attacks.fgsm(p, x, y, 8 / 255)
    theirs = tattacks.fgsm(torchnet.from_numpy(p), torch.tensor(x), torch.tensor(y), 8 / 255)
    assert np.array_equal(ours, theirs.numpy())


def test_fgsm_stays_in_budget_and_range():
    p = net.init(0)
    x, y = photos()
    x[0, 0, 0, 0], x[0, 0, 0, 1] = 0.0, 1.0  # edges: clipping must hold them in [0, 1]
    for eps in (1 / 255, 8 / 255, 16 / 255):
        a = attacks.fgsm(p, x.astype(np.float32), y, eps)
        assert a.min() >= 0 and a.max() <= 1
        assert np.abs(a - x).max() <= eps + 1e-6


def test_fgsm_zero_eps_is_identity():
    p = net.init(0)
    x, y = photos()
    assert np.array_equal(attacks.fgsm(p, x.astype(np.float32), y, 0.0), x.astype(np.float32))


def test_fgsm_raises_loss():
    p = net.init(0, np.float64)
    x, y = photos(32)
    before = net.loss_grads(p, x, y)[0]
    assert net.loss_grads(p, attacks.fgsm(p, x, y, 4 / 255), y)[0] > before


def test_random_sign_is_plus_or_minus_eps():
    x = np.full((2, 3, 32, 32), 0.5)
    d = attacks.random_sign(x, 8 / 255, np.random.default_rng(0)) - x
    assert set(np.round(np.unique(d) * 255, 9)) == {-8.0, 8.0}
    assert 0.45 < (d > 0).mean() < 0.55


def test_fgsm_matches_art():
    from art.attacks.evasion import FastGradientMethod
    from art.estimators.classification import PyTorchClassifier

    p = net.init(1)
    x, y = photos(64)
    x = x.astype(np.float32)
    m = torchnet.from_numpy(p)
    clf = PyTorchClassifier(m, torch.nn.CrossEntropyLoss(), (3, 32, 32), 10,
                            clip_values=(0.0, 1.0), device_type="cpu")
    theirs = FastGradientMethod(clf, eps=8 / 255, batch_size=64).generate(x, y=np.eye(10)[y])
    ours = tattacks.fgsm(m, torch.tensor(x), torch.tensor(y), 8 / 255).numpy()
    assert np.abs(ours - theirs).max() < 1e-6
