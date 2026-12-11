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


def test_pgd_numpy_equals_torch_float64():
    p = net.init(0, np.float64)
    x, y = photos()
    d0 = np.random.default_rng(5).uniform(-8 / 255, 8 / 255, x.shape)
    for target in (None, (y + 1) % 10):
        ours = attacks.pgd(p, x, y, 8 / 255, 2 / 255, 5, delta0=d0, target=target)
        theirs = tattacks.pgd(torchnet.from_numpy(p), torch.tensor(x), torch.tensor(y), 8 / 255,
                              2 / 255, 5, delta0=torch.tensor(d0),
                              target=None if target is None else torch.tensor(target))
        assert np.array_equal(ours, theirs.numpy())


def test_pgd_stays_in_box_and_range():
    p = net.init(0)
    x, y = photos()
    x = x.astype(np.float32)
    x[0, 0, 0, :2] = 0.0, 1.0
    d0 = np.random.default_rng(0).uniform(-8 / 255, 8 / 255, x.shape).astype(np.float32)
    a = attacks.pgd(p, x, y, 8 / 255, 3 / 255, 7, delta0=d0)
    assert a.min() >= 0 and a.max() <= 1 and np.abs(a - x).max() <= 8 / 255 + 1e-6


def test_pgd_one_full_step_is_fgsm():
    p = net.init(0, np.float64)
    x, y = photos()
    assert np.array_equal(attacks.pgd(p, x, y, 4 / 255, 4 / 255, 1), attacks.fgsm(p, x, y, 4 / 255))


def test_targeted_pgd_raises_target_probability():
    p = net.init(0, np.float64)
    x, y = photos(16)
    t = (y + 3) % 10
    before = net.predict_proba(p, x)[np.arange(16), t].mean()
    after = net.predict_proba(p, attacks.pgd(p, x, y, 8 / 255, 2 / 255, 10, target=t))
    assert after[np.arange(16), t].mean() > before


def test_pgd_matches_art():
    from art.attacks.evasion import ProjectedGradientDescent
    from art.estimators.classification import PyTorchClassifier

    p = net.init(1)
    x, y = photos(32)
    x = x.astype(np.float32)
    m = torchnet.from_numpy(p)
    clf = PyTorchClassifier(m, torch.nn.CrossEntropyLoss(), (3, 32, 32), 10,
                            clip_values=(0.0, 1.0), device_type="cpu")
    for target in (None, (y + 1) % 10):
        art = ProjectedGradientDescent(clf, eps=8 / 255, eps_step=2 / 255, max_iter=5,
                                       num_random_init=0, targeted=target is not None,
                                       batch_size=32, verbose=False)
        theirs = art.generate(x, y=np.eye(10)[y if target is None else target])
        ours = tattacks.pgd(m, torch.tensor(x), torch.tensor(y), 8 / 255, 2 / 255, 5,
                            target=None if target is None else torch.tensor(target)).numpy()
        assert np.abs(ours - theirs).max() < 1e-5
