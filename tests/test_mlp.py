import numpy as np
import torch
import torch.nn.functional as F

from adv import attacks, mlp, tattacks, torchnet

RNG = np.random.default_rng(7)
ATOL = 1e-10


def batch(n=4):
    return RNG.random((n, 3, 32, 32)), RNG.integers(0, 10, n)


def test_roundtrip_and_forward_match_torch():
    p = mlp.init(3, np.float64)
    m = torchnet.from_numpy(p)
    assert isinstance(m, torchnet.MLP)
    q = torchnet.to_numpy(m)
    assert set(q) == set(mlp.KEYS) and all(np.array_equal(p[k], q[k]) for k in p)
    x, _ = batch()
    assert np.allclose(mlp.forward(p, x), m(torch.tensor(x)).detach().numpy(), atol=ATOL, rtol=0)


def test_loss_weight_and_pixel_grads_match_torch():
    p = mlp.init(0, np.float64)
    x, y = batch()
    loss, grads, dx = mlp.loss_grads(p, x, y)
    m = torchnet.from_numpy(p)
    xt = torch.tensor(x, requires_grad=True)
    tl = F.cross_entropy(m(xt), torch.tensor(y))
    tl.backward()
    assert abs(loss - tl.item()) < ATOL
    tg = torchnet.grads_to_numpy(m)
    assert all(np.allclose(grads[k], tg[k], atol=ATOL, rtol=0) for k in mlp.KEYS)
    assert np.allclose(dx, xt.grad.numpy(), atol=ATOL, rtol=0)


def test_attacks_on_an_mlp_equal_torch():
    p = mlp.init(1, np.float64)
    x, y = batch(6)
    m = torchnet.from_numpy(p)
    xt, yt = torch.tensor(x), torch.tensor(y)
    assert np.array_equal(attacks.fgsm(p, x, y, 8 / 255), tattacks.fgsm(m, xt, yt, 8 / 255).numpy())
    assert np.array_equal(attacks.pgd(p, x, y, 8 / 255, 2 / 255, 4),
                          tattacks.pgd(m, xt, yt, 8 / 255, 2 / 255, 4).numpy())


def test_load_npz_reads_an_mlp(tmp_path):
    p = mlp.init(2)
    torchnet.save_npz(torchnet.from_numpy(p), tmp_path / "m.npz")
    q = torchnet.load_npz(tmp_path / "m.npz")
    assert set(q) == set(mlp.KEYS) and all(np.array_equal(p[k], q[k]) for k in p)
