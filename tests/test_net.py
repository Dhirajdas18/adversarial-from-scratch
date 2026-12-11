import numpy as np
import torch
import torch.nn.functional as F

from adv import net, torchnet

RNG = np.random.default_rng(1)
ATOL = 1e-10


def batch(n=4):
    return RNG.random((n, 3, 32, 32)), RNG.integers(0, 10, n)


def test_roundtrip_weights():
    p = net.init(3, np.float64)
    m = torchnet.from_numpy(p)
    q = torchnet.to_numpy(m)
    assert set(p) == set(q) == set(net.KEYS)
    assert all(np.array_equal(p[k], q[k]) for k in p)
    x, _ = batch()
    logits = m(torch.tensor(x)).detach().numpy()
    assert np.allclose(net.forward(p, x), logits, atol=ATOL, rtol=0)


def test_init_scale():
    p = net.init(0)
    bound = 1 / np.sqrt(3 * 9)  # PyTorch default: U(-1/sqrt(fan_in), 1/sqrt(fan_in))
    assert p["c1.W"].dtype == np.float32 and np.abs(p["c1.W"]).max() <= bound
    assert np.abs(p["c1.W"]).max() > 0.9 * bound


def test_loss_and_grads_match_torch():
    p = net.init(0, np.float64)
    x, y = batch()
    loss, grads, _ = net.loss_grads(p, x, y)
    m = torchnet.from_numpy(p)
    tl = F.cross_entropy(m(torch.tensor(x)), torch.tensor(y))
    tl.backward()
    assert abs(loss - tl.item()) < ATOL
    tg = torchnet.grads_to_numpy(m)
    for k in net.KEYS:
        assert np.allclose(grads[k], tg[k], atol=ATOL, rtol=0), k


def test_input_grad_matches_torch():
    p = net.init(0, np.float64)
    x, y = batch()
    _, _, dx = net.loss_grads(p, x, y)
    tx = torch.tensor(x, requires_grad=True)  # raw pixels: normalisation is inside the model
    F.cross_entropy(torchnet.from_numpy(p)(tx), torch.tensor(y)).backward()
    assert np.allclose(dx, tx.grad.numpy(), atol=ATOL, rtol=0)


def test_sgd_three_steps_match_torch():
    p = net.init(0, np.float64)
    m = torchnet.from_numpy(p)
    opt = torchnet.sgd(m, lr=0.05)
    state = None
    for _ in range(3):
        x, y = batch(8)
        _, grads, _ = net.loss_grads(p, x, y)
        p, state = net.sgd_step(p, grads, state, lr=0.05)
        opt.zero_grad()
        F.cross_entropy(m(torch.tensor(x)), torch.tensor(y)).backward()
        opt.step()
    q = torchnet.to_numpy(m)
    for k in net.KEYS:
        assert np.allclose(p[k], q[k], atol=ATOL, rtol=0), k


def test_float32_logits_close():
    p = net.init(0)
    x, _ = batch()
    x = x.astype(np.float32)
    logits = torchnet.from_numpy(p)(torch.tensor(x)).detach().numpy()
    assert np.allclose(net.forward(p, x), logits, atol=1e-4, rtol=0)
