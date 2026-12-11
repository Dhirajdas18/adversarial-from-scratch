import numpy as np
import torch
import torch.nn.functional as F

from adv import layers

RNG = np.random.default_rng(0)
ATOL = 1e-10


def t(a):
    return torch.tensor(a, dtype=torch.float64, requires_grad=True)


def close(a, b):
    return np.allclose(a, b.detach().numpy(), atol=ATOL, rtol=0)


def test_conv_matches_torch():
    for size in (5, 8):
        x = RNG.standard_normal((2, 2, size, size))
        W, b = RNG.standard_normal((3, 2, 3, 3)), RNG.standard_normal(3)
        out, cache = layers.conv_forward(x, W, b)
        tx, tW, tb = t(x), t(W), t(b)
        tout = F.conv2d(tx, tW, tb, padding=1)
        assert close(out, tout)
        dout = RNG.standard_normal(out.shape)
        tout.backward(torch.tensor(dout))
        dx, dW, db = layers.conv_backward(dout, cache)
        assert close(dx, tx.grad) and close(dW, tW.grad) and close(db, tb.grad)


def test_conv_finite_difference():
    x = RNG.standard_normal((1, 2, 4, 4))
    W, b = RNG.standard_normal((2, 2, 3, 3)), RNG.standard_normal(2)
    dout = RNG.standard_normal((1, 2, 4, 4))
    out, cache = layers.conv_forward(x, W, b)
    dx, dW, _ = layers.conv_backward(dout, cache)
    h = 1e-6
    for arr, grad in ((x, dx), (W, dW)):
        num = np.zeros_like(arr)
        for i in np.ndindex(arr.shape):
            old = arr[i]
            arr[i] = old + h
            plus = (layers.conv_forward(x, W, b)[0] * dout).sum()
            arr[i] = old - h
            minus = (layers.conv_forward(x, W, b)[0] * dout).sum()
            arr[i] = old
            num[i] = (plus - minus) / (2 * h)
        assert np.abs(num - grad).max() / np.abs(grad).max() < 1e-6


def test_relu_matches_torch():
    x = RNG.standard_normal((3, 4))
    x[0, 0] = 0.0  # gradient at exactly 0 is 0, as in PyTorch
    out, cache = layers.relu_forward(x)
    tx = t(x)
    tout = F.relu(tx)
    dout = RNG.standard_normal(x.shape)
    tout.backward(torch.tensor(dout))
    assert close(out, tout) and close(layers.relu_backward(dout, cache), tx.grad)


def test_pool_matches_torch():
    x = RNG.standard_normal((2, 3, 8, 8))
    out, cache = layers.pool_forward(x)
    tx = t(x)
    tout = F.max_pool2d(tx, 2)
    dout = RNG.standard_normal(out.shape)
    tout.backward(torch.tensor(dout))
    assert close(out, tout) and close(layers.pool_backward(dout, cache), tx.grad)


def test_maxpool_ties():
    x = np.ones((1, 1, 4, 4))  # every 2x2 window is a four-way tie
    out, cache = layers.pool_forward(x)
    dout = np.arange(4.0).reshape(1, 1, 2, 2) + 1
    dx = layers.pool_backward(dout, cache)
    tx = t(x)
    F.max_pool2d(tx, 2).backward(torch.tensor(dout))
    assert close(dx, tx.grad)  # one cell per window gets the gradient, the first in row order
    assert np.allclose(dx.reshape(2, 2, 2, 2).sum(axis=(1, 3)), dout[0, 0])


def test_dense_matches_torch():
    x, W, b = RNG.standard_normal((4, 6)), RNG.standard_normal((3, 6)), RNG.standard_normal(3)
    out, cache = layers.dense_forward(x, W, b)
    tx, tW, tb = t(x), t(W), t(b)
    tout = F.linear(tx, tW, tb)
    dout = RNG.standard_normal(out.shape)
    tout.backward(torch.tensor(dout))
    dx, dW, db = layers.dense_backward(dout, cache)
    assert close(out, tout) and close(dx, tx.grad) and close(dW, tW.grad) and close(db, tb.grad)


def test_softmax_xent_matches_torch():
    for scale in (1.0, 1e3):  # 1e3: exp would overflow without the log-sum-exp shift
        z, y = RNG.standard_normal((5, 10)) * scale, RNG.integers(0, 10, 5)
        loss, dz = layers.softmax_xent(z, y)
        tz = t(z)
        tl = F.cross_entropy(tz, torch.tensor(y))
        tl.backward()
        assert np.isfinite(loss) and abs(loss - tl.item()) < ATOL * max(1, scale)
        assert close(dz, tz.grad)
