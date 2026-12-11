"""The network in NumPy: normalise -> [conv 32, ReLU, conv 32, ReLU, pool] -> [conv 64, ReLU,
conv 64, ReLU, pool] -> dense 10. Backpropagation gives the gradient for every weight and for the
input pixels (what an attack needs).
"""

import numpy as np

from adv import data, layers

SHAPES = {"c1": (32, 3), "c2": (32, 32), "c3": (64, 32), "c4": (64, 64)}
KEYS = tuple(f"{n}.{w}" for n in (*SHAPES, "fc") for w in ("W", "b"))


def init(seed: int, dtype=np.float32) -> dict:
    """PyTorch's default: weights and biases uniform in +-1/sqrt(fan_in)."""
    rng = np.random.default_rng(seed)
    p = {}
    for n, (out, inp) in SHAPES.items():
        bound = 1 / np.sqrt(inp * 9)
        p[f"{n}.W"] = rng.uniform(-bound, bound, (out, inp, 3, 3))
        p[f"{n}.b"] = rng.uniform(-bound, bound, out)
    bound = 1 / np.sqrt(64 * 8 * 8)
    p["fc.W"] = rng.uniform(-bound, bound, (10, 64 * 8 * 8))
    p["fc.b"] = rng.uniform(-bound, bound, 10)
    return {k: v.astype(dtype) for k, v in p.items()}


def _forward(p, x):
    dtype = p["c1.W"].dtype
    caches = []
    h = (x - data.MEAN.astype(dtype)[:, None, None]) / data.STD.astype(dtype)[:, None, None]
    for block in (("c1", "c2"), ("c3", "c4")):
        for n in block:
            h, c = layers.conv_forward(h, p[f"{n}.W"], p[f"{n}.b"])
            caches.append(c)
            h, c = layers.relu_forward(h)
            caches.append(c)
        h, c = layers.pool_forward(h)
        caches.append(c)
    shape = h.shape
    logits, c = layers.dense_forward(h.reshape(len(h), -1), p["fc.W"], p["fc.b"])
    return logits, caches + [c], shape


def forward(p, x):
    return _forward(p, x)[0]


def predict_proba(p, x):
    z = forward(p, x)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def predict(p, x):
    return forward(p, x).argmax(axis=1)


def loss_grads(p, x, y):
    """(mean log loss, gradient for every weight, gradient for the raw input pixels)."""
    logits, caches, shape = _forward(p, x)
    loss, d = layers.softmax_xent(logits, y)
    g = {}
    d, g["fc.W"], g["fc.b"] = layers.dense_backward(d, caches.pop())
    d = d.reshape(shape)
    for block in (("c3", "c4"), ("c1", "c2")):
        d = layers.pool_backward(d, caches.pop())
        for n in reversed(block):
            d = layers.relu_backward(d, caches.pop())
            d, g[f"{n}.W"], g[f"{n}.b"] = layers.conv_backward(d, caches.pop())
    dx = d / data.STD.astype(d.dtype)[:, None, None]  # chain rule through the normalisation
    return loss, g, dx


def sgd_step(p, grads, state, lr, momentum=0.9, weight_decay=5e-4):
    """PyTorch's SGD: g + decay * w (weights only, not biases); buf = momentum * buf + g;
    w -= lr * buf. state = the momentum buffers (None at the start)."""
    state = state or {k: np.zeros_like(v) for k, v in p.items()}
    new_p, new_s = {}, {}
    for k in p:
        g = grads[k] + weight_decay * p[k] if k.endswith(".W") else grads[k]
        new_s[k] = momentum * state[k] + g
        new_p[k] = p[k] - lr * new_s[k]
    return new_p, new_s
