"""A second architecture for the transfer experiment, in NumPy: normalise -> dense 3072 -> 512,
ReLU -> dense 512 -> 512, ReLU -> dense 10. No convolutions: it sees the photo as one long list of
numbers. Same interface as adv.net.
"""

import numpy as np

from adv import data, layers

SIZES = {"fc1": (512, 3 * 32 * 32), "fc2": (512, 512), "fc3": (10, 512)}
KEYS = tuple(f"{n}.{w}" for n in SIZES for w in ("W", "b"))


def init(seed: int, dtype=np.float32) -> dict:
    """PyTorch's default: weights and biases uniform in +-1/sqrt(fan_in)."""
    rng = np.random.default_rng(seed)
    p = {}
    for n, (out, inp) in SIZES.items():
        bound = 1 / np.sqrt(inp)
        p[f"{n}.W"] = rng.uniform(-bound, bound, (out, inp))
        p[f"{n}.b"] = rng.uniform(-bound, bound, out)
    return {k: v.astype(dtype) for k, v in p.items()}


def _forward(p, x):
    dtype = p["fc1.W"].dtype
    h = (x - data.MEAN.astype(dtype)[:, None, None]) / data.STD.astype(dtype)[:, None, None]
    h = h.reshape(len(h), -1)
    caches = []
    for n in ("fc1", "fc2"):
        h, c = layers.dense_forward(h, p[f"{n}.W"], p[f"{n}.b"])
        caches.append(c)
        h, c = layers.relu_forward(h)
        caches.append(c)
    logits, c = layers.dense_forward(h, p["fc3.W"], p["fc3.b"])
    return logits, caches + [c]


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
    logits, caches = _forward(p, x)
    loss, d = layers.softmax_xent(logits, y)
    g = {}
    d, g["fc3.W"], g["fc3.b"] = layers.dense_backward(d, caches.pop())
    for n in ("fc2", "fc1"):
        d = layers.relu_backward(d, caches.pop())
        d, g[f"{n}.W"], g[f"{n}.b"] = layers.dense_backward(d, caches.pop())
    dx = d.reshape(x.shape) / data.STD.astype(d.dtype)[:, None, None]
    return loss, g, dx
