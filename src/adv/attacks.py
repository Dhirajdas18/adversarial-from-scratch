"""Attacks in NumPy. The noise budget is L-infinity: no pixel moves by more than eps, and every
pixel stays a valid colour in [0, 1].
"""

import numpy as np

from adv import mlp, net


def _arch(p):
    """The NumPy module (net = CNN, mlp = dense network) these weights belong to."""
    return mlp if "fc1.W" in p else net


def fgsm(p, x, y, eps):
    """Fast Gradient Sign Method: one step of size eps along the sign of the loss gradient for
    the true labels y. The sign spends the whole budget on every pixel, in the direction that
    raises the loss fastest to first order."""
    if eps == 0:
        return x.copy()
    _, _, dx = _arch(p).loss_grads(p, x, y)
    return np.clip(x + eps * np.sign(dx), 0, 1).astype(x.dtype)


def random_sign(x, eps, rng):
    """Control: the same size of noise, +eps or -eps per pixel at random."""
    return np.clip(x + eps * rng.choice([-1.0, 1.0], size=x.shape), 0, 1).astype(x.dtype)


def pgd(p, x, y, eps, alpha, steps, delta0=None, target=None):
    """Projected Gradient Descent (Madry et al. 2018): from x + delta0 (a random start in the eps
    box, or none), take `steps` sign steps of size alpha, each followed by clipping to [0, 1] and
    projection back into the box |x_adv - x| <= eps. Untargeted: raise the loss of the true label.
    Targeted: lower the loss of `target`. Returns the last iterate."""
    xa = x.copy() if delta0 is None else np.clip(x + delta0, 0, 1).astype(x.dtype)
    lab, sign = (y, 1.0) if target is None else (target, -1.0)
    for _ in range(steps):
        _, _, dx = _arch(p).loss_grads(p, xa, lab)
        xa = np.clip(xa + sign * alpha * np.sign(dx), 0, 1)
        xa = (x + np.clip(xa - x, -eps, eps)).astype(x.dtype)
    return xa
