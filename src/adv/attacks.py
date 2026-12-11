"""Attacks in NumPy. The noise budget is L-infinity: no pixel moves by more than eps, and every
pixel stays a valid colour in [0, 1].
"""

import numpy as np

from adv import net


def fgsm(p, x, y, eps):
    """Fast Gradient Sign Method: one step of size eps along the sign of the loss gradient for
    the true labels y. The sign spends the whole budget on every pixel, in the direction that
    raises the loss fastest to first order."""
    if eps == 0:
        return x.copy()
    _, _, dx = net.loss_grads(p, x, y)
    return np.clip(x + eps * np.sign(dx), 0, 1).astype(x.dtype)


def random_sign(x, eps, rng):
    """Control: the same size of noise, +eps or -eps per pixel at random."""
    return np.clip(x + eps * rng.choice([-1.0, 1.0], size=x.shape), 0, 1).astype(x.dtype)
