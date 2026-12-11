"""The same attacks in PyTorch, for all 10,000 test photos on the GPU. Each is checked equal to
its NumPy twin in adv.attacks."""

import torch
import torch.nn.functional as F


def fgsm(model, x, y, eps):
    if eps == 0:
        return x.clone()
    x = x.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(F.cross_entropy(model(x), y), x)
    return (x.detach() + eps * g.sign()).clamp(0, 1)


def pgd(model, x, y, eps, alpha, steps, delta0=None, target=None):
    xa = x.clone() if delta0 is None else (x + delta0).clamp(0, 1)
    lab, sign = (y, 1.0) if target is None else (target, -1.0)
    for _ in range(steps):
        xa.requires_grad_(True)
        (g,) = torch.autograd.grad(F.cross_entropy(model(xa), lab), xa)
        xa = (xa.detach() + sign * alpha * g.sign()).clamp(0, 1)
        xa = x + (xa - x).clamp(-eps, eps)
    return xa.detach()
