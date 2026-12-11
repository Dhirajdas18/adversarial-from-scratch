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
