"""The same network in PyTorch, for training at scale on the Mac's GPU (MPS), with weights that
convert to and from the NumPy model one to one."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from adv import data, mlp, net


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        for n, (out, inp) in net.SHAPES.items():
            setattr(self, n, nn.Conv2d(inp, out, 3, padding=1))
        self.fc = nn.Linear(64 * 8 * 8, 10)
        self.register_buffer("mean", torch.tensor(data.MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(data.STD).view(1, 3, 1, 1))

    def forward(self, x):
        h = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)
        h = F.max_pool2d(F.relu(self.c2(F.relu(self.c1(h)))), 2)
        h = F.max_pool2d(F.relu(self.c4(F.relu(self.c3(h)))), 2)
        return self.fc(h.flatten(1))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        for n, (out, inp) in mlp.SIZES.items():
            setattr(self, n, nn.Linear(inp, out))
        self.register_buffer("mean", torch.tensor(data.MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(data.STD).view(1, 3, 1, 1))

    def forward(self, x):
        h = ((x - self.mean.to(x.dtype)) / self.std.to(x.dtype)).flatten(1)
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(h)))))


def keys(p) -> tuple:
    """The weight names of whichever network these weights belong to."""
    return mlp.KEYS if "fc1.W" in p else net.KEYS


def _name(key):
    n, w = key.split(".")
    return f"{n}.{'weight' if w == 'W' else 'bias'}"


def to_numpy(model) -> dict:
    sd = model.state_dict()
    return {k: sd[_name(k)].detach().cpu().numpy().copy() for k in keys(sd_keys(sd))}


def grads_to_numpy(model) -> dict:
    params = dict(model.named_parameters())
    return {k: params[_name(k)].grad.detach().cpu().numpy().copy()
            for k in keys(sd_keys(params))}


def sd_keys(sd) -> dict:
    """PyTorch names (fc1.weight) as our names (fc1.W), so keys() can tell the network."""
    return {k.replace(".weight", ".W").replace(".bias", ".b"): None for k in sd}


def from_numpy(p) -> nn.Module:
    m = (MLP() if "fc1.W" in p else Net()).to(torch.from_numpy(np.asarray(p[keys(p)[0]])).dtype)
    with torch.no_grad():
        for k in keys(p):
            dict(m.named_parameters())[_name(k)].copy_(torch.from_numpy(np.asarray(p[k])))
    return m


def sgd(model, lr, momentum=0.9, weight_decay=5e-4):
    """SGD with weight decay on weights only, matching net.sgd_step."""
    w = [q for n, q in model.named_parameters() if n.endswith("weight")]
    b = [q for n, q in model.named_parameters() if n.endswith("bias")]
    return torch.optim.SGD([{"params": w, "weight_decay": weight_decay},
                            {"params": b, "weight_decay": 0.0}], lr=lr, momentum=momentum)


def save_npz(model, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: v.astype(np.float32) for k, v in to_numpy(model).items()})
    tmp.replace(path)


def load_npz(path) -> dict:
    with np.load(path) as d:
        return {k: d[k] for k in keys(d.files)}
