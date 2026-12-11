"""Train the network on CIFAR-10 in PyTorch (MPS on the Mac, CPU elsewhere).

All photos live on the device; crop-and-flip augmentation runs there as tensor ops, so the GPU
never waits for a data loader. A checkpoint is written after every epoch (atomic), and a run that
was stopped resumes from it with the same result as an uninterrupted run.
"""

import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from adv import data, tattacks, torchnet

# normal = the CNN; mlp = the dense network (transfer); pgd = the CNN trained on PGD photos
KINDS = ("normal", "mlp", "pgd")
ADV = {"eps": 8 / 255, "alpha": 2 / 255, "steps": 10}  # PGD for training, fixed in advance
N_VAL_ROBUST = 1000  # validation photos attacked after every epoch of a pgd run


def _augment(x, gen):
    """Random crop (zero padding 4) and horizontal flip, per photo, from a seeded generator."""
    B = len(x)
    off = torch.randint(0, 9, (B, 2), generator=gen).to(x.device)
    flip = (torch.rand(B, generator=gen) < 0.5).to(x.device)
    xp = F.pad(x, (4, 4, 4, 4))
    ar = torch.arange(32, device=x.device)
    rows = (off[:, 0, None] + ar)[:, None, :, None].expand(B, 3, 32, 32)
    cols = (off[:, 1, None] + ar)[:, None, None, :].expand(B, 3, 32, 32)
    out = xp[torch.arange(B, device=x.device)[:, None, None, None],
             torch.arange(3, device=x.device)[None, :, None, None], rows, cols]
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def _accuracy(model, X, y, batch=1000):
    with torch.no_grad():
        hits = sum((model(X[i:i + batch]).argmax(1) == y[i:i + batch]).sum()
                   for i in range(0, len(X), batch))
    return float(hits) / len(X)


def _pgd(model, x, y, gen):
    """PGD with the training settings, random start drawn on the CPU from `gen`."""
    d0 = ((torch.rand(x.shape, generator=gen) * 2 - 1) * ADV["eps"]).to(x.device, x.dtype)
    return tattacks.pgd(model, x, y, ADV["eps"], ADV["alpha"], ADV["steps"], delta0=d0)


def _step(model, opt, xb, yb, kind, gen):
    """One training step. pgd: replace the batch by its PGD-attacked version and train on that
    only (Madry et al. 2018)."""
    if kind == "pgd":
        xb = _pgd(model, xb, yb, gen)
    loss = F.cross_entropy(model(xb), yb)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss


def _robust_accuracy(model, X, y, batch=500):
    """PGD accuracy with a fixed start (its own generator), so every epoch is scored alike."""
    gen = torch.Generator().manual_seed(12345)
    hits = 0
    for i in range(0, len(X), batch):
        xa = _pgd(model, X[i:i + batch], y[i:i + batch], gen)
        with torch.no_grad():
            hits += int((model(xa).argmax(1) == y[i:i + batch]).sum())
    return hits / len(X)


def _save(obj, path: Path):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(kind="normal", seed=0, epochs=30, device="mps", limit=None, out=Path("runs"),
          models=Path("models"), lr=0.05, batch=128, stop_after=None) -> dict:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    out, models = Path(out), Path(models)
    out.mkdir(parents=True, exist_ok=True)
    X, y = data.load(True)
    tr, va = data.split()
    if limit:
        tr, va = tr[:limit], va[:limit]
    dev = torch.device(device)
    Xtr, ytr = torch.tensor(X[tr], device=dev), torch.tensor(y[tr], device=dev)
    Xva, yva = torch.tensor(X[va], device=dev), torch.tensor(y[va], device=dev)
    torch.manual_seed(seed)
    model = (torchnet.MLP() if kind == "mlp" else torchnet.Net()).to(dev)
    opt = torchnet.sgd(model, lr)
    steps = math.ceil(len(tr) / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(  # cosine from lr to 0 over every step
        opt, lambda t: 0.5 * (1 + math.cos(math.pi * t / (epochs * steps))))
    gen = torch.Generator().manual_seed(seed)
    ckpt = out / f"{kind}_s{seed}.pt"
    start, history = 0, []
    config = {"limit": limit, "epochs": epochs, "lr": lr, "batch": batch}
    if kind == "pgd":
        config["adv"] = ADV
    if ckpt.exists():
        s = torch.load(ckpt, map_location=dev, weights_only=True)
        if s.get("config") != config:  # resuming another run would mix two schedules
            raise ValueError(f"{ckpt} was made with different settings {s.get('config')}, "
                             f"not {config}; delete it to start again")
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        gen.set_state(s["gen"])
        start, history = s["epoch"], s["history"]
    for epoch in range(start, epochs):
        t0 = time.time()
        perm = torch.randperm(len(tr), generator=gen).to(dev)
        total = torch.zeros((), device=dev)
        for i in range(steps):
            idx = perm[i * batch:(i + 1) * batch]
            loss = _step(model, opt, _augment(Xtr[idx], gen), ytr[idx], kind, gen)
            sched.step()
            total += loss.detach() * len(idx)
        seconds = round(time.time() - t0, 2)  # training only, not the validation below
        history.append({"epoch": epoch + 1, "train_loss": float(total) / len(tr),
                        "val_acc": _accuracy(model, Xva, yva), "seconds": seconds})
        if kind == "pgd":
            history[-1]["val_robust"] = _robust_accuracy(
                model, Xva[:N_VAL_ROBUST], yva[:N_VAL_ROBUST])
        _save({"model": model.state_dict(), "opt": opt.state_dict(),
               "sched": sched.state_dict(), "gen": gen.get_state(), "epoch": epoch + 1,
               "history": history, "config": config}, ckpt)
        print(f"{kind} s{seed} epoch {epoch + 1}/{epochs} {history[-1]}", flush=True)
        if stop_after is not None and epoch + 1 >= stop_after:
            return {"history": history, "path": None}
    path = models / f"{kind}_s{seed}.npz"
    torchnet.save_npz(model, path)
    meta = {"kind": kind, "seed": seed, "epochs": epochs, "lr": lr, "batch": batch,
            "device": device, "limit": limit, "history": history,
            **({"adv": ADV} if kind == "pgd" else {})}
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(path.with_suffix(".json"))
    return {"history": history, "path": path}
