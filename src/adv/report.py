"""`adv report <topic>`: the charts and numbers behind the README, written to docs/."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from adv import data, net, plots, site_data, torchnet


def _device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _accuracy(p, X, y, batch=1000):
    m = torchnet.from_numpy(p).to(_device())
    with torch.no_grad():
        pred = np.concatenate([m(torch.tensor(X[i:i + batch], device=_device())).argmax(1)
                               .cpu().numpy() for i in range(0, len(X), batch)])
    return float((pred == y).mean())


def _numpy_vs_torch(p, X, y) -> dict:
    """NumPy forward on trained weights vs PyTorch (float32), and gradients in float64."""
    ours = np.concatenate([net.forward(p, X[i:i + 100]) for i in range(0, len(X), 100)])
    theirs = torchnet.from_numpy(p)(torch.tensor(X)).detach().numpy()
    p64 = {k: v.astype(np.float64) for k, v in p.items()}
    x64, y8 = X[:8].astype(np.float64), y[:8]
    _, g, dx = net.loss_grads(p64, x64, y8)
    m = torchnet.from_numpy(p64)
    tx = torch.tensor(x64, requires_grad=True)
    F.cross_entropy(m(tx), torch.tensor(y8)).backward()
    tg = torchnet.grads_to_numpy(m)
    diff = max([float(np.abs(g[k] - tg[k]).max()) for k in net.KEYS]
               + [float(np.abs(dx - tx.grad.numpy()).max())])
    return {"test_photos": len(X), "max_logit_diff_float32": float(np.abs(ours - theirs).max()),
            "same_predictions": int((ours.argmax(1) == theirs.argmax(1)).sum()),
            "max_grad_diff_float64": diff}


def _curves_chart(histories, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (seed, h) in enumerate(histories.items()):
        ep = [r["epoch"] for r in h]
        acc = [r["val_acc"] for r in h]
        # a legend, not line-end labels: the seeds end within half a point of each other
        ax.plot(ep, acc, color=plots.SERIES[i], lw=2, label=f"seed {seed}: {acc[-1]:.1%}")
    ax.legend(loc="lower right", frameon=False, title="final validation accuracy",
              title_fontsize=9, fontsize=9)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy on the 5,000 validation photos")
    ax.set_title("Training the network, three seeds")
    ax.set_xlim(0, max(len(h) for h in histories.values()) + 0.5)
    plots.save(fig, fig_dir, "t1_curves", animate)


def _examples_chart(p, X, y, fig_dir) -> None:
    import matplotlib.pyplot as plt

    prob = net.predict_proba(p, X[:20])
    fig, axes = plt.subplots(4, 5, figsize=(9, 8.2))
    for i, ax in enumerate(axes.flat):
        ax.imshow(X[i].transpose(1, 2, 0), interpolation="nearest")
        k = int(prob[i].argmax())
        ok = k == y[i]
        ax.set_title(f"{data.CLASSES[k]} {prob[i, k]:.0%}", fontsize=9,
                     color=plots.TEXT if ok else plots.SERIES[7])
        ax.set_xlabel(f"true: {data.CLASSES[y[i]]}", fontsize=8, color=plots.TEXT_2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle("The network's guess on the first 20 test photos (seed 0; red = wrong)",
                 x=0.02, ha="left", fontsize=12, fontweight="semibold", color=plots.TEXT)
    fig.tight_layout(h_pad=1.2)
    plots.save(fig, fig_dir, "t1_examples", animate=False)  # photos: nothing to grow


def topic1(out: Path = Path("docs"), animate: bool = True, seeds=(0, 1, 2),
           models: Path = Path("models")) -> dict:
    plots.style()
    fig_dir, data_dir = out / "img", out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X, y = data.load(False)
    params = {s: torchnet.load_npz(models / f"normal_s{s}.npz") for s in seeds}
    meta = {s: json.loads((models / f"normal_s{s}.json").read_text()) for s in seeds}
    acc = [_accuracy(params[s], X, y) for s in seeds]
    first = seeds[0]
    result = {
        "params": int(sum(v.size for v in params[first].values())),
        "clean_acc": {"mean": float(np.mean(acc)), "min": min(acc), "max": max(acc),
                      "per_seed": acc},
        "val_acc_final": [meta[s]["history"][-1]["val_acc"] for s in seeds],
        "epochs": meta[first]["epochs"],
        "seconds_per_epoch": float(np.median([r["seconds"] for s in seeds
                                              for r in meta[s]["history"]])),
        "numpy_vs_torch": _numpy_vs_torch(params[first], X[:1000], y[:1000]),
    }
    _curves_chart({s: meta[s]["history"] for s in seeds}, fig_dir, animate)
    _examples_chart(params[first], X, y, fig_dir)
    (data_dir / "t1.json").write_text(json.dumps(result, indent=1))
    (data_dir / "lab_photos.json").write_text(json.dumps(site_data.lab_photos(X, y)))
    return result


EPS = tuple(e / 255 for e in (0, 1, 2, 4, 8, 16))  # fixed in advance; headline 8/255
EPS_HEAD = 8 / 255


def _batched(fn, X, y, batch=1000):
    dev = _device()
    out = [fn(torch.tensor(X[i:i + batch], device=dev), torch.tensor(y[i:i + batch], device=dev))
           for i in range(0, len(X), batch)]
    return torch.cat(out).cpu().numpy() if isinstance(out[0], torch.Tensor) else out


def _fgsm_all(p, X, y, eps):
    from adv import tattacks

    m = torchnet.from_numpy(p).to(_device())
    return _batched(lambda xb, yb: tattacks.fgsm(m, xb, yb, eps), X, y)


def _predict_all(p, X, batch=1000):
    m = torchnet.from_numpy(p).to(_device())
    with torch.no_grad():
        return np.concatenate([torch.softmax(m(torch.tensor(X[i:i + batch], device=_device())), 1)
                               .cpu().numpy() for i in range(0, len(X), batch)])


def _art_match(p, X, y) -> dict:
    from art.attacks.evasion import FastGradientMethod
    from art.estimators.classification import PyTorchClassifier

    from adv import tattacks

    m = torchnet.from_numpy(p)
    clf = PyTorchClassifier(m, torch.nn.CrossEntropyLoss(), (3, 32, 32), 10,
                            clip_values=(0.0, 1.0), device_type="cpu")
    theirs = FastGradientMethod(clf, eps=EPS_HEAD, batch_size=100).generate(X, y=np.eye(10)[y])
    ours = tattacks.fgsm(m, torch.tensor(X), torch.tensor(y), EPS_HEAD).numpy()
    bad = np.abs(ours - theirs) > 1e-6
    xg = torch.tensor(X).requires_grad_(True)
    (g,) = torch.autograd.grad(F.cross_entropy(m(xg), torch.tensor(y), reduction="sum"), xg)
    g = np.abs(g.numpy())
    # where the two disagree, the gradient is float32 round-off: its sign is a coin toss
    return {"photos": len(X), "identical": int((~bad.reshape(len(X), -1).any(1)).sum()),
            "differing_pixels": int(bad.sum()), "pixels": int(bad.size),
            "max_abs_grad_where_differ": float(g[bad].max()) if bad.any() else 0.0,
            "median_abs_grad": float(np.median(g))}


def _linear_view(p, X, y) -> dict:
    """Mean loss increase per photo vs the first-order prediction eps * ||grad||_1."""
    from adv import tattacks

    m = torchnet.from_numpy(p)
    xt, yt = torch.tensor(X), torch.tensor(y)
    xg = xt.clone().requires_grad_(True)
    loss0 = F.cross_entropy(m(xg), yt, reduction="none")
    (g,) = torch.autograd.grad(loss0.sum(), xg)  # per-photo gradients
    l1 = g.abs().flatten(1).sum(1).detach().numpy()
    actual, predicted = [], []
    for eps in EPS[1:]:
        xa = tattacks.fgsm(m, xt, yt, eps)
        with torch.no_grad():
            la = F.cross_entropy(m(xa), yt, reduction="none").numpy()
        actual.append(float((la - loss0.detach().numpy()).mean()))
        predicted.append(float((eps * l1).mean()))
    return {"eps": list(EPS[1:]), "actual": actual, "predicted": predicted,
            "photos": len(X)}


def _eps_chart(result, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    e255 = [round(e * 255) for e in result["eps"]]
    for key, color, ls, label in (("fgsm", plots.SERIES[7], "-", "FGSM (along the gradient)"),
                                  ("random", plots.MUTED, "--", "random ±ε noise")):
        per = np.array(result[key]["per_seed"])
        for row in per:
            ax.plot(e255, row, color=color, lw=0.8, ls=ls, alpha=0.5)
        ax.plot(e255, per.mean(0), color=color, lw=2.2, ls=ls, marker="o", ms=4, label=label)
    ax.axvline(8, color=plots.TEXT_2, lw=0.8, ls=":")
    ax.text(8.2, 0.9, "8/255: the standard budget", fontsize=8.5, color=plots.TEXT_2)
    ax.set_xticks(e255)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("noise size ε, in 255ths (largest change to any pixel)")
    ax.set_ylabel("accuracy on the 10,000 test photos")
    ax.legend(loc="lower left", bbox_to_anchor=(0.45, 0.18), frameon=False, fontsize=9)
    ax.set_title("One gradient step wrecks the network; random noise does not")
    plots.save(fig, fig_dir, "t2_eps", animate)


def _fgsm_examples_chart(p, X, y, fig_dir) -> None:
    import matplotlib.pyplot as plt

    from adv import attacks

    n = 6
    xa = attacks.fgsm(p, X[:n], y[:n], EPS_HEAD)
    pb, pa = net.predict_proba(p, X[:n]), net.predict_proba(p, xa)
    fig, axes = plt.subplots(3, n, figsize=(11, 6.4))
    for j in range(n):
        noise = 0.5 + 16 * (xa[j] - X[j])  # grey = no change; 16x so it shows
        for r, (img, prob) in enumerate(((X[j], pb[j]), (noise, None), (xa[j], pa[j]))):
            ax = axes[r, j]
            ax.imshow(np.clip(img, 0, 1).transpose(1, 2, 0), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if prob is not None:
                k = int(prob.argmax())
                ax.set_title(f"{data.CLASSES[k]} {prob[k]:.0%}", fontsize=9,
                             color=plots.TEXT if k == y[j] else plots.SERIES[7])
    for r, label in enumerate(("original", "noise ×16", "attacked")):
        axes[r, 0].set_ylabel(label, fontsize=10, color=plots.TEXT_2)
    fig.suptitle("The first six test photos before and after FGSM at 8/255 (seed 0; red = wrong)",
                 x=0.02, ha="left", fontsize=12, fontweight="semibold", color=plots.TEXT)
    fig.tight_layout()
    plots.save(fig, fig_dir, "t2_examples", animate=False)


def _linear_chart(lin, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    e255 = [round(e * 255) for e in lin["eps"]]
    ax.plot(e255, lin["predicted"], color=plots.SERIES[0], marker="o", ms=4,
            label="predicted by the straight-line view: ε · ‖gradient‖₁")
    ax.plot(e255, lin["actual"], color=plots.SERIES[7], marker="o", ms=4,
            label="actual increase")
    ax.set_xticks(e255)
    ax.set_xlabel("noise size ε, in 255ths")
    ax.set_ylabel(f"mean loss increase per photo\n({lin['photos']:,} test photos, seed 0)")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title("Loss rises faster than the straight line, then levels off")
    plots.save(fig, fig_dir, "t2_linear", animate)


def topic2(out: Path = Path("docs"), animate: bool = True, seeds=(0, 1, 2),
           models: Path = Path("models"), n_test=None, n_art=500, n_linear=1000) -> dict:
    from adv import attacks

    plots.style()
    fig_dir, data_dir = out / "img", out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X, y = data.load(False)
    if n_test:
        X, y = X[:n_test], y[:n_test]
    params = {s: torchnet.load_npz(models / f"normal_s{s}.npz") for s in seeds}
    fg, rd = [], []
    head = {}
    for s in seeds:
        p = params[s]
        rng = np.random.default_rng(s)
        clean = _predict_all(p, X).argmax(1)
        fg_row, rd_row = [], []
        for eps in EPS:
            xa = _fgsm_all(p, X, y, eps)
            prob = _predict_all(p, xa)
            fg_row.append(float((prob.argmax(1) == y).mean()))
            rd_row.append(float((_predict_all(p, attacks.random_sign(X, eps, rng)).argmax(1)
                                 == y).mean()))
            if eps == EPS_HEAD:
                right = clean == y
                flipped = right & (prob.argmax(1) != y)
                head[s] = {"flipped_of_right": float(flipped.sum() / right.sum()),
                           "wrong_confidence": float(prob[flipped].max(1).mean()),
                           "linf_255": float(np.abs(xa - X).max() * 255),
                           "mean_abs_255": float(np.abs(xa - X).mean() * 255)}
        fg.append(fg_row)
        rd.append(rd_row)
    i8 = EPS.index(EPS_HEAD)
    first = seeds[0]
    result = {
        "eps": list(EPS), "test_photos": len(X),
        "fgsm": {"per_seed": fg, "mean": np.mean(fg, 0).tolist()},
        "random": {"per_seed": rd, "mean": np.mean(rd, 0).tolist()},
        "at_8": {"fgsm_acc": _stats([r[i8] for r in fg]),
                 "random_acc": _stats([r[i8] for r in rd]),
                 "clean_acc": _stats([r[0] for r in fg]),
                 "per_seed": head},
        "art_match": _art_match(params[first], X[:n_art], y[:n_art]),
        "linear": _linear_view(params[first], X[:n_linear], y[:n_linear]),
    }
    _eps_chart(result, fig_dir, animate)
    _fgsm_examples_chart(params[first], X, y, fig_dir)
    _linear_chart(result["linear"], fig_dir, animate)
    (data_dir / "t2.json").write_text(json.dumps(result, indent=1))
    return result


def _stats(v) -> dict:
    return {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))}
