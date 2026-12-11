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


PGD_STEPS = 20  # fixed in advance; step size alpha = eps / 4 (8/255 -> 2/255)
STEP_SWEEP = (1, 2, 5, 10, 20, 50, 100)


def _targets(y, seed):
    """A random class other than the true one for every photo, fixed by the seed."""
    return (y + 1 + np.random.default_rng(seed).integers(9, size=len(y))) % 10


def _pgd_all(p, X, y, eps, steps, alpha, seed, target=None, batch=1000):
    """PGD on the GPU in batches; the random start for every batch is drawn on the CPU from a
    generator seeded by (seed, batch), so the same seed gives the same start for any step count."""
    from adv import tattacks

    dev = _device()
    m = torchnet.from_numpy(p).to(dev)
    out = []
    for b, i in enumerate(range(0, len(X), batch)):
        xb = torch.tensor(X[i:i + batch])
        g = torch.Generator().manual_seed(seed * 1000 + b)
        d0 = (torch.rand(xb.shape, generator=g) * 2 - 1) * eps
        t = None if target is None else torch.tensor(target[i:i + batch], device=dev)
        out.append(tattacks.pgd(m, xb.to(dev), torch.tensor(y[i:i + batch], device=dev), eps,
                                alpha, steps, delta0=d0.to(dev), target=t).cpu())
    return torch.cat(out).numpy()


def _pgd_art_match(p, X, y) -> dict:
    from art.attacks.evasion import ProjectedGradientDescent
    from art.estimators.classification import PyTorchClassifier

    from adv import tattacks

    m = torchnet.from_numpy(p)
    clf = PyTorchClassifier(m, torch.nn.CrossEntropyLoss(), (3, 32, 32), 10,
                            clip_values=(0.0, 1.0), device_type="cpu")
    res = {}
    for mode, target in (("untargeted", None), ("targeted", _targets(y, 0))):
        art = ProjectedGradientDescent(clf, eps=EPS_HEAD, eps_step=EPS_HEAD / 4,
                                       max_iter=PGD_STEPS, num_random_init=0,
                                       targeted=target is not None, batch_size=100, verbose=False)
        theirs = art.generate(X, y=np.eye(10)[y if target is None else target])
        ours = tattacks.pgd(m, torch.tensor(X), torch.tensor(y), EPS_HEAD, EPS_HEAD / 4, PGD_STEPS,
                            target=None if target is None else torch.tensor(target)).numpy()
        diff = np.abs(ours - theirs).reshape(len(X), -1).max(1)
        g_ours, g_art = _predict_all(p, ours).argmax(1), _predict_all(p, theirs).argmax(1)
        aim = y if target is None else target  # untargeted hit: guess != y; targeted: == target
        hit_o, hit_a = (g_ours != aim, g_art != aim) if target is None else (g_ours == aim,
                                                                            g_art == aim)
        res[mode] = {"photos": len(X), "identical": int((diff < 1e-6).sum()),
                     "same_guess": int((g_ours == g_art).sum()),
                     "ours_hit": int(hit_o.sum()), "art_hit": int(hit_a.sum())}
    return res


def _pgd_eps_chart(result, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    e255 = [round(e * 255) for e in result["eps"]]
    for key, color, ls, label in (("random", plots.MUTED, "--", "random ±ε noise"),
                                  ("fgsm", plots.SERIES[1], "-", "FGSM (one step)"),
                                  ("pgd", plots.SERIES[7], "-", f"PGD ({PGD_STEPS} steps)")):
        per = np.array(result[key]["per_seed"])
        for row in per:
            ax.plot(e255, row, color=color, lw=0.8, ls=ls, alpha=0.5)
        ax.plot(e255, per.mean(0), color=color, lw=2.2, ls=ls, marker="o", ms=4, label=label)
    ax.set_xticks(e255)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("noise size ε, in 255ths (largest change to any pixel)")
    ax.set_ylabel("accuracy on the 10,000 test photos")
    ax.legend(loc="lower left", bbox_to_anchor=(0.45, 0.25), frameon=False, fontsize=9)
    ax.set_title("Many small steps find what one step misses")
    plots.save(fig, fig_dir, "t3_eps", animate)


def _steps_chart(result, fig_dir) -> None:
    import matplotlib.pyplot as plt

    s = result["steps"]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    per = np.array(s["per_seed"])
    for row in per:
        ax.plot(s["steps"], row, color=plots.SERIES[7], lw=0.8, alpha=0.5)
    ax.plot(s["steps"], per.mean(0), color=plots.SERIES[7], lw=2.2, marker="o", ms=4)
    ax.set_xscale("log")
    ax.set_xticks(s["steps"], [str(k) for k in s["steps"]])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1%}")
    ax.set_xlabel("PGD steps (ε = 8/255, step 2/255, same random start)")
    ax.set_ylabel("accuracy on the 10,000 test photos")
    ax.set_title("More steps never help the network")
    plots.save(fig, fig_dir, "t3_steps", animate=False)


def _targeted_chart(p, X, y, fig_dir) -> list:
    """One photo pushed towards every other class at 8/255."""
    import matplotlib.pyplot as plt

    from adv import attacks

    i = 0
    x = np.repeat(X[i:i + 1], 10, axis=0)
    t = np.arange(10)
    xa = attacks.pgd(p, x, np.full(10, y[i]), EPS_HEAD, EPS_HEAD / 4, PGD_STEPS, target=t)
    prob = net.predict_proba(p, xa)
    fig, axes = plt.subplots(2, 5, figsize=(11, 5.8))
    rows = []
    for k, ax in enumerate(axes.ravel()):
        img = X[i] if k == y[i] else xa[k]
        pr = net.predict_proba(p, X[i:i + 1])[0] if k == y[i] else prob[k]
        g = int(pr.argmax())
        ax.imshow(np.clip(img, 0, 1).transpose(1, 2, 0), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        head = "original" if k == y[i] else f"aim: {data.CLASSES[k]}"
        ax.set_title(f"{head}\nsays {data.CLASSES[g]} {pr[g]:.0%}", fontsize=9,
                     color=plots.TEXT if k == y[i] or g == k else plots.SERIES[7])
        if k != y[i]:
            rows.append({"target": data.CLASSES[k], "guess": data.CLASSES[g],
                         "prob": float(pr[g])})
    fig.suptitle(f"Test photo #{i} ({data.CLASSES[y[i]]}), pushed towards each other class with "
                 "targeted PGD at 8/255 (seed 0)", x=0.02, ha="left", fontsize=12,
                 fontweight="semibold", color=plots.TEXT)
    fig.tight_layout()
    fig.subplots_adjust(top=0.86, hspace=0.3)
    plots.save(fig, fig_dir, "t3_targeted", animate=False)
    return rows


def _sanity(pg, fg, sw) -> dict:
    """Checks fixed in the plan (Carlini et al. 2019): PGD <= FGSM everywhere; accuracy at the
    largest eps <= 1%; more steps never raise accuracy by more than 0.1 point."""
    s = {"pgd_le_fgsm_every_eps_and_seed": bool(np.all(np.array(pg) <= np.array(fg))),
         "acc_at_16_max": float(max(r[-1] for r in pg)),
         "steps_largest_rise": float(np.max(np.diff(sw, axis=1))) if sw.shape[1] > 1 else 0.0}
    s["acc_at_16_ok"] = s["acc_at_16_max"] <= 0.01
    s["steps_never_help_ok"] = s["steps_largest_rise"] <= 0.001
    s["all_passed"] = (s["pgd_le_fgsm_every_eps_and_seed"] and s["acc_at_16_ok"]
                       and s["steps_never_help_ok"])
    return s


def topic3(out: Path = Path("docs"), animate: bool = True, seeds=(0, 1, 2),
           models: Path = Path("models"), n_test=None, n_art=500, steps_sweep=STEP_SWEEP) -> dict:
    from adv import attacks

    plots.style()
    fig_dir, data_dir = out / "img", out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X, y = data.load(False)
    if n_test:
        X, y = X[:n_test], y[:n_test]
    params = {s: torchnet.load_npz(models / f"normal_s{s}.npz") for s in seeds}
    acc = lambda p, xa: float((_predict_all(p, xa).argmax(1) == y).mean())  # noqa: E731
    fg, pg, rd, ts, sw = [], [], [], [], []
    for s in seeds:
        p, rng, tgt = params[s], np.random.default_rng(s), _targets(y, s)
        fg.append([acc(p, _fgsm_all(p, X, y, e)) for e in EPS])
        rd.append([acc(p, attacks.random_sign(X, e, rng)) for e in EPS])
        pg.append([acc(p, _pgd_all(p, X, y, e, PGD_STEPS, e / 4, s)) for e in EPS])
        ts.append([float((_predict_all(p, _pgd_all(p, X, y, e, PGD_STEPS, e / 4, s, tgt))
                          .argmax(1) == tgt).mean()) for e in EPS])
        sw.append([acc(p, _pgd_all(p, X, y, EPS_HEAD, k, EPS_HEAD / 4, s)) for k in steps_sweep])
    pack = lambda v: {"per_seed": v, "mean": np.mean(v, 0).tolist()}  # noqa: E731
    i8 = EPS.index(EPS_HEAD)
    sw_a = np.array(sw)
    result = {
        "eps": list(EPS), "test_photos": len(X), "steps_used": PGD_STEPS, "alpha": "eps/4",
        "fgsm": pack(fg), "pgd": pack(pg), "random": pack(rd), "targeted_success": pack(ts),
        "steps": {"steps": list(steps_sweep), **pack(sw)},
        "at_8": {"pgd_acc": _stats([r[i8] for r in pg]), "fgsm_acc": _stats([r[i8] for r in fg]),
                 "targeted_success": _stats([r[i8] for r in ts])},
        "sanity": _sanity(pg, fg, sw_a),
        "art_match": _pgd_art_match(params[seeds[0]], X[:n_art], y[:n_art]),
    }
    result["targeted_example"] = _targeted_chart(params[seeds[0]], X, y, fig_dir)
    _pgd_eps_chart(result, fig_dir, animate)
    _steps_chart(result, fig_dir)
    (data_dir / "t3.json").write_text(json.dumps(result, indent=1))
    return result


NETS = (("CNN", "normal", 0), ("CNN", "normal", 1), ("CNN", "normal", 2),
        ("MLP", "mlp", 0), ("MLP", "mlp", 1), ("MLP", "mlp", 2))
N_WHY = 1000  # photos for the gradient-agreement measure, fixed in advance


def _groups(mat) -> dict:
    """Mean and range of a 6 x 6 source-by-target table over the pair groups of the plan."""
    m = np.array(mat)
    arch = [a for a, _, _ in NETS]
    pick = {"cnn_self": [], "mlp_self": [], "cnn_to_cnn": [], "mlp_to_mlp": [],
            "cnn_to_mlp": [], "mlp_to_cnn": []}
    for i, a in enumerate(arch):
        for j, b in enumerate(arch):
            key = f"{a.lower()}_self" if i == j else f"{a.lower()}_to_{b.lower()}"
            pick[key].append(float(m[i, j]))
    return {k: _stats(v) for k, v in pick.items() if v}


def _input_grads(p, X, y) -> np.ndarray:
    m = torchnet.from_numpy(p)
    xg = torch.tensor(X).requires_grad_(True)
    (g,) = torch.autograd.grad(F.cross_entropy(m(xg), torch.tensor(y), reduction="sum"), xg)
    return g.flatten(1).numpy()


def _agreement(G) -> tuple:
    """Share of pixel-gradient signs that agree, and the mean cosine, for every pair of networks."""
    n = len(G)
    sign = np.zeros((n, n))
    cos = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            a, b = G[i], G[j]
            both = (a != 0) & (b != 0)
            sign[i, j] = float((np.sign(a) == np.sign(b))[both].mean())
            na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
            cos[i, j] = float(np.mean((a * b).sum(1) / (na * nb + 1e-30)))
    return sign.tolist(), cos.tolist()


def _matrix_chart(result, fig_dir) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    names = result["nets"]
    cmap = LinearSegmentedColormap.from_list("acc", [plots.SERIES[7], "#f4efe6", plots.SERIES[0]])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    for ax, key, title in ((axes[0], "fgsm", "FGSM"), (axes[1], "pgd", "PGD, 20 steps")):
        m = np.array(result[key])
        ax.imshow(m, cmap=cmap, vmin=0, vmax=0.85)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{100 * m[i, j]:.0f}", ha="center", va="center", fontsize=9,
                        color=plots.TEXT)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(names)), names, fontsize=8.5)
        ax.axhline(2.5, color=plots.SURFACE, lw=3)
        ax.axvline(2.5, color=plots.SURFACE, lw=3)
        ax.grid(False)
        ax.set_xlabel("attacked network (target)")
        ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("network the noise was built on (source)")
    fig.suptitle("Accuracy (%) of each network on noise built on another, ε = 8/255, "
                 "10,000 test photos", x=0.02, ha="left", fontsize=12, fontweight="semibold",
                 color=plots.TEXT)
    fig.tight_layout()
    plots.save(fig, fig_dir, "t4_matrix", animate=False)


def _transfer_eps_chart(result, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    s = result["eps_sweep"]
    e255 = [round(e * 255) for e in s["eps"]]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for key, color, label in (("white_box", plots.SERIES[7], "on CNN s0 itself (white-box)"),
                              ("to_cnn", plots.SERIES[1], "on CNN s1 (other seed)"),
                              ("to_mlp", plots.SERIES[0], "on MLP s0 (other architecture)")):
        for att, ls in (("pgd", "-"), ("fgsm", "--")):
            ax.plot(e255, s[key][att], color=color, ls=ls, lw=2, marker="o", ms=3.5,
                    label=f"{att.upper()} {label}")
    ax.set_xticks(e255)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("noise size ε, in 255ths; noise always built on CNN s0")
    ax.set_ylabel("accuracy on the 10,000 test photos")
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, ncol=2)
    ax.set_title("Noise built on one CNN fools another CNN, not the dense network")
    plots.save(fig, fig_dir, "t4_eps", animate)


def _why_chart(result, fig_dir) -> None:
    import matplotlib.pyplot as plt

    arch = [a for a, _, _ in NETS]
    sign, harm = np.array(result["why"]["sign_agreement"]), np.array(result["beyond_random"]["pgd"])
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    colors = {"cnn_to_cnn": plots.SERIES[1], "mlp_to_mlp": plots.SERIES[2],
              "cnn_to_mlp": plots.SERIES[0], "mlp_to_cnn": plots.SERIES[6]}
    for key, color in colors.items():
        pts = [(sign[i, j], 100 * harm[i, j]) for i, a in enumerate(arch)
               for j, b in enumerate(arch)
               if i != j and f"{a.lower()}_to_{b.lower()}" == key]
        ax.scatter(*zip(*pts, strict=True), color=color, s=36,
                   label=key.replace("_to_", " → ").upper())
    ax.axvline(0.5, color=plots.MUTED, lw=0.8, ls=":")
    ax.text(0.503, 0.5, "50%: signs agree\nby chance", fontsize=8.5, color=plots.MUTED,
            transform=ax.get_xaxis_transform(), va="top")
    ax.axhline(0, color=plots.MUTED, lw=0.8)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel(f"pixel-gradient signs that agree between the two networks ({N_WHY:,} photos)")
    ax.set_ylabel("accuracy points lost beyond\nrandom noise of the same size")
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0.3, 0.5))
    ax.set_title("Where gradients barely agree, the noise barely transfers")
    plots.save(fig, fig_dir, "t4_why", animate=False)


def topic4(out: Path = Path("docs"), animate: bool = True, models: Path = Path("models"),
           n_test=None, n_why=N_WHY) -> dict:
    from adv import attacks

    plots.style()
    fig_dir, data_dir = out / "img", out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X, y = data.load(False)
    if n_test:
        X, y = X[:n_test], y[:n_test]
    names = [f"{a} s{s}" for a, _, s in NETS]
    params = [torchnet.load_npz(models / f"{k}_s{s}.npz") for _, k, s in NETS]
    tgt = _targets(y, 0)
    guess = lambda p, xa: _predict_all(p, xa).argmax(1)  # noqa: E731
    clean = [float((guess(p, X) == y).mean()) for p in params]
    g_rand = [guess(p, attacks.random_sign(X, EPS_HEAD, np.random.default_rng(0))) for p in params]
    rand = [float((g == y).mean()) for g in g_rand]
    # chance baseline for targeted success: how often random noise alone lands on the target class
    chance = [float((g == tgt).mean()) for g in g_rand]
    fg, pg, ts = [], [], []
    for (_, _, s), src in zip(NETS, params, strict=True):
        xf = _fgsm_all(src, X, y, EPS_HEAD)
        xp = _pgd_all(src, X, y, EPS_HEAD, PGD_STEPS, EPS_HEAD / 4, s)
        xt = _pgd_all(src, X, y, EPS_HEAD, PGD_STEPS, EPS_HEAD / 4, s, tgt)
        fg.append([float((guess(p, xf) == y).mean()) for p in params])
        pg.append([float((guess(p, xp) == y).mean()) for p in params])
        ts.append([float((guess(p, xt) == tgt).mean()) for p in params])
    src = params[0]  # CNN s0 -> itself, CNN s1 and MLP s0
    pairs = (("white_box", src), ("to_cnn", params[1]), ("to_mlp", params[3]))
    sweep = {"eps": list(EPS), **{k: {"fgsm": [], "pgd": []} for k, _ in pairs}}
    for e in EPS:
        xf, xp = _fgsm_all(src, X, y, e), _pgd_all(src, X, y, e, PGD_STEPS, e / 4, 0)
        for key, p in pairs:
            sweep[key]["fgsm"].append(float((guess(p, xf) == y).mean()))
            sweep[key]["pgd"].append(float((guess(p, xp) == y).mean()))
    sign, cos = _agreement([_input_grads(p, X[:n_why], y[:n_why]) for p in params])
    # paired control: accuracy under random +-eps noise minus accuracy under the attack, per target
    beyond = {k: [[rand[j] - m[i][j] for j in range(len(NETS))] for i in range(len(NETS))]
              for k, m in (("fgsm", fg), ("pgd", pg))}
    result = {
        "nets": names, "test_photos": len(X), "eps": EPS_HEAD, "clean": clean,
        "random": rand, "targeted_chance": chance, "fgsm": fg, "pgd": pg,
        "targeted_success": ts, "beyond_random": beyond,
        "by_arch": {a.lower(): {k: _stats([v[i] for i, n in enumerate(NETS) if n[0] == a])
                                for k, v in (("clean", clean), ("random", rand),
                                             ("targeted_chance", chance))}
                    for a in ("CNN", "MLP")},
        "groups": {"fgsm": _groups(fg), "pgd": _groups(pg), "targeted_success": _groups(ts),
                   "fgsm_beyond_random": _groups(beyond["fgsm"]),
                   "pgd_beyond_random": _groups(beyond["pgd"])},
        "eps_sweep": sweep,
        "why": {"photos": n_why, "sign_agreement": sign, "cosine": cos,
                "groups_sign": _groups(sign), "groups_cosine": _groups(cos)},
    }
    _matrix_chart(result, fig_dir)
    _transfer_eps_chart(result, fig_dir, animate)
    _why_chart(result, fig_dir)
    (data_dir / "t4.json").write_text(json.dumps(result, indent=1))
    return result


EPS_BIG = 64 / 255  # sanity: a noise this large must break any model


def _t5_eps_chart(result, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    e255 = [round(e * 255) for e in result["eps"]]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for kind, color, label in (("normal", plots.SERIES[7], "normal training"),
                               ("pgd", plots.SERIES[0], "adversarial training")):
        for att, ls in (("pgd", "-"), ("fgsm", "--")):
            per = np.array(result[kind][att]["per_seed"])
            for row in per:
                ax.plot(e255, row, color=color, lw=0.7, ls=ls, alpha=0.4)
            ax.plot(e255, per.mean(0), color=color, lw=2.2, ls=ls, marker="o", ms=4,
                    label=f"{label}, {att.upper()}")
    ax.axvline(8, color=plots.TEXT_2, lw=0.8, ls=":")
    ax.text(8.2, 0.92, "8/255: the budget it was trained for", fontsize=8.5, color=plots.TEXT_2)
    ax.set_xticks(e255)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("noise size ε, in 255ths (largest change to any pixel)")
    ax.set_ylabel("accuracy on the 10,000 test photos")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.86), frameon=False, fontsize=9)
    ax.set_title("Training on attacked photos buys robustness and costs clean accuracy")
    plots.save(fig, fig_dir, "t5_eps", animate)


def _t5_curves_chart(hist, fig_dir) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for kind, key, color, ls, label in (
            ("normal", "val_acc", plots.SERIES[7], "-", "normal training: clean"),
            ("pgd", "val_acc", plots.SERIES[0], "-", "adversarial training: clean"),
            ("pgd", "val_robust", plots.SERIES[0], "--",
             f"adversarial training: PGD-10 at 8/255 ({N_VAL_ROBUST_LABEL})")):
        for i, h in enumerate(hist[kind]):
            ax.plot([r["epoch"] for r in h], [r[key] for r in h], color=color, ls=ls, lw=1.6,
                    label=label if i == 0 else None)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title("Validation accuracy while training (3 seeds each)")
    plots.save(fig, fig_dir, "t5_curves", animate=False)


N_VAL_ROBUST_LABEL = "first 1,000 validation photos"


def _t5_grads_chart(normal, robust, X, y, fig_dir, n=6) -> None:
    """Pixel gradients of the true-label loss, each scaled to its own largest |value|:
    grey = 0, bright/dark = the direction that raises the loss."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, n, figsize=(11, 6.2))
    rows = (("photo", None), ("normal training", normal), ("adversarial training", robust))
    for r, (label, p) in enumerate(rows):
        imgs = X[:n] if p is None else _input_grads(p, X[:n], y[:n]).reshape(n, 3, 32, 32)
        for j in range(n):
            img = imgs[j] if p is None else 0.5 + 0.5 * imgs[j] / np.abs(imgs[j]).max()
            ax = axes[r, j]
            ax.imshow(np.clip(img, 0, 1).transpose(1, 2, 0), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if r == 0:
                ax.set_title(data.CLASSES[y[j]], fontsize=9)
        axes[r, 0].set_ylabel(label, fontsize=10, color=plots.TEXT_2)
    fig.suptitle("Which way each pixel would have to move to hurt the network (seed 0)",
                 x=0.02, ha="left", fontsize=12, fontweight="semibold", color=plots.TEXT)
    fig.tight_layout()
    plots.save(fig, fig_dir, "t5_grads", animate=False)


def _t5_summary(r) -> dict:
    """Comparisons quoted in the README, computed from the stored results."""
    p, f = np.array(r["pgd"]["pgd"]["per_seed"]), np.array(r["pgd"]["fgsm"]["per_seed"])
    return {"clean_cost_points": 100 * (r["normal"]["clean"]["mean"] - r["pgd"]["clean"]["mean"]),
            "time_ratio": r["pgd"]["seconds_per_epoch_median"]["mean"]
            / r["normal"]["seconds_per_epoch_median"]["mean"],
            "cells": int(p.size), "cells_pgd_above_fgsm": int((p > f).sum()),
            "largest_pgd_above_fgsm_points": float(100 * (p - f).max()),
            "largest_fgsm_above_pgd_points": float(100 * (f - p).max()),
            # photos PGD leaves right but FGSM fools, at 8/255: PGD-right minus right-under-both
            "fgsm_only_photos_8": [round((row[EPS.index(EPS_HEAD)] - both) * r["test_photos"])
                                   for row, both in zip(p, r["pgd"]["robust_8_per_photo"]
                                                        ["per_seed"], strict=True)]}


def topic5(out: Path = Path("docs"), animate: bool = True, seeds=(0, 1, 2),
           models: Path = Path("models"), n_test=None, n_art=500, steps_sweep=STEP_SWEEP) -> dict:
    plots.style()
    fig_dir, data_dir = out / "img", out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X, y = data.load(False)
    if n_test:
        X, y = X[:n_test], y[:n_test]
    acc = lambda p, xa: float((_predict_all(p, xa).argmax(1) == y).mean())  # noqa: E731
    result = {"eps": list(EPS), "test_photos": len(X), "steps_used": PGD_STEPS, "alpha": "eps/4"}
    params, hist = {}, {}
    for kind in ("normal", "pgd"):
        params[kind] = {s: torchnet.load_npz(models / f"{kind}_s{s}.npz") for s in seeds}
        hist[kind] = [json.loads((models / f"{kind}_s{s}.json").read_text())["history"]
                      for s in seeds]
        fg, pg, per_photo = [], [], []
        for s in seeds:
            p, frow, prow = params[kind][s], [], []
            for e in EPS:
                right_f = _predict_all(p, _fgsm_all(p, X, y, e)).argmax(1) == y
                right_p = _predict_all(p, _pgd_all(p, X, y, e, PGD_STEPS, e / 4, s)).argmax(1) == y
                frow.append(float(right_f.mean()))
                prow.append(float(right_p.mean()))
                if e == EPS_HEAD:  # right only if it survives every attack run
                    per_photo.append(float((right_f & right_p).mean()))
            fg.append(frow)
            pg.append(prow)
        i8 = EPS.index(EPS_HEAD)
        worst = [min(f[i8], p[i8]) for f, p in zip(fg, pg, strict=True)]
        secs = [float(np.median([r["seconds"] for r in h])) for h in hist[kind]]
        minutes = [sum(r["seconds"] for r in h) / 60 for h in hist[kind]]
        result[kind] = {"fgsm": {"per_seed": fg, "mean": np.mean(fg, 0).tolist()},
                        "pgd": {"per_seed": pg, "mean": np.mean(pg, 0).tolist()},
                        "clean": _stats([r[0] for r in pg]),
                        "robust_8_min_over_attacks": _stats(worst),
                        "robust_8_per_photo": {"per_seed": per_photo, **_stats(per_photo)},
                        "seconds_per_epoch_median": _stats(secs),
                        "train_minutes": {"per_seed": minutes, **_stats(minutes)}}
    rb = params["pgd"]
    sw = np.array([[acc(rb[s], _pgd_all(rb[s], X, y, EPS_HEAD, k, EPS_HEAD / 4, s))
                    for k in steps_sweep] for s in seeds])
    big = [acc(rb[s], _pgd_all(rb[s], X, y, EPS_BIG, PGD_STEPS, EPS_BIG / 4, s)) for s in seeds]
    pg_r = np.array(result["pgd"]["pgd"]["per_seed"])
    fg_r = np.array(result["pgd"]["fgsm"]["per_seed"])
    sanity = {"pgd_le_fgsm_every_eps_and_seed": bool(np.all(pg_r <= fg_r)),
              "steps_largest_rise": float(np.max(np.diff(sw, axis=1))) if sw.shape[1] > 1
              else 0.0,
              "acc_at_64_max": float(max(big))}
    sanity["steps_never_help_ok"] = sanity["steps_largest_rise"] <= 0.001
    sanity["acc_at_64_ok"] = sanity["acc_at_64_max"] <= 0.01
    sanity["all_passed"] = (sanity["pgd_le_fgsm_every_eps_and_seed"]
                            and sanity["steps_never_help_ok"] and sanity["acc_at_64_ok"])
    first = seeds[0]
    art = _pgd_art_match(rb[first], X[:n_art], y[:n_art])["untargeted"]
    ours_acc = 1 - art["ours_hit"] / art["photos"]
    art_acc = 1 - art["art_hit"] / art["photos"]
    result.update({
        "steps": {"steps": list(steps_sweep), "per_seed": sw.tolist(),
                  "mean": sw.mean(0).tolist()},
        "eps_64": {"per_seed": big},
        "sanity": sanity,
        "art_match": {**art, "ours_acc": ours_acc, "art_acc": art_acc,
                      "same_guess_ok": art["same_guess"] >= 0.99 * art["photos"],
                      "acc_within_1_point": abs(ours_acc - art_acc) <= 0.01},
        "val_final": {k: {"clean": _stats([h[-1]["val_acc"] for h in hist[k]])}
                      for k in ("normal", "pgd")},
    })
    result["val_final"]["pgd"]["robust"] = _stats([h[-1]["val_robust"] for h in hist["pgd"]])
    result["summary"] = _t5_summary(result)
    _t5_eps_chart(result, fig_dir, animate)
    _t5_curves_chart(hist, fig_dir)
    _t5_grads_chart(params["normal"][first], rb[first], X, y, fig_dir)
    (data_dir / "t5.json").write_text(json.dumps(result, indent=1))
    return result


def _autoattack(p, X, y, eps, device=None, attacks=None, batch=1000, seed=0) -> np.ndarray:
    """AutoAttack (fra31, standard version; or only `attacks` via the custom version).
    Returns, per photo, whether the network still gets it right after the attack."""
    from autoattack import AutoAttack

    dev = device or str(_device())
    m = torchnet.from_numpy(p).to(dev).float().eval()
    kw = {"version": "standard"} if attacks is None else {"version": "custom",
                                                          "attacks_to_run": attacks}
    aa = AutoAttack(m, norm="Linf", eps=eps, device=dev, seed=seed, verbose=False, **kw)
    xa = aa.run_standard_evaluation(torch.tensor(X, dtype=torch.float32),
                                    torch.tensor(y).long(), bs=batch)
    with torch.no_grad():
        pred = torch.cat([m(xa[i:i + batch].to(dev)).argmax(1).cpu()
                          for i in range(0, len(X), batch)]).numpy()
    return pred == y


AA_COMMIT = "a39220048b3c9f2cca9a4d3a54604793c68eca7e"  # pinned in pyproject.toml


def _class_subset(y, per_class) -> np.ndarray:
    """The first `per_class` test photos of each class, in test order (fixed before any run)."""
    return np.sort(np.concatenate([np.flatnonzero(y == c)[:per_class] for c in range(10)]))


def _file_tag(path: Path) -> str:
    """Short hash of a model file, so cached attack results follow the weights."""
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:10]


def _cached(path: Path, fn) -> np.ndarray:
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v = fn()
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, v)
    tmp.replace(path)
    return v


def _t6_eps_chart(result, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    e255 = [round(e * 255) for e in result["eps"]]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for kind, color, label in (("normal", plots.SERIES[7], "normal training"),
                               ("pgd", plots.SERIES[0], "adversarial training")):
        sw = result[kind]["sweep_subset"]
        for row in sw["all_three"]["per_seed"]:
            ax.plot(e255, row, color=color, lw=0.7, alpha=0.4)
        ax.plot(e255, sw["all_three"]["mean"], color=color, lw=2.2, marker="o", ms=4,
                label=f"{label}: survives all three attacks")
        ax.plot(e255, sw["autoattack"]["mean"], color=color, lw=1.4, ls=":",
                label=f"{label}: AutoAttack alone")
        ax.plot(e255, sw["pgd"]["mean"], color=color, lw=1.4, ls="--",
                label=f"{label}: PGD-20 alone")
    ax.axvline(8, color=plots.TEXT_2, lw=0.8, ls=":")
    ax.set_xticks(e255)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("noise size ε, in 255ths (largest change to any pixel)")
    ax.set_ylabel(f"accuracy on {result['subset_photos']:,} test photos")
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax.set_title("A photo counts only if it survives FGSM, PGD and AutoAttack")
    plots.save(fig, fig_dir, "t6_eps", animate)


def _t6_attacks_chart(result, fig_dir) -> None:
    import matplotlib.pyplot as plt

    h = result["pgd"]["at_8"]
    names = (("fgsm", "FGSM"), ("pgd", "PGD-20"), ("autoattack", "AutoAttack"),
             ("all_three", "all three\n(per photo)"))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, (k, _) in enumerate(names):
        v = h[k]
        ax.bar(i, np.mean(v), color=plots.SERIES[0], alpha=0.85 if k == "all_three" else 0.45,
               width=0.6)
        ax.scatter([i] * len(v), v, color=plots.TEXT, s=12, zorder=3)
        ax.text(i, np.mean(v) + 0.01, f"{np.mean(v):.1%}", ha="center", fontsize=9)
    ax.set_xticks(range(len(names)), [n for _, n in names])
    ax.set_ylim(0, max(max(h[k]) for k, _ in names) + 0.06)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel(f"accuracy on all {result['test_photos']:,} test photos")
    ax.set_title("Robust networks at 8/255: each attack, and all of them (dots = seeds)")
    plots.save(fig, fig_dir, "t6_attacks", animate=False)


def topic6(out: Path = Path("docs"), animate: bool = True, seeds=(0, 1, 2),
           models: Path = Path("models"), n_test=None, per_class=100, n_key=500,
           cache: Path = Path("runs/t6_cache")) -> dict:
    plots.style()
    fig_dir, data_dir = out / "img", out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X, y = data.load(False)
    if n_test:
        X, y = X[:n_test], y[:n_test]
    sub = _class_subset(y, per_class)
    right = lambda p, xa, yy=y: _predict_all(p, xa).argmax(1) == yy  # noqa: E731
    aa = lambda tag, p, Xa, ya, e, **kw: _cached(  # noqa: E731
        cache / f"{tag}_e{round(e * 255)}_{len(Xa)}.npy",
        lambda: _autoattack(p, Xa, ya, e, **kw))
    i8 = EPS.index(EPS_HEAD)
    result = {"eps": list(EPS), "test_photos": len(X), "subset_photos": len(sub),
              "autoattack": {"version": "standard", "commit": AA_COMMIT, "seed": 0},
              "pgd_steps": PGD_STEPS, "alpha": "eps/4"}
    params, masks, tags = {}, {}, {}
    for kind in ("normal", "pgd"):
        params[kind] = {s: torchnet.load_npz(models / f"{kind}_s{s}.npz") for s in seeds}
        tags[kind] = {s: f"{kind}_s{s}_{_file_tag(models / f'{kind}_s{s}.npz')}" for s in seeds}
        at8 = {k: [] for k in ("fgsm", "pgd", "autoattack", "all_three")}
        sw = {k: [] for k in ("fgsm", "pgd", "autoattack", "all_three")}
        clean_sub = []
        for s in seeds:
            p = params[kind][s]
            fg = [right(p, _fgsm_all(p, X, y, e)) for e in EPS]
            pg = [right(p, _pgd_all(p, X, y, e, PGD_STEPS, e / 4, s)) for e in EPS]
            a8 = aa(f"{tags[kind][s]}_full", p, X, y, EPS_HEAD)
            both = fg[i8] & pg[i8] & a8
            masks[(kind, s)] = {"fgsm": fg[i8], "pgd": pg[i8], "aa": a8, "all": both}
            for k, m in (("fgsm", fg[i8]), ("pgd", pg[i8]), ("autoattack", a8),
                         ("all_three", both)):
                at8[k].append(float(m.mean()))
            a_sub = [pg[0][sub] if e == 0 else aa(f"{tags[kind][s]}_sub", p, X[sub], y[sub], e)
                     for e in EPS]
            clean_sub.append(float(pg[0][sub].mean()))
            sw["fgsm"].append([float(f[sub].mean()) for f in fg])
            sw["pgd"].append([float(g[sub].mean()) for g in pg])
            sw["autoattack"].append([float(a.mean()) for a in a_sub])
            sw["all_three"].append([float((f[sub] & g[sub] & a).mean())
                                    for f, g, a in zip(fg, pg, a_sub, strict=True)])
        result[kind] = {
            "at_8": {**at8, "all_three_stats": _stats(at8["all_three"])},
            "sweep_subset": {"clean": float(np.mean(clean_sub)),
                             **{k: {"per_seed": v, "mean": np.mean(v, 0).tolist()}
                                for k, v in sw.items()}}}
    first = seeds[0]
    rb, nm = params["pgd"][first], params["normal"][first]
    sq = aa(f"{tags['pgd'][first]}_square", rb, X[sub], y[sub], EPS_HEAD, attacks=["square"])
    aa_sub8 = aa(f"{tags['pgd'][first]}_sub", rb, X[sub], y[sub], EPS_HEAD)
    transfer = right(rb, _pgd_all(nm, X, y, EPS_HEAD, PGD_STEPS, EPS_HEAD / 4, first))
    h = result["pgd"]["at_8"]
    checks = {
        "autoattack_le_pgd": all(a <= g for a, g in zip(h["autoattack"], h["pgd"], strict=True)),
        "square_acc_subset": float(sq.mean()), "autoattack_acc_subset": float(aa_sub8.mean()),
        "transfer_acc": float(transfer.mean()),
        # added after the run (review): Square against gradient-only PGD-20 on the same photos
        "pgd_acc_subset": float(masks[("pgd", first)]["pgd"][sub].mean()),
        "white_box_all_three_acc": h["all_three"][0]}
    checks["square_not_stronger"] = checks["square_acc_subset"] >= checks["autoattack_acc_subset"]
    checks["transfer_weaker"] = checks["transfer_acc"] >= checks["white_box_all_three_acc"]
    checks["all_passed"] = (checks["autoattack_le_pgd"] and checks["square_not_stronger"]
                            and checks["transfer_weaker"])
    gpu = masks[("pgd", first)]["aa"][:n_key]
    cpu = aa(f"{tags['pgd'][first]}_cpu", rb, X[:n_key], y[:n_key], EPS_HEAD, device="cpu")
    result["cpu_vs_gpu"] = {"photos": n_key, "same_outcome": int((gpu == cpu).sum()),
                            "gpu_acc": float(gpu.mean()), "cpu_acc": float(cpu.mean()),
                            "within_1_point": bool(abs(gpu.mean() - cpu.mean()) <= 0.01)}
    result["checks"] = checks
    result["summary"] = {
        "drop_pgd_to_all_three_points": [100 * (g - a) for g, a in
                                         zip(h["pgd"], h["all_three"], strict=True)],
        # photos FGSM and PGD both left right but AutoAttack fooled
        "only_autoattack_photos_8": [int((masks[("pgd", s)]["fgsm"] & masks[("pgd", s)]["pgd"]
                                          & ~masks[("pgd", s)]["aa"]).sum()) for s in seeds]}
    _t6_eps_chart(result, fig_dir, animate)
    _t6_attacks_chart(result, fig_dir)
    (data_dir / "t6.json").write_text(json.dumps(result, indent=1))
    return result
