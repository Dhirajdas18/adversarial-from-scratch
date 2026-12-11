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
