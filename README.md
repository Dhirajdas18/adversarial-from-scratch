# Adversarial examples from scratch

Noise too faint to see can make an image classifier confidently wrong. This repo builds a small
convolutional network for CIFAR-10 photos from first principles in NumPy, attacks it with noise of
at most 8/255 per pixel, and trains it to resist. Every gradient is checked against PyTorch.

**Live lab:** [dhirajdas18.github.io/adversarial-from-scratch](https://dhirajdas18.github.io/adversarial-from-scratch/):
pick one of 100 test photos and see what the network, running in your browser, thinks it is.

## Features

- [x] A CNN from scratch: convolution, ReLU, max-pool, softmax, backpropagation to weights and pixels; same gradients as PyTorch to 1e-10
- [ ] FGSM: one step along the sign of the gradient
- [ ] PGD: many small steps inside the noise budget, untargeted and targeted
- [ ] Transfer: noise made on one network tried on another
- [ ] Adversarial training: training on attacked photos
- [ ] Honest evaluation: accuracy against noise size under every attack, including AutoAttack

## Findings

### A small convolutional network

CIFAR-10 has 60,000 colour photos of 32×32 pixels in 10 classes (airplane, automobile, bird, cat,
deer, dog, frog, horse, ship, truck): 50,000 for training, of which 5,000 are held back to check
settings, and 10,000 test photos used only for scores. The network:

```
photo 3×32×32 → [conv 3×3, 32] → ReLU → [conv 3×3, 32] → ReLU → max-pool 2×2
              → [conv 3×3, 64] → ReLU → [conv 3×3, 64] → ReLU → max-pool 2×2 → dense 10 → softmax
```

106,538 weights. A 3×3 convolution slides a small filter over the photo; each output is a
weighted sum of a 3×3 patch across all input channels:

$$\text{out}_{f}(i,j) = b_f + \sum_{c} \sum_{u=-1}^{1} \sum_{v=-1}^{1} W_{f,c,u,v}\; x_c(i+u,\, j+v)$$

The NumPy version computes this as one matrix product (every patch as a row), and its backward
pass gives the gradient for every weight **and for every input pixel**: the second is what an
attack follows.

### It reaches 84.1% on the test photos

<a href="docs/img/t1_curves.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t1_curves.png"><img src="docs/img/t1_curves.gif" alt="Validation accuracy against epoch for three training seeds, rising from about 50% after one epoch to 84.7%, 84.5% and 84.6% after 30"></picture></a>

Trained in PyTorch on the Mac's GPU: SGD with momentum 0.9 and weight decay 5e-4, batch 128,
learning rate 0.05 falling to 0 on a cosine curve, 30 epochs, random crops and flips.
All settings were fixed before the first run.

- **84.1% test accuracy** over three training seeds (83.9% to 84.2%).
  Large networks reach 95%+; this one is kept small so attacks run in a browser tab.
- **3.4 seconds per epoch** on an Apple-silicon GPU (MPS), with every photo
  kept on the GPU and the crops and flips done there.

<a href="docs/img/t1_examples.png"><img src="docs/img/t1_examples.png" alt="The first 20 test photos with the network's guess and confidence; 19 right, one frog guessed as bird at 33%"></a>

### The NumPy network and PyTorch agree

- Every layer, the whole network, the gradient for the input pixels and three SGD steps match
  PyTorch's automatic gradients to 1e-10 in float64 (tests); on the trained weights the largest
  gradient difference is 7e-16.
- On the first 1,000 test photos the NumPy network, running the trained weights, gives
  the same class as PyTorch for 1,000 of 1,000 (largest logit
  difference 4e-05 in float32). The browser version (`site/cnn.js`) is
  tested against NumPy the same way.

## Quick start

```bash
uv sync
ADV_DOWNLOAD=1 uv run pytest -q    # first run fetches CIFAR-10 (pinned by SHA-256)
uv run adv train normal --seed 0   # about 2 minutes on an Apple-silicon GPU; resumes if stopped
uv run adv report 1                # rebuilds docs/img and docs/data for topic 1
```

```python
from adv import data, net, torchnet

X, y = data.load(train=False)               # 10,000 test photos, (N, 3, 32, 32) in [0, 1]
p = torchnet.load_npz("models/normal_s0.npz")
net.predict(p, X[:10])                      # NumPy forward pass
loss, grads, dx = net.loss_grads(p, X[:10], y[:10])   # dx: gradient for every pixel
```

## Design

| Module | What it does |
|---|---|
| `adv/data.py` | Loads CIFAR-10 (the Hugging Face copy, pinned by SHA-256; same photos and labels as the official files, in the same order) and the fixed 45,000 / 5,000 split |
| `adv/layers.py` | Convolution, ReLU, max-pool, dense and softmax log loss, forward and backward, in NumPy |
| `adv/net.py` | The network in NumPy: forward, gradients for weights and pixels, PyTorch's SGD step |
| `adv/torchnet.py` | The same network in PyTorch, with one-to-one weight conversion |
| `adv/train.py` | Training on the GPU with on-device augmentation and resumable checkpoints |
| `adv/report.py`, `adv/cli.py` | `adv report <topic>` and `adv train`: charts and the numbers behind them in `docs/` |
| `site/cnn.js` | The forward pass in JavaScript for the live lab, tested against NumPy through Node |

- **NumPy builds everything first.** PyTorch trains at full size only after the NumPy version of
  each piece is shown to compute the same thing.
- **The input is normalised inside the network,** so gradients and, later, the noise are in plain
  pixel units from 0 to 1.
- **Test photos are only scored.** Settings are fixed in advance or checked on the 5,000
  validation photos.

MIT licence.
