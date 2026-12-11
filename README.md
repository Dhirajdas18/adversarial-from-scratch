# Adversarial examples from scratch

Noise too faint to see can make an image classifier confidently wrong. This repo builds a small
convolutional network for CIFAR-10 photos from first principles in NumPy, attacks it with noise of
at most 8/255 per pixel, and trains it to resist. Every gradient is checked against PyTorch.

**Live lab:** [dhirajdas18.github.io/adversarial-from-scratch](https://dhirajdas18.github.io/adversarial-from-scratch/):
pick one of 100 test photos, attack it with FGSM or PGD (aimed at any class you choose), and watch
the network, running in your browser, change its mind under noise you cannot see. Then switch to
the network trained on attacked photos and see how much harder it is to fool.

**Result:** at 8/255, the normal network is right on 0% of attacked test photos. The adversarially
trained one is right on 28.6% under the strongest standard attack (AutoAttack). The price is clean
accuracy: 57.3% instead of 84.1%.

## Features

- [x] A CNN from scratch: convolution, ReLU, max-pool, softmax, backpropagation to weights and pixels; same gradients as PyTorch to 1e-10
- [x] FGSM: one step along the sign of the gradient; checked against IBM's Adversarial Robustness Toolbox
- [x] PGD: many small steps inside the noise budget, untargeted and targeted; checked against IBM's Adversarial Robustness Toolbox
- [x] Transfer: noise made on one network tried on another (other seed, and a dense network)
- [x] Adversarial training: training on attacked photos (PGD, Madry et al. 2018)
- [x] Honest evaluation: accuracy against noise size under every attack, including AutoAttack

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

### FGSM: one step of invisible noise

The Fast Gradient Sign Method (Goodfellow et al., 2015) computes, for one photo, how the loss
changes with each pixel, then moves every pixel by ε in the direction that raises the loss:
`x + ε · sign(gradient)`, kept within [0, 1]. ε = 8/255 is the standard budget for CIFAR-10: no
pixel changes by more than 8 of its 255 levels.

<a href="docs/img/t2_eps.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t2_eps.png"><img src="docs/img/t2_eps.gif" alt="Test accuracy against noise size: FGSM falls from 84.1% to 40.7% at 1/255 and 2.2% at 8/255; random plus-or-minus-epsilon noise stays at 82.6% at 4/255 and 74.6% at 8/255"></picture></a>

| ε (in 255ths) | 0 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| FGSM | 84.1% | 40.7% | 17.0% | 4.2% | **2.2%** | 3.2% |
| random ±ε noise | 84.1% | 84.0% | 83.9% | 82.6% | 74.6% | 50.6% |

Accuracy on all 10,000 test photos, mean of the three networks from above.

- **At 8/255 one step drops accuracy from 84.1% to 2.2%** (2.0–2.5% across the three networks).
  Of the photos a network had right, 97.0–97.6% become wrong, and the wrong answer comes with
  85% confidence on average.
- **The direction does the damage, not the size.** Noise of exactly the same size with random
  signs leaves 74.6% (73.9–76.0%). Even 1/255, the smallest change an 8-bit image can hold, takes
  FGSM to 40.7%.
- **More noise is not always worse for one step.** At 16/255 FGSM does slightly less harm (3.2%)
  than at 8/255. A single large step overshoots the place where the loss is highest; many small
  steps (PGD, next) fix that.

<a href="docs/img/t2_examples.png"><img src="docs/img/t2_examples.png" alt="Six test photos before and after FGSM at 8/255: cat becomes dog 100%, two ships become automobile, airplane becomes ship, two frogs become deer and cat; the attacked photos look the same as the originals"></a>

The noise (middle row, magnified 16 times so it shows) looks like static. Added at its real size,
the photos look unchanged; every one of the six is now wrong.

**Why it works: small changes add up across thousands of pixels.** To first order, a step of ε along
the sign of the gradient raises the loss by ε × (sum of |gradient| over all 3,072 pixel values).
Many tiny per-pixel nudges add up across thousands of inputs.

<a href="docs/img/t2_linear.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t2_linear.png"><img src="docs/img/t2_linear.gif" alt="Mean loss increase against noise size on 1,000 test photos: the actual increase is 2.0, 4.3, 7.5, 9.2 and 9.1 while the straight-line prediction is 1.2, 2.5, 5.0, 9.9 and 19.9"></picture></a>

On 1,000 test photos the actual loss rises faster than the straight-line prediction up to 4/255
(1.5 to 1.75 times it, because the log loss curves upward as the wrong class takes over), meets it
near 8/255, then levels off once the photos are already misclassified. So the straight line
understates the damage of small steps rather than explaining all of it.

**Checked against a standard library.** On 500 test photos the PyTorch FGSM gives the same noise as
IBM's Adversarial Robustness Toolbox (`FastGradientMethod`, L∞, ε = 8/255) on 470 photos exactly.
On the other 30, 233 of 1,536,000 pixel values differ; at every one the gradient is below 9e-8
(the typical size is 8e-3), so its sign is float32 rounding noise in either library. The
headline numbers come from the GPU (MPS), where rounding at ReLU and max-pool boundaries flips a
few more signs than on the CPU; on 1,000 photos this changed no prediction. The NumPy FGSM
equals the PyTorch FGSM exactly in float64 (tests).

### PGD: many small steps

Projected Gradient Descent (Madry et al., 2018) starts at a random point inside the noise budget,
then takes many small FGSM-style steps. After each step it clips the photo to [0, 1] and pulls any
pixel that strayed more than ε from the original back to the edge of the budget. Settings, fixed
before any run: 20 steps of size ε/4 (2/255 at the standard 8/255), one random start.

<a href="docs/img/t3_eps.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t3_eps.png"><img src="docs/img/t3_eps.gif" alt="Test accuracy against noise size for random noise, FGSM and PGD: all three start at 84.1%; PGD is lowest at every nonzero size, 31.4% at 1/255, 4.9% at 2/255, 0.02% at 4/255 and 0% from 8/255"></picture></a>

| ε (in 255ths) | 0 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| PGD, 20 steps | 84.1% | 31.4% | 4.9% | 0.02% | **0.00%** | 0.00% |
| FGSM | 84.1% | 40.7% | 17.0% | 4.2% | 2.2% | 3.2% |
| random ±ε noise | 84.1% | 84.0% | 83.9% | 82.6% | 74.6% | 50.6% |

Accuracy on all 10,000 test photos, mean of the three networks.

- **At 8/255 PGD leaves no test photo right**, on every one of the three networks (0 of 10,000
  each). FGSM left 2.2%.
- **PGD beats FGSM at every nonzero noise size** on every network, and FGSM's odd rise from 8/255 to 16/255
  is gone: small steps do not overshoot.
- **Even 2/255 leaves only 4.9% right**, against 84.1% without noise. That is a change of at most
  2 brightness levels out of 255 in any pixel.

**Sanity checks from the literature** (Carlini et al., 2019, "On evaluating adversarial
robustness"), with pass/fail rules fixed before the run and the results in `docs/data/t3.json`:
PGD is at least as strong as FGSM at every ε and seed (passed); accuracy at 16/255 is at most 1%
(passed: 0%); more steps never raise accuracy by more than 0.1 point (passed: never rose at all).

<a href="docs/img/t3_steps.png"><img src="docs/img/t3_steps.png" alt="Accuracy at 8/255 against the number of PGD steps: 12.2% after 1 step, 0.6% after 2, 0% from 5 steps to 100"></a>

With the same random start, accuracy at 8/255 is 12.2% after 1 step, 0.6% after 2 and 0% from 5
steps on. One PGD step (12.2%) is weaker than FGSM (2.2%): it moves each pixel only 2/255 from a
random point, where FGSM moves the full 8/255 from the photo. The steps are what add up.

### Targeted: make it say any class

The same attack can aim at a class: instead of raising the loss of the true class, it lowers the
loss of a chosen one. Every test photo got a random target other than its true class.

| ε (in 255ths) | 0 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| network says the target | 1.7% | 23.6% | 64.1% | 97.7% | **100%** | 100% |

At 8/255 targeted PGD reaches its chosen class on all 10,000 test photos, on all three networks.
(At ε = 0 the 1.7% are photos the network already got wrong in exactly that way.)

<a href="docs/img/t3_targeted.png"><img src="docs/img/t3_targeted.png" alt="The same cat photo pushed towards each of the nine other classes at 8/255; in all nine the network says the aimed-at class with 100% confidence, and the photos look the same as the original"></a>

The same cat, nine ways: aimed at each other class, the network says that class at 100% (rounded)
every time, and the nine photos look alike.

**Checked against a standard library.** With no random start, our PGD and the Adversarial
Robustness Toolbox's `ProjectedGradientDescent` (same ε, step and 20 steps) give the same final
guess on all 500 test photos tried, untargeted and targeted, and both fool the network on all 500.
The noise itself is identical on 469 of 500 photos untargeted but only 11 of 500 targeted: a sign
flip at a near-zero gradient changes one step, and 20 steps let it spread through the photo.
Targeted runs have far more such gradients: once the network is sure of the target, the gradient
of its loss underflows to almost zero, and its sign becomes rounding noise. The
NumPy PGD equals the PyTorch PGD exactly in float64 (tests).

### Transfer: noise built on one network, tried on another

So far the attacker knew the network's weights. Here the noise is built on one network and shown
to another it never saw: another training seed of the same CNN, or a different architecture, a
dense network that sees the photo as one list of 3,072 numbers (3072 → 512 → 512 → 10, trained
with the same recipe; 54.0% on the test photos, against the CNN's 84.1%). Six networks, every
pair, all 10,000 test photos, ε = 8/255.

<a href="docs/img/t4_matrix.png"><img src="docs/img/t4_matrix.png" alt="Two 6 by 6 tables of accuracy, source network by target network, for FGSM and PGD: CNN to other CNN 7 to 8% under PGD, CNN to dense network 53%, dense network to CNN 76 to 77%, dense network to other dense network 14 to 15%"></a>

Accuracy of the target under PGD noise built on the source (mean and range over the pairs):

| noise built on → tried on | accuracy | without noise | with random ±ε noise | lost beyond random noise |
|---|---|---|---|---|
| CNN → other CNN (6 pairs) | **7.3%** (6.9–7.9) | 84.1% | 74.5% | 67.2 points |
| dense → other dense (6 pairs) | 14.4% (13.9–15.1) | 54.0% | 54.0% | 39.5 points |
| CNN → dense (9 pairs) | 52.8% (52.5–53.0) | 54.0% | 54.0% | 1.1 points |
| dense → CNN (9 pairs) | 76.5% (76.0–77.1) | 84.1% | 74.5% | −2.0 points |

- **Noise transfers between networks of the same kind.** Built on one CNN, it leaves a CNN
  trained from a different seed at 7.3%: of the 74.5% that random noise of the same size leaves,
  it takes away 67.2 points. On the network it was built on, it leaves 0.0%.
- **It barely transfers between the two architectures.** CNN noise costs the dense network only
  1.1 points more than random noise does; dense-network noise costs the CNN 2.0 points *less* than
  random noise of the same size.
- **Aiming transfers less.** Targeted PGD reaches its chosen class on 99.99–100% of photos on the
  CNN it was built on and 39.5% (37.0–41.2) on another CNN, where random noise alone lands on the
  target 2.6% of the time. On the dense network it reaches 5.3%, about what random noise alone
  gives there (5.0%): no transfer.

<a href="docs/img/t4_why.png"><img src="docs/img/t4_why.png" alt="Accuracy points lost beyond random noise against the share of pixel-gradient signs that agree between two networks: CNN pairs 55% and 67 points, dense pairs 70% and 40 points, cross pairs 50.4% and about 0 points"></a>

**Why:** an attack follows the sign of the pixel gradient. On 1,000 test photos, two CNNs agree on
the sign of 54.7% of pixel gradients and two dense networks on 70.2%, while a CNN and a dense
network agree on 50.4%, barely above the 50% that coin flips would give. Where the gradients
agree barely more than by chance, the noise does almost nothing beyond random noise. More agreement does not simply mean more
transfer, though: the dense pairs agree more than the CNN pairs but lose fewer points.

<a href="docs/img/t4_eps.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t4_eps.png"><img src="docs/img/t4_eps.gif" alt="Accuracy against noise size for noise built on CNN s0: on CNN s0 itself PGD gives 0.05% at 4/255 and 0% from 8/255; on CNN s1 transferred PGD falls to 7.1% at 8/255 and 0.4% at 16/255, transferred FGSM to 27.6% and 15.4%; on the dense network both stay near 53%"></picture></a>

Across noise sizes (noise built on CNN s0): on another CNN, transferred PGD falls to 7.1% at 8/255
and 0.4% at 16/255, and stays stronger than transferred FGSM (27.6% and 15.4%). On the dense
network both stay between 51.9% and 54.0% at every nonzero size.

So a CNN like this is not safe just because its weights are secret: an attacker who trains the
same architecture on the same photos (here only the seed differed) can build noise that fools it.
Noise built on a different architecture did not.

### Adversarial training: train on attacked photos

The defence (Madry et al., 2018): during training, replace every batch by its PGD-attacked
version (10 steps of 2/255 at ε = 8/255, random start) and learn from those instead. Everything
else is the same recipe as the normal network, seeds 0–2, and the final model is kept (no epoch
picked by looking at results). The PyTorch training step is checked equal to the same step built
from the NumPy pieces (attack, gradients, SGD) in float64 (tests).

<a href="docs/img/t5_eps.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t5_eps.png"><img src="docs/img/t5_eps.gif" alt="Test accuracy against noise size: normally trained network 84.1% clean falling to 0.02% under PGD at 4/255 and 0% from 8/255; adversarially trained network 57.3% clean, 44.9% at 4/255, 33.2% at 8/255 and 13.4% at 16/255 under PGD"></picture></a>

| ε (in 255ths) | 0 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| normal training, PGD | 84.1% | 31.4% | 4.9% | 0.02% | 0.00% | 0.00% |
| adversarial training, PGD | 57.3% | 54.0% | 50.9% | 44.9% | 33.2% | 13.4% |
| adversarial training, FGSM | 57.3% | 54.1% | 51.0% | 45.3% | 35.0% | 19.9% |

Accuracy on all 10,000 test photos, mean of three networks of each kind; PGD-20 with step ε/4.

- **Robust accuracy at 8/255 goes from 0% to 33.0%** (32.9–33.0% across seeds), counting a
  photo as right only if it survives both FGSM and PGD. PGD alone leaves 33.2%: FGSM fools 15 to
  23 photos per network that PGD misses. AutoAttack, a stronger independent attack, lowers this
  to 28.6% (see Honest evaluation below).
- **It costs 26.8 points of clean accuracy**: 57.3% (56.7–58.1%) against 84.1%. A robust
  network is a less accurate one, at least at this size.
- **It costs at least 6.4 times the training time**: 22.2 s an epoch against 3.4 s, because
  every batch is attacked with 10 gradient steps first (the normal network's 3.4 s also includes
  a pass over the validation photos, so the true ratio is a little higher). Each robust network
  took 11 to 16 minutes of training on an Apple-silicon GPU.

<a href="docs/img/t5_grads.png"><img src="docs/img/t5_grads.png" alt="Six test photos with the pixel gradients of the normal and the adversarially trained network: the normal network's gradients look like coloured static, the robust network's mostly follow edges and shapes in the photo"></a>

**The robust network looks at the picture.** The pixel gradient says which way each pixel would
have to move to hurt the network. For the normal network it looks like static: tiny changes
anywhere matter. For the robust network it mostly follows edges and shapes in the photo, such as
the cat and the frogs (for the airplane, the strongest part is the banner text above it): to fool
it, the noise has to change what the photo shows.

**Checks** (all on the robust networks):

- **More steps never help the network:** at 8/255, 51.4% after 1 step, 36.8% after 5, 33.2%
  after 20 and 33.1% after 100 (never rising by more than 0.1 point, the limit fixed in advance).
- **A huge noise still breaks it:** at 64/255, accuracy is 0.02%.
- **PGD at least as strong as FGSM: failed by one photo.** In 1 of the 18 settings (seed 0,
  ε = 1/255) PGD left 0.01 points more photos right than FGSM; in every other setting PGD was
  as strong or stronger, by up to 6.6 points at 16/255. The rule was fixed before the run, so it
  is reported as failed. This is one reason a photo counts as robust only if it survives every
  attack.
- **Against a standard library:** on 500 test photos, IBM's Adversarial Robustness Toolbox's PGD
  (no random start, 20 steps) and ours give the same noise on 499 and the same guess on all 500,
  and both leave 31.8% right.

<a href="docs/img/t5_curves.png"><img src="docs/img/t5_curves.png" alt="Validation accuracy per epoch: normal training rises to 84.5 to 84.7%; adversarial training rises to 57 to 59% clean and about 31% under PGD-10"></a>

On the validation photos, the final robust networks score 58.0% clean (57.3–58.7%) and 31.3%
(30.7–31.6%) under the 10-step PGD used in training.

### Honest evaluation: AutoAttack

A defence is only as good as the strongest attack it was tested against. AutoAttack (Croce and
Hein, 2020; the authors' code, pinned) is the standard independent check: four different attacks
run one after another (APGD with two different losses, FAB, and Square, which never looks at
gradients). Here a photo counts as robust only if it survives **FGSM, PGD and AutoAttack**.

<a href="docs/img/t6_attacks.png"><img src="docs/img/t6_attacks.png" alt="Robust networks at 8/255 on all 10,000 test photos: FGSM leaves 35.0%, PGD-20 33.2%, AutoAttack 28.6%, all three per photo 28.6%"></a>

- **Robust accuracy at 8/255 is 28.6%** (28.4–28.9% across seeds) on all 10,000 test photos,
  4.3 to 4.8 points below PGD alone (33.2%). AutoAttack fooled 408 to 462 photos per network that
  both FGSM and PGD had missed, and every photo FGSM or PGD fooled, AutoAttack fooled too.
- **The normal networks stay at 0%** at 8/255 under PGD, AutoAttack and all three together (FGSM
  alone leaves 2.0–2.5%).
- **Our PGD was not enough on its own.** Topic 5's 33.0% overstated robustness by about 4
  points; this is why the number to quote is the per-photo minimum over a strong, independent
  attack suite.

<a href="docs/img/t6_eps.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t6_eps.png"><img src="docs/img/t6_eps.gif" alt="Accuracy against noise size on 1,000 test photos: normal network 82.6% clean, 28.9% at 1/255, 2.5% at 2/255 and 0% from 4/255; robust network 57.7% clean, 53.5% at 1/255, 49.8% at 2/255, 42.7% at 4/255, 28.9% at 8/255 and 8.5% at 16/255, below PGD alone at every noise size above 0"></picture></a>

| ε (in 255ths) | 0 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| normal training, all three | 82.6% | 28.9% | 2.5% | 0.00% | 0.00% | 0.00% |
| adversarial training, PGD-20 alone | 57.7% | 54.6% | 51.2% | 45.3% | 33.2% | 12.7% |
| adversarial training, all three | 57.7% | 53.5% | 49.8% | 42.7% | 28.9% | 8.5% |

Across noise sizes AutoAttack is run on a fixed subset chosen before any run: the first 100 test
photos of each class (1,000); FGSM and PGD on the same photos. Mean of three networks of each
kind.

**Checks that the robust networks do not just hide their gradients** (the three fixed for this
topic all passed):

- **AutoAttack is at least as strong as PGD** on every network (28.4–28.9% against 33.1–33.2%).
- **A gradient-free attack is weaker:** on robust seed 0 and the 1,000 photos, Square alone
  (5,000 queries, no gradients) leaves 33.2% right, against 29.0% for full AutoAttack. This check
  was fixed in advance but is weak: AutoAttack ends with the same Square attack, so it can hardly
  fail. The telling comparison, added after the run: PGD-20, which uses only gradients, leaves
  32.7% on the same photos, so Square is not stronger than a plain gradient attack, but only
  just. Broken gradients would make Square clearly stronger.
- **Transfer is weaker than attacking directly:** PGD noise made on normal seed 0 leaves 56.5% of
  all 10,000 photos right on robust seed 0, against 28.9% when that network is attacked directly.
- **Topic 5's checks:** more PGD steps never raised accuracy by more than 0.1 point; a 64/255
  noise leaves 0.02%; PGD at least as strong as FGSM failed by one photo in one of 18 settings,
  which the per-photo minimum covers.
- **Same answer on CPU and GPU:** AutoAttack on 500 photos gives the same outcome for all 500
  (27.2% either way).

For scale, [RobustBench](https://robustbench.github.io/) lists much larger networks evaluated the
same way; this small one is expected to sit well below them.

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
uv run adv report 2                # FGSM against noise size (about 30 seconds)
uv run adv report 3                # PGD, step sweep and targeted (about 10 minutes)
uv run adv train mlp --seed 0      # the dense network (about 30 seconds)
uv run adv report 4                # transfer between 6 networks (about 2 minutes)
uv run adv train pgd --seed 0      # adversarial training (11 to 16 minutes)
uv run adv report 5                # normal against robust networks (about 10 minutes)
uv run adv report 6                # FGSM, PGD and AutoAttack per photo (about 1.5 hours)
```

```python
from adv import attacks, data, net, torchnet

X, y = data.load(train=False)               # 10,000 test photos, (N, 3, 32, 32) in [0, 1]
p = torchnet.load_npz("models/normal_s0.npz")
net.predict(p, X[:10])                      # NumPy forward pass
loss, grads, dx = net.loss_grads(p, X[:10], y[:10])   # dx: gradient for every pixel
x_adv = attacks.fgsm(p, X[:10], y[:10], 8 / 255)        # one FGSM step
x_adv = attacks.pgd(p, X[:10], y[:10], 8 / 255, 2 / 255, 20, target=(y[:10] + 1) % 10)
```

## Design

| Module | What it does |
|---|---|
| `adv/data.py` | Loads CIFAR-10 (the Hugging Face copy, pinned by SHA-256; same photos and labels as the official files, in the same order) and the fixed 45,000 / 5,000 split |
| `adv/layers.py` | Convolution, ReLU, max-pool, dense and softmax log loss, forward and backward, in NumPy |
| `adv/net.py` | The network in NumPy: forward, gradients for weights and pixels, PyTorch's SGD step |
| `adv/attacks.py`, `adv/tattacks.py` | The attacks in NumPy, and the same in PyTorch for all 10,000 test photos |
| `adv/mlp.py` | The dense network (transfer topic) in NumPy, same interface as `adv/net.py` |
| `adv/torchnet.py` | The same network in PyTorch, with one-to-one weight conversion |
| `adv/train.py` | Training on the GPU (normal, dense, or on PGD-attacked photos) with on-device augmentation and resumable checkpoints |
| `adv/report.py`, `adv/cli.py` | `adv report <topic>` and `adv train`: charts and the numbers behind them in `docs/` |
| `site/cnn.js` | The forward pass, pixel gradient, FGSM and PGD in JavaScript for the live lab, tested against NumPy through Node |

- **NumPy builds everything first.** PyTorch trains at full size only after the NumPy version of
  each piece is shown to compute the same thing.
- **The input is normalised inside the network,** so gradients and, later, the noise are in plain
  pixel units from 0 to 1.
- **Test photos are only scored.** Settings are fixed in advance or checked on the 5,000
  validation photos.

MIT licence.
