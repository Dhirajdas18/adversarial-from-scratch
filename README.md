# Adversarial examples from scratch

Noise too faint to see can make an image classifier confidently wrong. This repo builds a small
convolutional network for CIFAR-10 photos from first principles in NumPy, attacks it with noise of
at most 8/255 per pixel, and trains it to resist. Every gradient is checked against PyTorch.

## Features

- [ ] A CNN from scratch: convolution, ReLU, max-pool, softmax, backpropagation to weights and pixels
- [ ] FGSM: one step along the sign of the gradient
- [ ] PGD: many small steps inside the noise budget, untargeted and targeted
- [ ] Transfer: noise made on one network tried on another
- [ ] Adversarial training: training on attacked photos
- [ ] Honest evaluation: accuracy against noise size under every attack, including AutoAttack

MIT licence.
