"""The network's layers in NumPy: each forward returns (output, cache), each backward takes the
gradient of the loss with respect to the output and returns it with respect to the inputs.

Shapes follow PyTorch: pictures (batch, channels, height, width), conv weights
(out channels, in channels, 3, 3), dense weights (out, in).
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _im2col(x):
    """Every 3x3 patch (padding 1) as a row: (B*H*W, C*9), in the order PyTorch flattens weights."""
    B, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = sliding_window_view(xp, (3, 3), axis=(2, 3))  # B, C, H, W, 3, 3
    return cols.transpose(0, 2, 3, 1, 4, 5).reshape(B * H * W, C * 9)


def conv_forward(x, W, b):
    """3x3 convolution, stride 1, padding 1: out[f] = sum over channels and the 3x3 patch of
    W[f] * patch, plus b[f]. Done as one matrix product of patches and filters."""
    B, _, H, Wd = x.shape
    cols = _im2col(x)
    out = cols @ W.reshape(len(W), -1).T + b
    return out.reshape(B, H, Wd, -1).transpose(0, 3, 1, 2), (x.shape, cols, W)


def conv_backward(dout, cache):
    shape, cols, W = cache
    B, C, H, Wd = shape
    d = dout.transpose(0, 2, 3, 1).reshape(-1, len(W))
    dW = (d.T @ cols).reshape(W.shape)
    db = d.sum(axis=0)
    dcols = (d @ W.reshape(len(W), -1)).reshape(B, H, Wd, C, 3, 3)
    # each patch cell sends its gradient back to the pixel it was copied from
    dxp = np.zeros((B, C, H + 2, Wd + 2), dtype=dout.dtype)
    for i in range(3):
        for j in range(3):
            dxp[:, :, i:i + H, j:j + Wd] += dcols[..., i, j].transpose(0, 3, 1, 2)
    return dxp[:, :, 1:-1, 1:-1], dW, db


def relu_forward(x):
    return np.maximum(x, 0), x > 0


def relu_backward(dout, cache):
    return dout * cache  # gradient 0 where x <= 0, as in PyTorch


def pool_forward(x):
    """2x2 max-pool, stride 2. Ties send the gradient to the first maximum in row order."""
    B, C, H, W = x.shape
    win = x.reshape(B, C, H // 2, 2, W // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(
        B, C, H // 2, W // 2, 4)
    arg = win.argmax(axis=-1)
    return np.take_along_axis(win, arg[..., None], -1)[..., 0], (x.shape, arg)


def pool_backward(dout, cache):
    (B, C, H, W), arg = cache
    win = np.zeros((B, C, H // 2, W // 2, 4), dtype=dout.dtype)
    np.put_along_axis(win, arg[..., None], dout[..., None], -1)
    return win.reshape(B, C, H // 2, W // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(B, C, H, W)


def dense_forward(x, W, b):
    return x @ W.T + b, (x, W)


def dense_backward(dout, cache):
    x, W = cache
    return dout @ W, dout.T @ x, dout.sum(axis=0)


def softmax_xent(logits, y):
    """Mean log loss of softmax(logits) for true classes y, and its gradient (p - onehot) / B."""
    z = logits - logits.max(axis=1, keepdims=True)  # shift: same softmax, no overflow
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    B = len(y)
    loss = -logp[np.arange(B), y].mean()
    d = np.exp(logp)
    d[np.arange(B), y] -= 1
    return float(loss), d / B
