"""Files the lab loads: network weights as base64 float32, and the lab's 100 test photos."""

import base64

import numpy as np

from adv import net


def weights_json(p: dict) -> dict:
    return {k: {"shape": list(p[k].shape),
                "b64": base64.b64encode(np.ascontiguousarray(p[k], "<f4").tobytes()).decode()}
            for k in net.KEYS}


def lab_photos(X, y, per_class: int = 10) -> dict:
    """The first per_class test photos of each class, by test index: uint8 base64, channel-major."""
    idx = np.sort(np.concatenate([np.flatnonzero(y == c)[:per_class] for c in range(10)]))
    u8 = np.rint(X[idx] * 255).astype(np.uint8)
    return {"index": idx.tolist(), "label": y[idx].tolist(),
            "b64": [base64.b64encode(u.tobytes()).decode() for u in u8]}
