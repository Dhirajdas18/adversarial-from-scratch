"""CIFAR-10: 50,000 training and 10,000 test photos, 32x32 colour, 10 classes.

Read from the Hugging Face copy (uoft-cs/cifar10, parquet with PNG photos), pinned by SHA-256;
its photos and labels equal the official CIFAR-10 files, in the same order. The training photos
are split once into 45,000 for training and 5,000 for validation (choosing settings). The test
photos are only ever scored.
"""

import hashlib
import io
import os
import urllib.request
from pathlib import Path

import numpy as np

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
ROOT = Path(os.environ.get("ADV_DATA", Path.home() / ".cache" / "adv"))
REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"  # dataset commit the hashes belong to
URL = (f"https://huggingface.co/datasets/uoft-cs/cifar10/resolve/{REVISION}/plain_text/"
       "{}-00000-of-00001.parquet")
SHA256 = {
    "train": "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883",
    "test": "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de",
}
# per-channel mean and std of the 45,000 training photos (data.stats(); checked by a test)
MEAN = np.array([0.49120352, 0.48170730, 0.44605586], dtype=np.float32)
STD = np.array([0.24690396, 0.24346673, 0.26155430], dtype=np.float32)


def available() -> bool:
    return (ROOT / "hf" / "train.parquet").exists() or bool(os.environ.get("ADV_DOWNLOAD"))


def _parquet(name: str) -> Path:
    path = ROOT / "hf" / f"{name}.parquet"
    if not path.exists():
        if not os.environ.get("ADV_DOWNLOAD"):
            raise FileNotFoundError(f"{path} missing; set ADV_DOWNLOAD=1 to fetch it")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.part")
        try:
            urllib.request.urlretrieve(URL.format(name), tmp)
            _check(tmp, name)  # a bad download never enters the cache
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    _check(path, name)
    return path


def _check(path: Path, name: str) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[name]:
        raise ValueError(f"{path} has SHA-256 {digest}, expected {SHA256[name]}")


def _decode(name: str) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq
    from PIL import Image

    t = pq.read_table(_parquet(name))
    X = np.stack([np.asarray(Image.open(io.BytesIO(c["bytes"])).convert("RGB"))
                  for c in t.column("img").to_pylist()])
    return X.transpose(0, 3, 1, 2), np.asarray(t.column("label").to_pylist(), dtype=np.int64)


def load(train: bool) -> tuple[np.ndarray, np.ndarray]:
    """X float32 (N, 3, 32, 32) in [0, 1], y int64 (N,). Decoded once, cached as uint8 .npz."""
    name = "train" if train else "test"
    cache = ROOT / f"{name}.npz"
    if not cache.exists():
        X, y = _decode(name)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, X=X, y=y)
        tmp.replace(cache)
    with np.load(cache) as d:
        return d["X"].astype(np.float32) / 255.0, d["y"]


def split() -> tuple[np.ndarray, np.ndarray]:
    """(train 45,000, validation 5,000) indices into the training photos, each sorted."""
    perm = np.random.default_rng(0).permutation(50000)
    return np.sort(perm[:45000]), np.sort(perm[45000:])


def stats() -> tuple[np.ndarray, np.ndarray]:
    X, _ = load(True)
    X = X[split()[0]]
    return X.mean(axis=(0, 2, 3)), X.std(axis=(0, 2, 3))
