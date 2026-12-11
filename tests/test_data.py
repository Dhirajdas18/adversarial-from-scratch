import numpy as np
import pytest

from adv import data

needs_data = pytest.mark.skipif(not data.available(),
                                reason="CIFAR-10 not cached; set ADV_DOWNLOAD=1 to fetch it")


def test_split():
    tr, va = data.split()
    assert len(tr) == 45000 and len(va) == 5000
    assert len(np.intersect1d(tr, va)) == 0
    assert np.array_equal(np.union1d(tr, va), np.arange(50000))
    assert np.array_equal(tr, np.sort(tr)) and np.array_equal(data.split()[0], tr)


@needs_data
def test_load_shapes():
    for train, n in ((True, 50000), (False, 10000)):
        X, y = data.load(train)
        assert X.shape == (n, 3, 32, 32) and X.dtype == np.float32 and y.shape == (n,)
        assert X.min() >= 0 and X.max() <= 1
        assert np.array_equal(np.bincount(y), np.full(10, n // 10))
    assert len(data.CLASSES) == 10


@needs_data
def test_stats_match_constants():
    mean, std = data.stats()
    assert np.allclose(mean, data.MEAN, atol=1e-6) and np.allclose(std, data.STD, atol=1e-6)
