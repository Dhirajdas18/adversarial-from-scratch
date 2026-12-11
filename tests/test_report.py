import json

import pytest

from adv import data, train
from adv.report import topic1

pytestmark = pytest.mark.skipif(not data.available(), reason="CIFAR-10 not cached")


def test_topic1_writes_outputs(tmp_path):
    models = tmp_path / "models"
    for s in (0, 1):
        train.train(seed=s, epochs=1, device="cpu", limit=256, out=tmp_path / "runs",
                    models=models)
    r = topic1(tmp_path / "docs", animate=False, seeds=(0, 1), models=models)
    for name in ("t1_curves", "t1_examples"):
        assert (tmp_path / "docs" / "img" / f"{name}.png").exists()
    d = json.loads((tmp_path / "docs" / "data" / "t1.json").read_text())
    assert d == json.loads(json.dumps(r))
    assert d["params"] == 896 + 9_248 + 18_496 + 36_928 + 40_970  # 106,538
    assert d["clean_acc"]["min"] <= d["clean_acc"]["mean"] <= d["clean_acc"]["max"]
    c = d["numpy_vs_torch"]
    assert c["test_photos"] == 1000 and c["max_logit_diff_float32"] < 1e-3
    assert c["same_predictions"] >= 995 and c["max_grad_diff_float64"] < 1e-10
