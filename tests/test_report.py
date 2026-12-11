import json

import pytest

from adv import data, train
from adv.report import topic1, topic2, topic3, topic4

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


def test_topic2_writes_outputs(tmp_path):
    models = tmp_path / "models"
    for s in (0, 1):
        train.train(seed=s, epochs=1, device="cpu", limit=256, out=tmp_path / "runs",
                    models=models)
    topic2(tmp_path / "docs", animate=False, seeds=(0, 1), models=models, n_test=200, n_art=20,
           n_linear=20)
    for name in ("t2_eps", "t2_examples", "t2_linear"):
        assert (tmp_path / "docs" / "img" / f"{name}.png").exists()
    d = json.loads((tmp_path / "docs" / "data" / "t2.json").read_text())
    assert len(d["fgsm"]["per_seed"]) == 2 and len(d["fgsm"]["mean"]) == 6
    assert d["fgsm"]["per_seed"][0][0] == d["random"]["per_seed"][0][0]  # eps 0: no change
    for s in ("0", "1"):
        h = d["at_8"]["per_seed"][s]
        assert h["linf_255"] <= 8 + 1e-3 and 0 <= h["flipped_of_right"] <= 1
    a = d["art_match"]
    assert a["photos"] == 20 and (a["identical"] == 20 or a["max_abs_grad_where_differ"] < 1e-7)
    assert len(d["linear"]["actual"]) == 5


def test_topic3_writes_outputs(tmp_path):
    models = tmp_path / "models"
    for s in (0, 1):
        train.train(seed=s, epochs=1, device="cpu", limit=256, out=tmp_path / "runs",
                    models=models)
    topic3(tmp_path / "docs", animate=False, seeds=(0, 1), models=models, n_test=100, n_art=10,
           steps_sweep=(1, 5))
    for name in ("t3_eps", "t3_steps", "t3_targeted"):
        assert (tmp_path / "docs" / "img" / f"{name}.png").exists()
    d = json.loads((tmp_path / "docs" / "data" / "t3.json").read_text())
    assert len(d["pgd"]["per_seed"]) == 2 and len(d["targeted_success"]["mean"]) == 6
    assert d["pgd"]["per_seed"][0][0] == d["fgsm"]["per_seed"][0][0]  # eps 0: no change
    # eps 0 adds no noise: the target is "hit" only where the clean guess is already wrong
    assert d["targeted_success"]["per_seed"][0][0] <= 1 - d["pgd"]["per_seed"][0][0]
    s = d["sanity"]
    assert set(s) == {"pgd_le_fgsm_every_eps_and_seed", "acc_at_16_max", "acc_at_16_ok",
                      "steps_largest_rise", "steps_never_help_ok", "all_passed"}
    assert s["acc_at_16_ok"] == (s["acc_at_16_max"] <= 0.01)
    assert s["steps_never_help_ok"] == (s["steps_largest_rise"] <= 0.001)
    assert d["art_match"]["untargeted"]["photos"] == 10 and len(d["targeted_example"]) == 9


def test_topic4_writes_outputs(tmp_path):
    models = tmp_path / "models"
    for kind in ("normal", "mlp"):
        for s in (0, 1, 2):
            train.train(kind, seed=s, epochs=1, device="cpu", limit=256, out=tmp_path / "runs",
                        models=models)
    topic4(tmp_path / "docs", animate=False, models=models, n_test=60, n_why=20)
    for name in ("t4_matrix", "t4_eps", "t4_why"):
        assert (tmp_path / "docs" / "img" / f"{name}.png").exists()
    d = json.loads((tmp_path / "docs" / "data" / "t4.json").read_text())
    assert d["nets"] == ["CNN s0", "CNN s1", "CNN s2", "MLP s0", "MLP s1", "MLP s2"]
    assert all(len(r) == 6 for r in d["pgd"]) and len(d["pgd"]) == 6
    assert set(d["groups"]["pgd"]) == {"white_box", "cnn_to_cnn", "mlp_to_mlp", "cnn_to_mlp",
                                       "mlp_to_cnn"}
    assert len(d["groups"]["pgd"]["cnn_to_mlp"]) == 3  # mean, min, max
    assert all(abs(d["why"]["sign_agreement"][i][i] - 1) < 1e-12 for i in range(6))
    assert d["eps_sweep"]["white_box"]["pgd"][0] == d["clean"][0]  # eps 0 = clean
    # paired control: harm beyond random noise of the same size on the same target
    for k in ("fgsm", "pgd"):
        assert abs(d["beyond_random"][k][1][3] - (d["random"][3] - d[k][1][3])) < 1e-12
        assert set(d["groups"][f"{k}_beyond_random"]) == set(d["groups"]["pgd"])
