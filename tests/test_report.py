import json

import pytest

from adv import data, train
from adv.report import topic1, topic2, topic3, topic4, topic5, topic6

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
    import numpy as np

    pg = np.array(d["pgd"])
    off = ~np.eye(3, dtype=bool)
    blocks = {"cnn_self": np.diag(pg[:3, :3]), "mlp_self": np.diag(pg[3:, 3:]),
              "cnn_to_cnn": pg[:3, :3][off], "mlp_to_mlp": pg[3:, 3:][off],
              "cnn_to_mlp": pg[:3, 3:].ravel(), "mlp_to_cnn": pg[3:, :3].ravel()}
    assert set(d["groups"]["pgd"]) == set(blocks)
    for k, v in blocks.items():
        assert abs(d["groups"]["pgd"][k]["mean"] - v.mean()) < 1e-12, k
        assert d["groups"]["pgd"][k]["min"] == v.min() and d["groups"]["pgd"][k]["max"] == v.max()
    for arch, sl in (("cnn", slice(0, 3)), ("mlp", slice(3, 6))):
        a = d["by_arch"][arch]
        assert abs(a["clean"]["mean"] - np.mean(d["clean"][sl])) < 1e-12
        assert abs(a["random"]["mean"] - np.mean(d["random"][sl])) < 1e-12
        assert 0 <= a["targeted_chance"]["mean"] <= 1
    assert all(abs(d["why"]["sign_agreement"][i][i] - 1) < 1e-12 for i in range(6))
    assert d["eps_sweep"]["white_box"]["pgd"][0] == d["clean"][0]  # eps 0 = clean
    # paired control: harm beyond random noise of the same size on the same target
    for k in ("fgsm", "pgd"):
        br = np.array(d["beyond_random"][k])
        assert np.allclose(br, np.array(d["random"])[None, :] - np.array(d[k]), atol=1e-12)
        assert set(d["groups"][f"{k}_beyond_random"]) == set(d["groups"]["pgd"])


def test_topic5_writes_outputs(tmp_path):
    models = tmp_path / "models"
    for kind in ("normal", "pgd"):
        for s in (0, 1):
            train.train(kind, seed=s, epochs=1, device="cpu", limit=256, out=tmp_path / "runs",
                        models=models)
    topic5(tmp_path / "docs", animate=False, seeds=(0, 1), models=models, n_test=100, n_art=10,
           steps_sweep=(1, 5))
    for name in ("t5_eps", "t5_curves", "t5_grads"):
        assert (tmp_path / "docs" / "img" / f"{name}.png").exists()
    d = json.loads((tmp_path / "docs" / "data" / "t5.json").read_text())
    for kind in ("normal", "pgd"):
        k = d[kind]
        assert len(k["pgd"]["per_seed"]) == 2 and len(k["fgsm"]["mean"]) == 6
        i8 = d["eps"].index(8 / 255)
        pairs = zip(k["fgsm"]["per_seed"], k["pgd"]["per_seed"], strict=True)
        worst = [min(f[i8], g[i8]) for f, g in pairs]
        w = k["robust_8_min_over_attacks"]
        assert (w["min"], w["max"]) == (min(worst), max(worst))
        # per photo: right only if every attack leaves it right, so never above either attack
        pp = k["robust_8_per_photo"]["per_seed"]
        assert all(p <= v + 1e-12 for p, v in zip(pp, worst, strict=True))
    s = d["sanity"]
    assert s["all_passed"] == (s["pgd_le_fgsm_every_eps_and_seed"] and s["steps_never_help_ok"]
                               and s["acc_at_64_ok"])
    assert d["art_match"]["photos"] == 10 and "robust" in d["val_final"]["pgd"]
    sm = d["summary"]
    assert len(d["pgd"]["train_minutes"]["per_seed"]) == 2
    assert len(sm["fgsm_only_photos_8"]) == 2 and min(sm["fgsm_only_photos_8"]) >= 0
    assert abs(sm["clean_cost_points"] - 100 * (d["normal"]["clean"]["mean"]
                                                - d["pgd"]["clean"]["mean"])) < 1e-9
    assert sm["cells"] == 12 and 0 <= sm["cells_pgd_above_fgsm"] <= 12


def test_autoattack_mask_only_keeps_photos_the_network_had_right(tmp_path):
    from adv import net
    from adv.report import _autoattack

    p = net.init(0)
    X, y = data.load(False)
    X, y = X[:20], y[:20]
    right = net.predict(p, X) == y
    for attacks in (None, ["square"]):
        m = _autoattack(p, X, y, 8 / 255, device="cpu", attacks=attacks)
        assert m.shape == (20,) and m.dtype == bool
        assert not (m & ~right).any()  # an attack never makes a wrong photo right


def test_topic6_writes_outputs(tmp_path, monkeypatch):
    from adv import report

    # real AutoAttack is covered by the test above; here a cheap stand-in (PGD-5) checks plumbing
    def fake_aa(p, X, y, eps, device=None, attacks=None, **_):
        xa = report._pgd_all(p, X, y, eps, 5, eps / 2, 7)
        return report._predict_all(p, xa).argmax(1) == y

    monkeypatch.setattr(report, "_autoattack", fake_aa)
    models = tmp_path / "models"
    for kind in ("normal", "pgd"):
        for s in (0, 1):
            train.train(kind, seed=s, epochs=1, device="cpu", limit=256, out=tmp_path / "runs",
                        models=models)
    topic6(tmp_path / "docs", animate=False, seeds=(0, 1), models=models, n_test=30, per_class=1,
           n_key=10, cache=tmp_path / "cache")
    for name in ("t6_eps", "t6_attacks"):
        assert (tmp_path / "docs" / "img" / f"{name}.png").exists()
    d = json.loads((tmp_path / "docs" / "data" / "t6.json").read_text())
    assert d["subset_photos"] == 10 and d["test_photos"] == 30
    for kind in ("normal", "pgd"):
        h = d[kind]["at_8"]
        for s in range(2):  # a photo survives all three only if it survives each
            assert h["all_three"][s] <= min(h["fgsm"][s], h["pgd"][s], h["autoattack"][s]) + 1e-12
        sw = d[kind]["sweep_subset"]
        assert len(sw["all_three"]["mean"]) == 6 and sw["all_three"]["mean"][0] == sw["clean"]
    c = d["checks"]
    assert c["all_passed"] == (c["autoattack_le_pgd"] and c["square_not_stronger"]
                               and c["transfer_weaker"])
    assert 0 <= c["pgd_acc_subset"] <= 1  # Square against gradient-only PGD, same photos
    assert d["cpu_vs_gpu"]["photos"] == 10
    assert len(d["summary"]["only_autoattack_photos_8"]) == 2


def test_autoattack_cache_key_follows_the_model_file(tmp_path):
    from adv.report import _file_tag

    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    assert _file_tag(a) != _file_tag(b) and _file_tag(a) == _file_tag(a)
