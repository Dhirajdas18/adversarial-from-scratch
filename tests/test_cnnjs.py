"""cnn.js (the browser lab) must give the same outputs as adv.net."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from adv import attacks, net, site_data

CNN_JS = Path(__file__).parents[1] / "site" / "cnn.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_cnnjs_matches_numpy(tmp_path):
    p = net.init(0)
    X = np.random.default_rng(0).random((5, 3, 32, 32)).astype(np.float32)
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"w": site_data.weights_json(p),
                                "X": [x.ravel().tolist() for x in X]}))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ decodeWeights, forward }} from {json.dumps(CNN_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
const p = decodeWeights(d.w);
console.log(JSON.stringify(d.X.map((x) => forward(p, Float32Array.from(x)))));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    assert np.abs(np.array(json.loads(res.stdout)) - net.forward(p, X)).max() < 1e-4


def test_lab_photos_roundtrip():
    y = np.repeat(np.arange(10), 12)
    X = np.random.default_rng(1).integers(0, 256, (120, 3, 32, 32)).astype(np.float32) / 255
    d = site_data.lab_photos(X, y)
    assert len(d["index"]) == 100 and np.bincount(d["label"]).tolist() == [10] * 10
    import base64
    back = np.frombuffer(base64.b64decode(d["b64"][0]), np.uint8).reshape(3, 32, 32)
    assert np.array_equal(back, np.rint(X[d["index"][0]] * 255))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_inputgradjs_and_fgsmjs_match_numpy(tmp_path):
    p = net.init(1)
    rng = np.random.default_rng(3)
    X = rng.random((4, 3, 32, 32)).astype(np.float32)
    y = rng.integers(0, 10, 4)
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"w": site_data.weights_json(p), "y": y.tolist(),
                                "X": [x.ravel().tolist() for x in X]}))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ decodeWeights, inputGrad, fgsm }} from {json.dumps(CNN_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
const p = decodeWeights(d.w);
console.log(JSON.stringify(d.X.map((x, i) => {{
  const f = Float32Array.from(x);
  return {{ g: Array.from(inputGrad(p, f, d.y[i])), a: Array.from(fgsm(p, f, d.y[i], 8 / 255)) }};
}})));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    out = json.loads(res.stdout)
    p64 = {k: v.astype(np.float64) for k, v in p.items()}
    for i, o in enumerate(out):
        # NumPy's loss is a batch mean: one photo at a time gives the per-photo gradient
        _, _, dx = net.loss_grads(p64, X[i:i + 1].astype(np.float64), y[i:i + 1])
        g = np.array(o["g"]).reshape(dx.shape[1:])
        assert np.abs(g - dx[0]).max() < 1e-4 * max(1.0, np.abs(dx).max())
        big = np.abs(dx[0]) > 1e-6
        assert np.array_equal(np.sign(g[big]), np.sign(dx[0][big]))
        ours = attacks.fgsm(p64, X[i:i + 1].astype(np.float64), y[i:i + 1], 8 / 255)[0]
        a = np.array(o["a"]).reshape(ours.shape)
        assert (np.abs(a - ours) > 1e-5).sum() <= (~big).sum()  # differ only on ~0 gradients


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_pgdjs_matches_numpy(tmp_path):
    p = net.init(2)
    rng = np.random.default_rng(4)
    X = rng.random((3, 3, 32, 32)).astype(np.float32)
    y = rng.integers(0, 10, 3)
    t = (y + 2) % 10
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"w": site_data.weights_json(p), "y": y.tolist(), "t": t.tolist(),
                                "X": [x.ravel().tolist() for x in X]}))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ decodeWeights, pgd }} from {json.dumps(CNN_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
const p = decodeWeights(d.w);
console.log(JSON.stringify(d.X.map((x, i) => [null, d.t[i]].map(
  (tg) => Array.from(pgd(p, Float32Array.from(x), d.y[i], 8 / 255, 2 / 255, 3, tg))))));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    p64 = {k: v.astype(np.float64) for k, v in p.items()}
    for i, pair in enumerate(json.loads(res.stdout)):
        for target, js in zip((None, t[i:i + 1]), pair, strict=True):
            ours = attacks.pgd(p64, X[i:i + 1].astype(np.float64), y[i:i + 1], 8 / 255, 2 / 255, 3,
                               target=target)[0]
            a = np.array(js).reshape(ours.shape)
            # a float32 sign flip at a ~0 gradient moves one value by one step: allow a few
            assert (np.abs(a - ours) > 1e-5).mean() < 1e-3
            assert np.abs(a - ours).max() <= 2 * 2 / 255 + 1e-6


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_pgdjs_projects_into_the_box_from_a_random_start(tmp_path):
    # 20 steps of 2/255 inside a 4/255 box, from a random start: projection and start clipping run
    p = net.init(2)
    rng = np.random.default_rng(6)
    X = rng.random((2, 3, 32, 32)).astype(np.float32)
    X[:, :, :2] = rng.integers(0, 2, X[:, :, :2].shape)  # pixels at 0 or 1: start must clip
    y = rng.integers(0, 10, 2)
    d0 = rng.uniform(-4 / 255, 4 / 255, X.shape).astype(np.float32)
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"w": site_data.weights_json(p), "y": y.tolist(),
                                "X": [x.ravel().tolist() for x in X],
                                "S": [d.ravel().tolist() for d in d0]}))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ decodeWeights, pgd }} from {json.dumps(CNN_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
const p = decodeWeights(d.w);
console.log(JSON.stringify(d.X.map((x, i) => Array.from(
  pgd(p, Float32Array.from(x), d.y[i], 4 / 255, 2 / 255, 20, null, Float32Array.from(d.S[i]))))));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    p64 = {k: v.astype(np.float64) for k, v in p.items()}
    for i, js in enumerate(json.loads(res.stdout)):
        a = np.array(js).reshape(X[i].shape)
        assert np.abs(a - X[i]).max() <= 4 / 255 + 1e-6 and a.min() >= 0 and a.max() <= 1
        ours = attacks.pgd(p64, X[i:i + 1].astype(np.float64), y[i:i + 1], 4 / 255, 2 / 255, 20,
                           delta0=d0[i:i + 1].astype(np.float64))[0]
        assert (np.abs(a - ours) > 1e-5).mean() < 0.02  # float32 sign flips may spread a little
        assert net.predict(p64, a[None])[0] == net.predict(p64, ours[None])[0]
