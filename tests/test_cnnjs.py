"""cnn.js (the browser lab) must give the same outputs as adv.net."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from adv import net, site_data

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
