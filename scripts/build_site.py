"""Assemble the Pages site: site/ (page + cnn.js), docs/data (numbers, lab photos) and the
seed-0 network's weights as base64 float32 JSON."""

import json
import shutil
from pathlib import Path

from adv import site_data, torchnet

root = Path(__file__).resolve().parents[1]
out = root / "_site"
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(root / "site", out)
shutil.copytree(root / "docs" / "data", out / "data")
p = torchnet.load_npz(root / "models" / "normal_s0.npz")
(out / "data" / "normal_s0.json").write_text(json.dumps(site_data.weights_json(p)))
print(f"built {out}")
