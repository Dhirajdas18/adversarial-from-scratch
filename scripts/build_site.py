"""Assemble the Pages site: site/ (page + cnn.js), docs/data (numbers, lab photos) and the
seed-0 normal and adversarially trained networks' weights as base64 float32 JSON."""

import json
import shutil
from pathlib import Path

from adv import site_data, torchnet

root = Path(__file__).resolve().parents[1]
out = root / "_site"
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(root / "site", out)
shutil.copytree(root / "docs" / "data", out / "data")
for kind in ("normal", "pgd"):
    p = torchnet.load_npz(root / "models" / f"{kind}_s0.npz")
    (out / "data" / f"{kind}_s0.json").write_text(json.dumps(site_data.weights_json(p)))
print(f"built {out}")
