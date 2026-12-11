from pathlib import Path

SITE = Path(__file__).parents[1] / "site"


def test_photo_grid_is_plain_buttons():
    # a listbox needs arrow-key handling; plain toggle buttons work with Tab, Enter and Space
    html, js = (SITE / "index.html").read_text(), (SITE / "lab.js").read_text()
    assert 'role="listbox"' not in html and '"option"' not in js
    assert "aria-pressed" in js


def _readouts(cases):
    import json
    import shutil
    import subprocess

    import pytest

    if shutil.which("node") is None:
        pytest.skip("node not installed")
    script = f"""
import {{ attackMessage }} from {json.dumps((SITE / "readout.js").as_uri())};
const C = ["cat", "dog", "bird"];
console.log(JSON.stringify({json.dumps(cases)}.map(([l, w, b]) => attackMessage(C, l, w, b, 8))));
"""
    out = subprocess.run(["node", "--input-type=module", "-"], input=script, capture_output=True,
                         text=True, check=True)
    return json.loads(out.stdout)


def test_attack_readout_names_what_changed():
    # (true label, guess before, guess after)
    held, fooled, same_wrong, fixed, other_wrong = _readouts(
        [[0, 0, 0], [0, 0, 1], [0, 2, 2], [0, 2, 0], [0, 2, 1]])
    assert "held" in held
    assert "dog instead of cat" in fooled
    assert "already wrong" in same_wrong and "held" not in same_wrong
    assert "right" in fixed and "held" not in fixed
    assert "already wrong" in other_wrong and "dog" in other_wrong


def test_slider_reruns_a_shown_attack_and_speaks_its_unit():
    js = (SITE / "lab.js").read_text()
    assert "aria-valuetext" in js
    listener = js[js.index('eps.addEventListener("change"'):].split("});")[0]
    assert "run(shown)" in listener


def test_targeted_readout_says_whether_the_aim_was_reached():
    import json
    import subprocess

    script = f"""
import {{ targetMessage }} from {json.dumps((SITE / "readout.js").as_uri())};
const C = ["cat", "dog", "bird"];
// (classes, true label, guess before, target, guess after, prob, eps, method)
console.log(JSON.stringify([targetMessage(C, 0, 0, 2, 2, 0.97, 8, "PGD"),
                            targetMessage(C, 0, 0, 2, 1, 0.6, 8, "FGSM"),
                            targetMessage(C, 0, 0, 0, 0, 0.99, 8, "PGD"),
                            targetMessage(C, 0, 2, 2, 2, 0.9, 8, "PGD")]));
"""
    hit, miss, own, already = json.loads(subprocess.run(
        ["node", "--input-type=module", "-"], input=script, capture_output=True, text=True,
        check=True).stdout)
    assert "bird" in hit and "97%" in hit and "PGD" in hit and "not" not in hit
    assert "not" in miss and "dog" in miss and "FGSM" in miss
    assert "true class" in own and "now says" not in own
    assert "already" in already and "now says" not in already


def test_lab_has_fgsm_pgd_and_aim_controls():
    html = (SITE / "index.html").read_text()
    for needle in ('id="fgsm"', 'id="pgd"', '<select id="aim"', '<label for="aim"'):
        assert needle in html


def test_pgd_shows_busy_state_and_coalesces_slider_runs():
    js = (SITE / "lab.js").read_text()
    assert "aria-busy" in js and "clearTimeout" in js


def test_lab_offers_the_robust_network():
    html, js = (SITE / "index.html").read_text(), (SITE / "lab.js").read_text()
    build = (SITE.parent / "scripts" / "build_site.py").read_text()
    assert '<select id="net"' in html and '<label for="net"' in html
    assert "data/pgd_s0.json" in js and '"pgd"' in build


def test_lab_starts_on_the_network_the_menu_shows():
    # browsers can restore a <select> on reload: the network must follow the menu, not a default
    js = (SITE / "lab.js").read_text()
    assert 'let params = nets[$("net").value]' in js
