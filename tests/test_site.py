from pathlib import Path

SITE = Path(__file__).parents[1] / "site"


def test_photo_grid_is_plain_buttons():
    # a listbox needs arrow-key handling; plain toggle buttons work with Tab, Enter and Space
    html, js = (SITE / "index.html").read_text(), (SITE / "lab.js").read_text()
    assert 'role="listbox"' not in html and '"option"' not in js
    assert "aria-pressed" in js
