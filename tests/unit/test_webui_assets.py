"""The new shell's assets must stay internally consistent.

The shell is plain HTML/JS served from ``harness/webui``. There is no bundler
and no build step, so a renamed panel, a missing script tag or a page without a
section fails silently in the browser. This test catches those cases and runs
``node --check`` on every shell script (skipped when node is unavailable).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "harness" / "webui"
HTML = ROOT / "index.html"
NODE = shutil.which("node")


def _html() -> str:
    return HTML.read_text(encoding="utf-8")


def test_every_nav_page_has_a_section():
    pages = set(re.findall(r'data-page="([a-z0-9-]+)"', _html()))
    sections = set(re.findall(r'id="page-([a-z0-9-]+)"', _html()))
    assert pages, "no data-page buttons found"
    assert pages <= sections, f"nav pages without sections: {sorted(pages - sections)}"


def test_every_local_asset_exists():
    assets = re.findall(
        r'(?:src|href)="/([^"?]+\.(?:js|css|svg|png|jpe?g|woff2?))', _html())
    assert assets, "no local assets found"
    missing = [asset for asset in assets if not (ROOT / asset).is_file()]
    assert not missing, f"missing shell assets: {missing}"


def test_hash_router_covers_every_nav_page():
    """Deep links must not drift from the nav; derive the list from the DOM."""
    script = (ROOT / "app.js").read_text(encoding="utf-8")
    assert 'const pageNames = [' not in script
    assert 'querySelectorAll("#nav [data-page]")' in script


def test_the_suggestions_inbox_is_removed():
    html = _html()
    assert 'data-page="suggestions"' not in html
    assert "suggestions_panel.js" not in html
    assert not (ROOT / "suggestions_panel.js").exists()
    assert not (ROOT / "suggestions_panel.css").exists()
    assert "/api/hive_build/suggestions" not in (
        ROOT / "dev_server.py").read_text(encoding="utf-8")


def test_models_page_mounts_the_library_and_serving_panels():
    html = _html()
    assert 'id="library-panel"' in html
    assert 'id="serving-panel"' in html
    assert "/serving_panel.js" in html
    app = (ROOT / "app.js").read_text(encoding="utf-8")
    assert "async function mountServingPanel()" in app
    assert "mountServingPanel()" in app
    panel = (ROOT / "serving_panel.js").read_text(encoding="utf-8")
    assert "/residency/audit" in panel
    assert "alias.failover" in panel


@pytest.mark.skipif(NODE is None, reason="node not installed")
@pytest.mark.parametrize("path", sorted(ROOT.glob("*.js")), ids=lambda p: p.name)
def test_shell_javascript_is_syntactically_valid(path: Path):
    proc = subprocess.run(
        [NODE, "--check", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{path.name}: {proc.stderr or proc.stdout}"
