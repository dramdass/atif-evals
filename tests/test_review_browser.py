"""Optional actual-browser smoke of the local review page under its CSP."""
import os
import subprocess

import pytest

from test_review_server import srv


def test_bundled_script_runs_under_csp(srv, tmp_path):
    chrome = os.environ.get("CHROME_BIN")
    if not chrome:
        pytest.skip("Set CHROME_BIN to a local Chrome executable for the browser smoke")
    base, _ = srv
    result = subprocess.run(
        [chrome, "--headless=new", "--disable-gpu", "--no-first-run",
         "--disable-background-networking", "--disable-sync", "--disable-extensions",
         "--no-default-browser-check", "--no-sandbox",
         f"--user-data-dir={tmp_path / 'chrome'}", "--virtual-time-budget=3000",
         "--dump-dom", base],
        capture_output=True, text=True, timeout=35,
    )
    assert result.returncode == 0, result.stderr[-1000:]
    # These rendered data are absent from the static HTML and prove the
    # hash-pinned script executed and fetched the real loopback server.
    assert "<h1>r1</h1>" in result.stdout
    assert "model-deployment*.yaml" in result.stdout
    assert "1 notes · 1/3 traces" in result.stdout
