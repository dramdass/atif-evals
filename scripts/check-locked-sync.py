"""Negative control: a stale manifest must not silently update its lock.

Use a dependency-free project so even an empty metadata cache can verify
this guard. The main CI install separately checks the real project lock.
"""
import pathlib
import subprocess
import tempfile

with tempfile.TemporaryDirectory() as d:
    d=pathlib.Path(d)
    manifest='[project]\nname = "lock-negative-control"\nversion = "1.0.0"\nrequires-python = ">=3.13"\ndependencies = []\n'
    (d/"pyproject.toml").write_text(manifest)
    subprocess.run(["uv","lock","--offline","--python","3.13.13"],cwd=d,check=True,capture_output=True)
    original=(d/"uv.lock").read_bytes()
    (d/"pyproject.toml").write_text(manifest.replace('1.0.0','2.0.0'))
    p=subprocess.run(["uv","sync","--locked","--offline","--no-install-project","--python","3.13.13"],cwd=d,capture_output=True,text=True)
    assert p.returncode!=0,"stale lock unexpectedly accepted"
    assert "lockfile" in p.stderr.lower() and ("locked" in p.stderr.lower() or "needs to be updated" in p.stderr.lower()),p.stderr
    assert (d/"uv.lock").read_bytes()==original,"locked sync rewrote stale lock"
    print("Stale lock rejected without modifying its bytes")
