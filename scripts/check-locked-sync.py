"""Negative control: a stale manifest must not silently update its lock."""
import pathlib
import subprocess
import tempfile

root=pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as d:
    d=pathlib.Path(d)
    original=(root/"uv.lock").read_bytes()
    (d/"uv.lock").write_bytes(original)
    manifest=(root/"pyproject.toml").read_text()
    # A project version change requires a different local package entry.
    import re
    changed,n=re.subn(r'^version = "[^"]+"$', 'version = "999.0.0"',manifest,count=1,flags=re.M)
    assert n==1
    (d/"pyproject.toml").write_text(changed)
    p=subprocess.run(["uv","sync","--locked","--offline","--no-install-project","--python","3.13.13"],cwd=d,capture_output=True,text=True)
    assert p.returncode!=0,"stale lock unexpectedly accepted"
    assert "lockfile" in p.stderr.lower() and ("locked" in p.stderr.lower() or "needs to be updated" in p.stderr.lower()),p.stderr
    assert (d/"uv.lock").read_bytes()==original,"locked sync rewrote stale lock"
    print("Stale lock rejected without modifying its bytes")
