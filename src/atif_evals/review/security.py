"""Loopback review-server request checks and private atomic writes."""
from __future__ import annotations

import base64
import hashlib
import re
import json
import os
import tempfile
from pathlib import Path


def local_request(handler, *, write=False) -> bool:
    port = handler.server.server_address[1]
    hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
    if port == 80:
        hosts.update({"localhost", "127.0.0.1"})
    host = handler.headers.get("Host", "").lower()
    if host not in hosts:
        return False
    origin = handler.headers.get("Origin")
    if origin is not None and origin.lower() not in {f"http://{h}" for h in hosts}:
        return False
    return True


def write_private_json(path: Path, obj, *, indent=1) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w") as file:
            json.dump(obj, file, indent=indent, ensure_ascii=False)
            file.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)

def review_headers(handler, html: bytes) -> None:
    """Permit only bundled inline scripts; block remote resources and framing."""
    scripts = re.findall(rb"<script>(.*?)</script>", html, flags=re.DOTALL)
    hashes = " ".join("'sha256-" + base64.b64encode(hashlib.sha256(script).digest()).decode() + "'"
                      for script in scripts)
    handler.send_header("Content-Security-Policy",
                        "default-src 'none'; script-src " + (hashes or "'none'") +
                        "; style-src 'unsafe-inline'; connect-src 'self'; "
                        "img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("Referrer-Policy", "no-referrer")
