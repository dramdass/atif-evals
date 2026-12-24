"""Loopback review-server request checks and private atomic writes."""
from __future__ import annotations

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
