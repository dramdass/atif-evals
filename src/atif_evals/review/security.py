"""Loopback review-server request checks and private atomic writes."""
from __future__ import annotations

import base64
import hashlib
import re
import json
import os
import secrets
import stat
import tempfile
from pathlib import Path

from .. import atif

loads_strict_json = atif.loads_strict_json


def open_private_dir(path: Path) -> int:
    """Ensure path is a non-symlink directory with mode 0o700 and return its open dir_fd."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("review data directory must not be a symlink")
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    if not (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")):
        raise ValueError("secure review directory requires POSIX directory opens")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"review data directory must not be a symlink: {exc}") from exc
    try:
        os.fchmod(fd, 0o700)
    except OSError as exc:
        os.close(fd)
        raise ValueError(f"unable to enforce private permissions on review data directory: {exc}") from exc
    return fd


def local_request(handler, *, write=False) -> bool:
    client = getattr(handler, "client_address", None)
    if client and client[0] not in ("127.0.0.1", "::1"):
        return False
    port = handler.server.server_address[1]
    hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
    if port == 80:
        hosts.update({"localhost", "127.0.0.1"})
    host = handler.headers.get("Host", "").strip().lower()
    if host not in hosts:
        return False
    expected_origin = f"http://{host}"
    origin = handler.headers.get("Origin")
    if origin is not None and origin.strip().lower() != expected_origin:
        return False
    fetch_site = handler.headers.get("Sec-Fetch-Site")
    if fetch_site is not None:
        site = fetch_site.strip().lower()
        if write:
            if site != "same-origin":
                return False
        elif site not in ("same-origin", "none"):
            return False
    if write:
        has_fetch_meta = any(
            handler.headers.get(h) is not None
            for h in ("Sec-Fetch-Site", "Sec-Fetch-Mode", "Sec-Fetch-Dest")
        )
        if has_fetch_meta and origin is None:
            return False
        referer = handler.headers.get("Referer")
        if referer is not None:
            ref = referer.strip().lower()
            if ref != expected_origin and not ref.startswith(expected_origin + "/"):
                return False
    return True


def write_private_json(path: Path, obj, *, indent=1, sort_keys: bool = False, dir_fd: int | None = None) -> None:
    payload = (json.dumps(obj, indent=indent, sort_keys=sort_keys, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    if dir_fd is not None:
        fname = Path(path).name
        try:
            st = os.lstat(fname, dir_fd=dir_fd)
            if stat.S_ISLNK(st.st_mode):
                raise OSError("refusing to overwrite symlink")
        except FileNotFoundError:
            pass
        fd: int | None = None
        tmp_name: str | None = None
        for _ in range(16):
            candidate = f".tmp-{secrets.token_hex(8)}"
            try:
                fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dir_fd)
                tmp_name = candidate
                break
            except FileExistsError:
                continue
        if fd is None or tmp_name is None:
            raise OSError("unable to allocate temporary review file")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as file:
                fd = None
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            os.replace(tmp_name, fname, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            tmp_name = None
        finally:
            if fd is not None:
                os.close(fd)
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name, dir_fd=dir_fd)
                except OSError:
                    pass
        return
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as file:
            fd = None
            file.write(payload)
        os.replace(name, path)
    finally:
        if fd is not None:
            os.close(fd)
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
