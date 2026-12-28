"""Convert agent logs to ATIF files."""
from __future__ import annotations

import json
import os
import secrets
import stat
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Trajectory

from .. import atif
from . import harbor_agents, harbor_job, inspect_log, interaction, openai_chat, otel

FORMATS = {**harbor_agents.FORMATS, "openai-chat": openai_chat.convert,
           "inspect-log": inspect_log.convert, "otel": otel.convert, "harbor-job": harbor_job.convert,
           "gemini-session": interaction.gemini, "antigravity-transcript": interaction.antigravity,
           "claude-history": interaction.claude_history, "atif": lambda src: [atif.load(src)]}


def _with_prompt(t: Trajectory, prompt: str) -> Trajectory:
    data = t.model_dump(mode="json", exclude_none=True)
    data["steps"] = [{"step_id": 1, "source": "user", "message": prompt}] + data["steps"]
    for i, s in enumerate(data["steps"], 1):
        s["step_id"] = i
    return Trajectory.model_validate(data)


def iter_trajectories(src: Path, fmt: str, prompt: str | None = None,
                      task_id: str | None = None):
    """Normalize to validated ATIF models in memory, without writing raw trace files."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; known: {', '.join(sorted(FORMATS))}")
    seen = set()
    for t in FORMATS[fmt](Path(src)):
        tid = atif.traj_id(t, Path(src))
        if tid in seen:
            raise ValueError("duplicate trajectory ID in conversion")
        seen.add(tid)
        if prompt is not None:
            t = _with_prompt(t, prompt)
        if task_id is not None:
            t.extra = {**(t.extra or {}), "task_id": task_id}
        yield t


def _open_out_dir(out_dir: Path) -> int:
    out_dir = Path(out_dir)
    if out_dir.is_symlink():
        raise ValueError("refusing to write trajectories into a symlink directory")
    if out_dir.parent and not out_dir.parent.exists():
        out_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(out_dir)
    except FileExistsError:
        pass
    if not (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")):
        raise ValueError("secure trajectory output requires POSIX directory opens")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        return os.open(out_dir, flags)
    except OSError as exc:
        raise ValueError(f"output directory must be a local non-symlink directory: {exc}") from exc


def _write_atomic(dir_fd: int, filename: str, payload: bytes) -> None:
    try:
        st = os.lstat(filename, dir_fd=dir_fd)
        if stat.S_ISLNK(st.st_mode):
            raise ValueError("refusing to write a trajectory through a symlink")
    except FileNotFoundError:
        pass
    fd: int | None = None
    tmp_name: str | None = None
    for _ in range(16):
        # No .json suffix: load_dir must not read a file left by a killed conversion.
        candidate = f".tmp-{secrets.token_hex(8)}"
        try:
            fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dir_fd)
            tmp_name = candidate
            break
        except FileExistsError:
            continue
    if fd is None or tmp_name is None:
        raise OSError("unable to allocate temporary output file")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = None
            handle.write(payload)
        os.replace(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = None
    finally:
        if fd is not None:
            os.close(fd)
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass


def _inode(dir_fd: int, filename: str) -> tuple[int, int] | None:
    try:
        st = os.lstat(filename, dir_fd=dir_fd)
    except FileNotFoundError:
        return None
    return st.st_dev, st.st_ino


def convert(src: Path, fmt: str, out_dir: Path, prompt: str | None = None,
            task_id: str | None = None) -> list[Path]:
    out_dir = Path(out_dir)
    dir_fd = _open_out_dir(out_dir)
    written = []
    seen = set()
    inodes: set[tuple[int, int]] = set()
    try:
        for t in iter_trajectories(src, fmt, prompt, task_id):
            tid = atif.traj_id(t, Path(src))
            if not tid or tid in {".", ".."} or any(c in tid for c in ("/", "\\", "\x00")):
                raise ValueError("unsafe trajectory ID for output filename")
            if tid in seen:
                raise ValueError("duplicate trajectory ID in conversion")
            seen.add(tid)
            fname = f"{tid}.json"
            payload = (
                json.dumps(t.model_dump(mode="json", exclude_none=True), indent=2, ensure_ascii=False, allow_nan=False)
                + "\n"
            ).encode("utf-8")
            # load_dir refuses a whole directory over one oversized file, so never write one.
            if len(payload) > atif.MAX_BYTES:
                raise ValueError(f"trajectory {tid!r} is {len(payload)} bytes as ATIF; the limit is {atif.MAX_BYTES}")
            # On a case-insensitive filesystem "Run" and "run" are the same file.
            if _inode(dir_fd, fname) in inodes:
                raise ValueError(f"trajectory ID {tid!r} names the same file as another trajectory in this conversion")
            _write_atomic(dir_fd, fname, payload)
            atif.load(Path(fname), dir_fd=dir_fd)
            inodes.add(_inode(dir_fd, fname))
            written.append(out_dir / fname)
    finally:
        os.close(dir_fd)
    return written
