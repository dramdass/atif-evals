"""Write an Inspect task, its dataset and its splits from ATIF files and labels."""
from __future__ import annotations

import json
import os
import secrets
import stat
from pathlib import Path

from . import __version__, atif, labels, splits

TEMPLATE = Path(__file__).parent / "templates" / "task.py.tmpl"


def _safe_filename_id(tid: str) -> str:
    if not tid or tid in {".", ".."} or any(c in tid for c in ("/", "\\", "\x00")):
        raise atif.AtifError(f"unsafe trajectory ID for materialized file: {tid!r}")
    return tid


def _open_out_dir(out: Path) -> int:
    out = Path(out)
    if out.is_symlink():
        raise atif.AtifError(f"{out}: output directory must not be a symlink")
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(out)
    except FileExistsError:
        pass
    return atif.open_dir_nofollow(out)


def _ensure_subdir_nofollow(parent_fd: int, name: str, label: Path, *, mode: int | None = None) -> int:
    try:
        st = os.lstat(name, dir_fd=parent_fd)
        if stat.S_ISLNK(st.st_mode):
            raise atif.AtifError(f"{label}: directory must not be a symlink")
    except FileNotFoundError:
        try:
            if mode is not None:
                os.mkdir(name, mode, dir_fd=parent_fd)
            else:
                os.mkdir(name, dir_fd=parent_fd)
        except FileExistsError:
            pass
    except OSError as exc:
        raise atif.AtifError(f"{label}: {exc}") from exc
    fd = atif.open_dir_nofollow(name, dir_fd=parent_fd)
    if mode is not None:
        try:
            os.fchmod(fd, mode)
        except OSError as exc:
            os.close(fd)
            raise atif.AtifError(f"{label}: {exc}") from exc
    return fd


def _write_atomic_bytes(dir_fd: int, filename: str, payload: bytes, *, dir_label: Path) -> None:
    try:
        st = os.lstat(filename, dir_fd=dir_fd)
        if stat.S_ISLNK(st.st_mode):
            raise atif.AtifError(f"{dir_label / filename}: refusing to overwrite symlink")
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise atif.AtifError(f"{dir_label / filename}: {exc}") from exc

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
        except OSError as exc:
            raise atif.AtifError(f"{dir_label}: {exc}") from exc
    if fd is None or tmp_name is None:
        raise atif.AtifError(f"{dir_label}: unable to allocate temporary output file")

    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = None
            handle.write(payload)
        os.replace(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = None
    except BaseException as exc:
        if fd is not None:
            os.close(fd)
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        if isinstance(exc, OSError):
            raise atif.AtifError(f"{dir_label / filename}: {exc}") from exc
        raise


def _dump_fd(out_fd: int, out_dir: Path, filename: str, obj) -> None:
    payload = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    _write_atomic_bytes(out_fd, filename, payload, dir_label=out_dir)


def _materialize(traj_dir: Path, traj_fd: int, tid: str, t) -> str:
    safe_tid = _safe_filename_id(tid)
    filename = f"{safe_tid}.json"
    payload = (
        json.dumps(t.model_dump(mode="json", exclude_none=True), indent=2, sort_keys=True,
                   ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    _write_atomic_bytes(traj_fd, filename, payload, dir_label=traj_dir)
    loaded = atif.load(Path(filename), dir_fd=traj_fd)
    if atif.trajectory_digest(loaded) != atif.trajectory_digest(t):
        raise atif.AtifError(f"{traj_dir / filename}: materialized trajectory digest mismatch")
    return f"trajectories/{filename}"


def build(atif_dir: Path, labels_dir: Path, out: Path, seed: str = splits.SEED) -> None:
    out = Path(out)
    out_fd = _open_out_dir(out)
    traj_fd: int | None = None
    try:
        os.close(_ensure_subdir_nofollow(out_fd, "checks", out / "checks"))
        os.close(_ensure_subdir_nofollow(out_fd, "prompts", out / "prompts"))
        trajs = atif.load_dir(atif_dir)
        for _, t in trajs.values():
            atif.require_complete_capture(t)
        ls = labels.load_labels(labels_dir)
        placed, unplaced = labels.resolve(ls, trajs)
        if unplaced:
            raise labels.LabelError("notes whose quote isn't in the trajectory: " + ", ".join(u.id for u in unplaced))
        matrix = labels.label_matrix(ls, placed, trajs)
        tasks = {tid: atif.task_id(t, p) for tid, (p, t) in trajs.items()}
        split_of = splits.assign(sorted(set(tasks.values())), seed)
        out_resolved = out.resolve()
        allowed_root = out_resolved.parent
        traj_dir = out / "trajectories"
        rows = []
        for tid in sorted(trajs):
            p, t = trajs[tid]
            target = {m: ("fail" if v else "pass") for m, v in sorted(matrix[tid].items()) if v is not None}
            digest = atif.trajectory_digest(t)
            resolved_p = Path(p).resolve()
            if resolved_p.is_relative_to(allowed_root):
                traj_ref = os.path.relpath(resolved_p, out_resolved)
            else:
                if traj_fd is None:
                    traj_fd = _ensure_subdir_nofollow(out_fd, "trajectories", traj_dir, mode=0o700)
                traj_ref = _materialize(traj_dir, traj_fd, tid, t)
            rows.append({"id": tid, "input": atif.first_user_text(t) or "",
                         "target": json.dumps(target, sort_keys=True, allow_nan=False),
                         "metadata": {"trajectory": traj_ref,
                                      "trajectory_sha256": digest,
                                      "task_id": tasks[tid], "split": split_of[tasks[tid]]}})
        ds_payload = "".join(
            json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n" for r in rows
        ).encode("utf-8")
        _write_atomic_bytes(out_fd, "dataset.jsonl", ds_payload, dir_label=out)
        _dump_fd(out_fd, out, "splits.json", {"atif_evals_version": __version__, "seed": seed,
                                              "fractions": splits.FRACTIONS, "tasks": split_of})
        _dump_fd(out_fd, out, "modes.json", {"atif_evals_version": __version__,
                                             "modes": [{"name": p.name, "description": p.description} for p in ls.patterns]})
        task_payload = TEMPLATE.read_text(encoding="utf-8").replace("{version}", __version__).encode("utf-8")
        _write_atomic_bytes(out_fd, "task.py", task_payload, dir_label=out)
    finally:
        if traj_fd is not None:
            os.close(traj_fd)
        os.close(out_fd)
