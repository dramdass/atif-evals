"""Write an Inspect task, its dataset and its splits from ATIF files and labels."""
from __future__ import annotations

import json
import os
import secrets
import stat
from pathlib import Path

from . import __version__, atif, labels, splits

TEMPLATE = Path(__file__).parent / "templates" / "task.py.tmpl"


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def _safe_filename_id(tid: str) -> str:
    if not tid or tid in {".", ".."} or any(c in tid for c in ("/", "\\", "\x00")):
        raise atif.AtifError(f"unsafe trajectory ID for materialized file: {tid!r}")
    return tid


def _open_trajectories_dir(out: Path) -> int:
    traj_dir = out / "trajectories"
    if traj_dir.is_symlink():
        raise atif.AtifError(f"{traj_dir}: trajectories directory must not be a symlink")
    try:
        os.mkdir(traj_dir, 0o700)
    except FileExistsError:
        pass
    if not (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")):
        raise atif.AtifError("secure materialized output requires POSIX directory opens")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        fd = os.open(traj_dir, flags)
    except OSError as exc:
        raise atif.AtifError(f"{traj_dir}: {exc}") from exc
    try:
        os.fchmod(fd, 0o700)
    except OSError as exc:
        os.close(fd)
        raise atif.AtifError(f"{traj_dir}: {exc}") from exc
    return fd


def _materialize(traj_dir: Path, traj_fd: int, tid: str, t) -> str:
    safe_tid = _safe_filename_id(tid)
    filename = f"{safe_tid}.json"
    try:
        st = os.lstat(filename, dir_fd=traj_fd)
        if stat.S_ISLNK(st.st_mode):
            raise atif.AtifError(f"{traj_dir / filename}: refusing to overwrite symlink")
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise atif.AtifError(f"{traj_dir / filename}: {exc}") from exc

    payload = (
        json.dumps(t.model_dump(mode="json", exclude_none=True), indent=2, sort_keys=True,
                   ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")

    fd: int | None = None
    tmp_name: str | None = None
    for _ in range(16):
        candidate = f".tmp-{secrets.token_hex(8)}.json"
        try:
            fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=traj_fd)
            tmp_name = candidate
            break
        except FileExistsError:
            continue
        except OSError as exc:
            raise atif.AtifError(f"{traj_dir}: {exc}") from exc
    if fd is None or tmp_name is None:
        raise atif.AtifError(f"{traj_dir}: unable to allocate temporary trajectory file")

    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = None
            handle.write(payload)
        os.replace(tmp_name, filename, src_dir_fd=traj_fd, dst_dir_fd=traj_fd)
        tmp_name = None
    except BaseException as exc:
        if fd is not None:
            os.close(fd)
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=traj_fd)
            except OSError:
                pass
        if isinstance(exc, OSError):
            raise atif.AtifError(f"{traj_dir / filename}: {exc}") from exc
        raise

    loaded = atif.load(Path(filename), dir_fd=traj_fd)
    if atif.trajectory_digest(loaded) != atif.trajectory_digest(t):
        raise atif.AtifError(f"{traj_dir / filename}: materialized trajectory digest mismatch")
    return f"trajectories/{filename}"


def build(atif_dir: Path, labels_dir: Path, out: Path, seed: str = splits.SEED) -> None:
    out = Path(out)
    (out / "checks").mkdir(parents=True, exist_ok=True)
    (out / "prompts").mkdir(exist_ok=True)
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
    traj_fd: int | None = None
    rows = []
    try:
        for tid in sorted(trajs):
            p, t = trajs[tid]
            target = {m: ("fail" if v else "pass") for m, v in sorted(matrix[tid].items()) if v is not None}
            digest = atif.trajectory_digest(t)
            resolved_p = Path(p).resolve()
            if resolved_p.is_relative_to(allowed_root):
                traj_ref = os.path.relpath(resolved_p, out_resolved)
            else:
                if traj_fd is None:
                    traj_fd = _open_trajectories_dir(out)
                traj_ref = _materialize(traj_dir, traj_fd, tid, t)
            rows.append({"id": tid, "input": atif.first_user_text(t) or "",
                         "target": json.dumps(target, sort_keys=True),
                         "metadata": {"trajectory": traj_ref,
                                      "trajectory_sha256": digest,
                                      "task_id": tasks[tid], "split": split_of[tasks[tid]]}})
    finally:
        if traj_fd is not None:
            os.close(traj_fd)
    (out / "dataset.jsonl").write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))
    _dump(out / "splits.json", {"atif_evals_version": __version__, "seed": seed,
                                "fractions": splits.FRACTIONS, "tasks": split_of})
    _dump(out / "modes.json", {"atif_evals_version": __version__,
                               "modes": [{"name": p.name, "description": p.description} for p in ls.patterns]})
    (out / "task.py").write_text(TEMPLATE.read_text().replace("{version}", __version__))
