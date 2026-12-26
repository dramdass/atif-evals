"""Review labels: notes anchored in ATIF trajectories, grouped into failure modes."""
from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ValidationError

from . import atif

SCHEMA_VERSION = 1


class LabelError(Exception):
    pass


class Annotation(BaseModel):
    id: str
    trajectory_id: str
    step_id: int
    field: str
    start: int
    end: int
    quote: str
    note: str = ""
    by: str | None = None


class Pattern(BaseModel):
    name: str
    description: str = ""
    annotation_ids: list[str] = []
    checked: list[str] = []


class LabelSet(BaseModel):
    annotations: list[Annotation]
    patterns: list[Pattern]


def _read(path: Path, key: str, *, dir_fd: int | None = None) -> list:
    try:
        raw = atif.read_regular_bytes(path, dir_fd=dir_fd)
        doc = atif.loads_strict_json(raw)
    except (atif.AtifError, OSError, UnicodeDecodeError, ValueError) as e:
        raise LabelError(f"{path}: {e}") from e
    if not isinstance(doc, dict) or type(doc.get("schema_version")) is not int or doc.get("schema_version") != SCHEMA_VERSION:
        raise LabelError(f"{path}: needs \"schema_version\": {SCHEMA_VERSION}")
    return doc.get(key, [])


def validate_mode_name(name: str) -> None:
    """A mode selects an implementation file by basename, never by path."""
    if not isinstance(name, str) or not name.strip() or name in (".", "..") or any(c in name for c in ("/", "\\", "\0")):
        raise ValueError("invalid mode name: expected a single filename component")


def load_labels(d: Path) -> LabelSet:
    d = Path(d)
    try:
        dir_fd = atif.open_dir_nofollow(d)
    except atif.AtifError as e:
        raise LabelError(str(e)) from e
    try:
        ls = LabelSet(annotations=_read(Path("annotations.json"), "annotations", dir_fd=dir_fd),
                        patterns=_read(Path("patterns.json"), "patterns", dir_fd=dir_fd))
    except ValidationError as e:
        raise LabelError(f"{d}: {e}") from e
    finally:
        os.close(dir_fd)
    ids = [a.id for a in ls.annotations]
    for a in ls.annotations:
        if not atif.is_valid_field(a.field):
            raise LabelError(f"invalid annotation field {a.field!r}")
    names = [p.name for p in ls.patterns]
    try:
        for name in names:
            validate_mode_name(name)
    except ValueError as e:
        raise LabelError(str(e)) from e
    if len(set(ids)) != len(ids):
        raise LabelError("duplicate annotation IDs")
    if len(set(names)) != len(names):
        raise LabelError("duplicate failure mode names")
    known = set(ids)
    for p in ls.patterns:
        if set(p.annotation_ids) - known:
            raise LabelError(f"failure mode {p.name!r} references missing annotation IDs")
    return ls


def _place(a: Annotation, t) -> Annotation | None:
    """Return the annotation with an anchor that resolves to its quote, or None."""
    if not atif.is_valid_field(a.field):
        return None
    by_id = {s.step_id: s for s in t.steps}
    step = by_id.get(a.step_id)
    if step is not None:
        try:
            text = atif.field_text(step, a.field)
        except (KeyError, IndexError, AttributeError):
            text = None
        if text is not None:
            if text[a.start:a.end] == a.quote:
                return a
            i = text.find(a.quote)
            if i >= 0:
                return a.model_copy(update={"start": i, "end": i + len(a.quote)})
    for s in t.steps:
        for f in atif.string_fields(s):
            i = atif.field_text(s, f).find(a.quote)
            if i >= 0:
                return a.model_copy(update={"step_id": s.step_id, "field": f, "start": i, "end": i + len(a.quote)})
    return None


def resolve(ls: LabelSet, trajs: dict) -> tuple[list[Annotation], list[Annotation]]:
    placed, unplaced = [], []
    for a in ls.annotations:
        p = _place(a, trajs[a.trajectory_id][1]) if a.trajectory_id in trajs and a.quote else None
        (placed if p else unplaced).append(p or a)
    return placed, unplaced


def label_matrix(ls: LabelSet, placed: list[Annotation], trajs: dict) -> dict[str, dict[str, bool | None]]:
    """trajectory id -> mode -> True (failure present), False (checked, no note) or None (unlabeled)."""
    on = {a.id: a.trajectory_id for a in placed}
    unresolved = {a.id: a.trajectory_id for a in ls.annotations if a.id not in on}
    out: dict[str, dict[str, bool | None]] = {tid: {} for tid in trajs}
    for p in ls.patterns:
        hit = {on[i] for i in p.annotation_ids if i in on}
        # A positive whose evidence disappeared cannot become a verified negative.
        uncertain = {unresolved[i] for i in p.annotation_ids if i in unresolved}
        checked = set(p.checked) - uncertain
        for tid in trajs:
            out[tid][p.name] = True if tid in hit else (False if tid in checked else None)
    return out


def counts(matrix: dict[str, dict[str, bool | None]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for modes in matrix.values():
        for m, v in modes.items():
            c = out.setdefault(m, {"positive": 0, "negative": 0, "unlabeled": 0})
            c["positive" if v is True else "negative" if v is False else "unlabeled"] += 1
    return out
