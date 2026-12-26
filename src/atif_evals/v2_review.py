"""Opt-in, review-only projection from the official ATIF 2.0.0 SDK.

Never auto-discover, hydrate child prefixes, attach rewards or grade a v2 stream.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Trajectory

from .atif import AtifError, read_regular_bytes

SDK_VERSION = "2.0.0"
MAX_BYTES = 64 * 1024 * 1024


def _read_source(source: Path) -> bytes:
    try:
        return read_regular_bytes(Path(source), MAX_BYTES)
    except AtifError as exc:
        if "exceeds" in str(exc):
            raise AtifError("v2 review input exceeds 64 MiB") from exc
        raise AtifError("v2 review requires one regular local file") from exc


def project(source: Path, trajectory_id: str) -> Trajectory:
    try:
        import atif as sdk
        from atif.codec import loads
        from atif.consolidation import consolidate
        from atif.migration import downgrade_to_v1
        from atif.validation import validate_document
        from atif.v2.documents import AtifEventsDocument, AtifTrajectoriesDocument
    except ImportError as exc:
        raise AtifError("v2 review requires the official ATIF 2.0.0 SDK; see docs/v2-review.md") from exc
    if sdk.__version__ != SDK_VERSION:
        raise AtifError("v2 review requires official SDK version 2.0.0")
    source = Path(source)
    raw = _read_source(source)
    try:
        findings = []
        doc = loads(raw, unknown="error", on_finding=findings.append)
        if not isinstance(doc, (AtifEventsDocument, AtifTrajectoriesDocument)):
            raise AtifError("v2 review requires a native ATIF v2 document")
        findings.extend(validate_document(doc))
        if isinstance(doc, AtifEventsDocument):
            doc = consolidate(doc, on_finding=findings.append)
            findings.extend(validate_document(doc))
        if any(str(f.severity) != "INFO" for f in findings):
            codes = ", ".join(sorted({f.rule_id for f in findings if str(f.severity) != "INFO"}))
            raise AtifError(f"v2 review rejected reader, validation or consolidation findings: {codes}")
        selected = [row for row in doc.trajectories if row.trajectory_id == trajectory_id]
        if len(selected) != 1:
            raise AtifError("v2 review requires exactly one explicitly selected trajectory")
        row = selected[0]
        if row.trajectory.parent_trajectory_id is not None or row.trajectory.parent_steps_excluded:
            raise AtifError("v2 review rejects child or inherited-prefix trajectories")
        if row.trajectory.status != "completed":
            raise AtifError("v2 review requires a completed trajectory; status is not a verifier outcome")
        losses = []
        rows = downgrade_to_v1(doc, trajectory_id=trajectory_id, on_finding=losses.append)
        if len(rows) != 1 or len(rows[0].steps) != len(row.steps):
            raise AtifError("v2 review rejects split or hydrated projections")
        if any(str(f.severity) == "ERROR" for f in losses):
            raise AtifError("v2 review downgrade reported errors")
        data = rows[0].model_dump(mode="json", exclude_none=True)
        identity = hashlib.sha256(json.dumps([row.session_id, row.trajectory_id], separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        data["trajectory_id"] = "v2-review-" + identity
        # Do not import any reward, verifier outcome or arbitrary upstream extra.
        data["extra"] = {
            "partial_capture": True,
            "capture_kind": "v2-review-projection",
            "v2_source_sha256": hashlib.sha256(raw).hexdigest(),
            "v2_session_id": row.session_id,
            "v2_trajectory_id": row.trajectory_id,
            "v2_sdk_version": SDK_VERSION,
            "v2_downgrade_findings": sorted({f.rule_id for f in losses}),
            "v2_downgrade_finding_count": len(losses),
        }
        return Trajectory.model_validate(data)
    except AtifError:
        raise
    except Exception as exc:
        # SDK errors may contain raw input; emit only the exception class.
        raise AtifError(f"v2 review could not validate or project input ({type(exc).__name__})") from exc


def write_projection(source: Path, trajectory_id: str, output: Path) -> Path:
    t = project(source, trajectory_id)
    output = Path(output)
    if output.suffix != ".json" or output.is_symlink():
        raise AtifError("v2 review output must be a new .json file")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd: int | None = None
    try:
        fd = os.open(output, flags, 0o600)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = None
            handle.write(json.dumps(t.model_dump(mode="json", exclude_none=True), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    except OSError as exc:
        raise AtifError("v2 review output could not be created exclusively") from exc
    finally:
        if fd is not None:
            os.close(fd)
    return output
