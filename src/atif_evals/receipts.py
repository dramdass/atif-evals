"""Strict local join of partial decision captures and trusted verifier receipts.

This does not authenticate the verifier or grade complete trajectories.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

from harbor.models.trajectories import Trajectory
from pydantic import ValidationError

SCHEMA = "atif-decision-receipts/v1"
DIGEST = "sha256-python-canonical-json-v1"
MAX_TRACES = 10000
MAX_TRACE_BYTES = 2 * 1024 * 1024
MAX_RECEIPT_BYTES = 8 * 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}", re.ASCII)


class ReceiptError(ValueError):
    """Fail-closed, content-free diagnostic."""


def require(ok, message):
    if not ok:
        raise ReceiptError(message)


def is_digest(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def raw_digest(obj):
    """Versioned raw JSON digest; not the normalized ATIF trajectory digest."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode("utf-8")).hexdigest()


def read_bounded(path, limit):
    path = Path(path)
    require(not path.is_symlink() and path.is_file(), "expected a regular local file")
    try:
        with path.open("rb") as f:
            data = f.read(limit+1)
    except OSError:
        raise ReceiptError("unable to read local input") from None
    require(len(data)<=limit, "input exceeds size limit")
    return data


def strict_json(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            require(key not in out, "duplicate JSON member")
            out[key] = value
        return out

    def number(text):
        value = float(text)
        require(math.isfinite(value), "nonfinite JSON number")
        return value

    def constant(_):
        raise ReceiptError("nonfinite JSON number")

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs,
                          parse_float=number, parse_constant=constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError, OverflowError, ValueError):
        raise ReceiptError("invalid strict JSON input") from None


def load_receipt_file(path, expected_sha256):
    require(is_digest(expected_sha256), "expected separately trusted receipt-file SHA-256")
    raw = read_bounded(path, MAX_RECEIPT_BYTES)
    require(hashlib.sha256(raw).hexdigest()==expected_sha256, "receipt file digest mismatch")
    doc = strict_json(raw)
    require(isinstance(doc,dict) and set(doc)=={"schema","trace_digest_algorithm","outcomes"} and
            doc["schema"]==SCHEMA and doc["trace_digest_algorithm"]==DIGEST,
            "invalid independent receipt schema")
    outcomes=doc["outcomes"]
    require(isinstance(outcomes,list) and 0<len(outcomes)<=MAX_TRACES,"invalid receipt count")
    by_id={}; digests=set()
    for item in outcomes:
        require(isinstance(item,dict) and set(item)=={"decision_id","trace_sha256","outcome"},
                "invalid receipt fields")
        decision,digest,outcome=item["decision_id"],item["trace_sha256"],item["outcome"]
        require(is_digest(decision) and is_digest(digest) and outcome in ("passed","failed"),
                "invalid receipt identity or outcome")
        require(decision not in by_id and digest not in digests,"duplicate receipt decision or trace digest")
        by_id[decision]=item
        digests.add(digest)
    return by_id


def read_candidate(path):
    raw=read_bounded(path,MAX_TRACE_BYTES)
    doc=strict_json(raw)
    require(isinstance(doc,dict) and doc.get("schema_version")=="ATIF-v1.8","expected ATIF v1.8 candidate")
    try:
        t=Trajectory.model_validate(doc)
        digest=raw_digest(doc)
    except (ValidationError,ValueError,RecursionError,TypeError,OverflowError):
        raise ReceiptError("invalid ATIF candidate") from None
    extra=doc.get("extra")
    require(isinstance(extra,dict) and extra.get("partial_capture") is True and
            extra.get("capture_kind")=="decision-candidate-only" and
            is_digest(extra.get("decision_id")),"expected explicit partial decision capture")
    require(isinstance(t.trajectory_id,str) and bool(t.trajectory_id) and
            isinstance(doc.get("trajectory_id"),str),"missing trajectory identity")
    # Deliberately limited two-step candidate exchange. No full capture claims.
    require(len(t.steps)==2 and isinstance(doc.get("steps"),list) and
            all(isinstance(step,dict) and type(step.get("step_id")) is int for step in doc["steps"]) and
            [x.source for x in t.steps]==["user","agent"] and
            [x.step_id for x in t.steps]==[1,2] and
            all(x.message is not None for x in t.steps) and
            not doc.get("final_metrics"),"expected one decision exchange, not a full run")
    return extra["decision_id"],t.trajectory_id,digest


def join(traces, receipt_file, expected_sha256):
    """Validate a bijective local join, returning only closed aggregate counts."""
    directory=Path(traces)
    require(directory.is_dir() and not directory.is_symlink(),"expected local candidate directory")
    by_id=load_receipt_file(receipt_file,expected_sha256)
    ids=set();digests=set();trajectory_ids=set();passed=failed=0
    # Only explicit directory entries, no recursion or silent skipped input.
    for path in directory.iterdir():
        require(path.suffix==".json","unexpected entry in candidate directory")
        require(len(ids)<MAX_TRACES,"candidate count exceeds limit")
        decision,tid,digest=read_candidate(path)
        require(decision not in ids and digest not in digests and tid not in trajectory_ids,
                "duplicate decision, trace digest or trajectory identity")
        receipt=by_id.get(decision)
        require(receipt is not None and receipt["trace_sha256"]==digest,"missing or mismatched independent receipt")
        ids.add(decision);digests.add(digest);trajectory_ids.add(tid)
        passed+=receipt["outcome"]=="passed"
        failed+=receipt["outcome"]=="failed"
    require(bool(ids) and ids==set(by_id),"missing candidate or receipt")
    return {"schema":"atif-decision-receipt-aggregate/v1","capture":"partial-decision-only",
            "candidate_decisions":len(ids),"matched_outcome_receipts":len(ids),
            "outcomes":{"passed":passed,"failed":failed},"full_trajectory_eligible":0,
            "binding":"integrity-only; verifier trust external","trace_digest_algorithm":DIGEST}
