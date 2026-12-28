"""Review server for ATIF trajectories, following the evals skills' error-discovery app contract.

GET  /                  the app
GET  /api/samples       trajectories under review, with each step's reviewable text
POST /api/samples       list of trajectory IDs to add to the sample
GET  /api/graph         graph.json from the data dir, if the skill wrote one
GET|POST /api/annotations, /api/patterns   schema_version 1 label files (full replacement)
                        annotations carry an ETag; a POST whose If-Match is stale gets 409
GET|POST /api/suggestions                  agent suggestions, upserted by id
POST /api/checked       {trajectory_id, mode, checked}: record that a trace was checked for a mode
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pydantic import ValidationError

from .. import atif
from ..labels import Annotation, Pattern, SCHEMA_VERSION, validate_mode_name
from .security import loads_strict_json, local_request, open_private_dir, review_headers, write_private_json

APP = Path(__file__).parent / "app.html"
_SUGG_STR_FIELDS = ("id", "trajectory_id", "field", "quote", "note", "mode", "status", "verdict", "explanation")
_SUGG_INT_FIELDS = ("step_id", "start", "end")
_SUGG_ALLOWED_KEYS = frozenset(_SUGG_STR_FIELDS) | frozenset(_SUGG_INT_FIELDS)
MAX_SUGGESTIONS = 50_000
MAX_SUGGESTIONS_BYTES = 16 * 1024 * 1024


def _valid_suggestion(s) -> bool:
    if not isinstance(s, dict) or not set(s).issubset(_SUGG_ALLOWED_KEYS):
        return False
    if not isinstance(s.get("id"), str) or not s["id"]:
        return False
    for k in _SUGG_STR_FIELDS:
        if k in s and not isinstance(s[k], str):
            return False
    for k in _SUGG_INT_FIELDS:
        if k in s and type(s[k]) is not int:
            return False
    return True


def _valid_schema_version(body: dict) -> bool:
    return type(body.get("schema_version")) is int and body.get("schema_version") == SCHEMA_VERSION


def _etag(doc) -> str:
    return '"' + hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:32] + '"'


def _sample(tid: str, path: Path, t) -> dict:
    steps = []
    for s in t.steps:
        steps.append({"step_id": s.step_id, "source": s.source,
                      "tool_names": [c.function_name for c in s.tool_calls or []],
                      "fields": [{"field": f, "text": atif.field_text(s, f)} for f in atif.string_fields(s)]})
    return {"id": tid, "file": path.name, "task_id": atif.task_id(t, path),
            "agent": t.agent.name, "model": t.agent.model_name, "steps": steps}


def make_server(atif_dir: Path, data_dir: Path, port: int = 8765) -> ThreadingHTTPServer:
    data_dir = Path(data_dir)
    data_fd = open_private_dir(data_dir)
    try:
        trajs = atif.load_dir(atif_dir)
    except BaseException:
        os.close(data_fd)
        raise
    lock = threading.RLock()
    defaults = {"annotations": {"schema_version": SCHEMA_VERSION, "annotations": []},
                "patterns": {"schema_version": SCHEMA_VERSION, "patterns": []},
                "suggestions": [], "graph": []}

    def read(name):
        with lock:
            try:
                raw = atif.read_regular_bytes(Path(f"{name}.json"), dir_fd=data_fd)
            except atif.AtifError as exc:
                if isinstance(exc.__cause__, FileNotFoundError):
                    return copy.deepcopy(defaults.get(name))
                raise
            return loads_strict_json(raw)

    def write(name, obj):
        with lock:
            write_private_json(Path(f"{name}.json"), obj, dir_fd=data_fd)

    # What each quick answer replaced, newest last, so undo restores it. Kept only while serving.
    replaced: dict[tuple[str, str], list[dict]] = {}

    def sample_ids():
        ids = read("samples")
        if ids is not None and not isinstance(ids, list):
            raise ValueError("samples.json must contain a list")
        return [i for i in ids if isinstance(i, str) and i in trajs] if ids is not None else sorted(trajs)

    class H(BaseHTTPRequestHandler):
        timeout = 15.0

        def setup(self):
            super().setup()
            self.connection.settimeout(self.timeout)

        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json", etag=None):
            b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            if etag is not None:
                self.send_header("ETag", etag)
            if ctype.startswith("text/html"):
                review_headers(self, b)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if not local_request(self):
                return self.send(403, {"error": "local review only"})
            p = self.path.split("?")[0]
            try:
                if p == "/":
                    return self.send(200, APP.read_bytes(), "text/html; charset=utf-8")
                if p == "/api/samples":
                    return self.send(200, [_sample(i, *trajs[i]) for i in sample_ids()])
                if p == "/api/annotations":
                    doc = read("annotations")
                    return self.send(200, doc, etag=_etag(doc))
                if p in ("/api/patterns", "/api/suggestions", "/api/graph"):
                    return self.send(200, read(p.rsplit("/", 1)[1]))
            except (atif.AtifError, ValueError, KeyError, TypeError, json.JSONDecodeError, OSError):
                return self.send(500, {"error": "invalid review data file"})
            self.send(404, {"error": "not found"})

        def do_POST(self):
            if not local_request(self, write=True):
                return self.send(403, {"error": "local review only"})
            p = self.path.split("?")[0]
            # Browsers can't send application/json cross-origin without a preflight we never answer.
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                return self.send(415, {"error": "Content-Type must be application/json"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 16_000_000:
                    return self.send(413, {"error": "invalid request length"})
                raw_body = self.rfile.read(length)
                if len(raw_body) != length:
                    return self.send(400, {"error": "incomplete request body"})
                body = loads_strict_json(raw_body)
            except TimeoutError:
                return self.send(408, {"error": "request timed out"})
            except (ValueError, TypeError, UnicodeDecodeError):
                return self.send(400, {"error": "invalid JSON"})
            try:
                with lock:
                    return self._update(p, body)
            except (atif.AtifError, ValueError, KeyError, TypeError, json.JSONDecodeError, OSError):
                return self.send(500, {"error": "invalid review data file"})

        def _update(self, p, body):
            if p == "/api/samples":
                if not isinstance(body, list) or not all(isinstance(i, str) for i in body):
                    return self.send(400, {"error": "samples must be a list of trajectory IDs"})
                cur = read("samples")
                if cur is None:
                    cur = []
                elif not isinstance(cur, list):
                    raise ValueError("samples.json must contain a list")
                write("samples", cur + [i for i in body if i in trajs and i not in cur])
            elif p == "/api/annotations":
                if (not isinstance(body, dict) or not _valid_schema_version(body)
                        or not isinstance(body.get("annotations"), list)
                        or not set(body).issubset({"schema_version", "annotations"})):
                    return self.send(400, {"error": f"needs schema_version {SCHEMA_VERSION} and annotations list"})
                try:
                    parsed = [Annotation.model_validate(a) for a in body["annotations"]]
                except (ValidationError, TypeError):
                    return self.send(400, {"error": "invalid annotation entry"})
                ids = [a.id for a in parsed]
                if len(set(ids)) != len(ids):
                    return self.send(400, {"error": "duplicate annotation IDs"})
                for a in parsed:
                    if not atif.is_valid_field(a.field):
                        return self.send(400, {"error": f"invalid annotation field {a.field!r}"})
                unknown = sorted({a.trajectory_id for a in parsed} - set(trajs))
                if unknown:
                    return self.send(400, {"error": f"notes for trajectories not in this directory: {unknown[:5]}"})
                pats = read("patterns")
                if not isinstance(pats, dict) or not isinstance(pats.get("patterns"), list):
                    raise ValueError("patterns.json is malformed")
                referenced = {
                    i
                    for m in pats["patterns"]
                    if isinstance(m, dict)
                    for i in (m.get("annotation_ids") or [])
                    if isinstance(i, str)
                }
                dangling = sorted(referenced - set(ids))
                if dangling:
                    return self.send(400, {"error": f"cannot delete annotations still referenced by patterns: {dangling[:5]}"})
                expected = self.headers.get("If-Match")
                if expected is not None and expected != _etag(read("annotations")):
                    return self.send(409, {"error": "annotations changed since they were read"})
                doc = {"schema_version": SCHEMA_VERSION, "annotations": [a.model_dump(exclude_none=True) for a in parsed]}
                write("annotations", doc)
                return self.send(200, {"ok": True}, etag=_etag(doc))
            elif p == "/api/patterns":
                if (not isinstance(body, dict) or not _valid_schema_version(body)
                        or not isinstance(body.get("patterns"), list)
                        or not set(body).issubset({"schema_version", "patterns"})):
                    return self.send(400, {"error": f"needs schema_version {SCHEMA_VERSION} and patterns list"})
                try:
                    parsed = [Pattern.model_validate(m) for m in body["patterns"]]
                    for m in parsed:
                        validate_mode_name(m.name)
                except (ValidationError, ValueError, TypeError) as exc:
                    return self.send(400, {"error": f"invalid patterns payload: {exc}"})
                names = [m.name for m in parsed]
                if len(set(names)) != len(names):
                    return self.send(400, {"error": "duplicate failure mode names"})
                ann = read("annotations")
                if not isinstance(ann, dict) or not isinstance(ann.get("annotations"), list):
                    raise ValueError("annotations.json is malformed")
                known_ann_ids = {a["id"] for a in ann["annotations"] if isinstance(a, dict) and isinstance(a.get("id"), str)}
                for m in parsed:
                    missing_ann = sorted(set(m.annotation_ids) - known_ann_ids)
                    if missing_ann:
                        return self.send(400, {"error": f"failure mode {m.name!r} references missing annotation IDs: {missing_ann[:5]}"})
                    unknown_checked = sorted(set(m.checked) - set(trajs))
                    if unknown_checked:
                        return self.send(400, {"error": f"failure mode {m.name!r} checks unknown trajectories: {unknown_checked[:5]}"})
                write("patterns", {"schema_version": SCHEMA_VERSION,
                                   "patterns": [m.model_dump(exclude_none=True) for m in parsed]})
            elif p == "/api/delete-note":
                if not isinstance(body, dict) or not isinstance(body.get("id"), str):
                    return self.send(400, {"error": "unknown annotation"})
                aid = body["id"]
                ann, pats = read("annotations"), read("patterns")
                note = next((a for a in ann["annotations"] if a["id"] == aid), None)
                if note is None:
                    return self.send(400, {"error": "unknown annotation"})
                remaining = [a for a in ann["annotations"] if a["id"] != aid]
                tid_of = {a["id"]: a["trajectory_id"] for a in remaining}
                # Remove the positive anchor and checked flag together, so a
                # deleted note never silently turns into a negative label.
                for pat in pats["patterns"]:
                    if aid in pat.get("annotation_ids", []):
                        pat["annotation_ids"] = [i for i in pat["annotation_ids"] if i != aid]
                        if not any(tid_of.get(i) == note["trajectory_id"] for i in pat["annotation_ids"]):
                            pat["checked"] = [tid for tid in pat.get("checked", [])
                                              if tid != note["trajectory_id"]]
                ann["annotations"] = remaining
                # If interrupted after the first write, the old note is
                # unassigned rather than an invalid reference or false negative.
                write("patterns", pats)
                write("annotations", ann)
            elif p == "/api/suggestions":
                if not isinstance(body, list) or not all(_valid_suggestion(s) for s in body):
                    return self.send(400, {"error": "suggestions must be a list of valid suggestion objects"})
                existing = read("suggestions")
                if not isinstance(existing, list):
                    raise ValueError("suggestions.json must contain a list")
                cur = {s["id"]: s for s in existing}
                for s in body:
                    cur[s["id"]] = {**cur.get(s["id"], {}), **s}
                merged = list(cur.values())
                if len(merged) > MAX_SUGGESTIONS:
                    return self.send(413, {"error": "suggestions count exceeds limit"})
                if len(json.dumps(merged, ensure_ascii=False, allow_nan=False).encode("utf-8")) > MAX_SUGGESTIONS_BYTES:
                    return self.send(413, {"error": "suggestions payload exceeds size limit"})
                write("suggestions", merged)
            elif p == "/api/label":
                if not isinstance(body, dict):
                    return self.send(400, {"error": "label payload must be an object"})
                tid, mode = body.get("trajectory_id"), body.get("mode")
                if not isinstance(tid, str) or tid not in trajs:
                    return self.send(400, {"error": f"unknown trajectory {tid!r}"})
                if not isinstance(mode, str):
                    return self.send(400, {"error": f"unknown mode {mode!r}"})
                sugg_id = body.get("suggestion_id")
                if sugg_id is not None and not isinstance(sugg_id, str):
                    return self.send(400, {"error": "invalid suggestion_id"})
                try:
                    validate_mode_name(mode)
                except ValueError as exc:
                    return self.send(400, {"error": str(exc)})
                ann, pats = read("annotations"), read("patterns")
                pat = next((m for m in pats["patterns"] if m["name"] == mode), None)
                if pat is None:
                    return self.send(400, {"error": f"unknown mode {mode!r}"})
                aid = f"quick-{mode}-{tid}"
                clear = bool(body.get("clear"))
                failed = bool(body.get("failed"))
                new_ann = None
                if not clear and failed:
                    step_id = body.get("step_id")
                    field = body.get("field")
                    quote = body.get("quote")
                    note_text = body.get("note", "")
                    if (type(step_id) is not int or not isinstance(field, str)
                            or not isinstance(quote, str) or not quote or not isinstance(note_text, str)):
                        return self.send(400, {"error": "a yes needs the step_id, field and quote it rests on"})
                    t = trajs[tid][1]
                    step = next((s for s in t.steps if s.step_id == step_id), None)
                    if step is None:
                        return self.send(400, {"error": "a yes needs the step_id, field and quote it rests on"})
                    try:
                        text = atif.field_text(step, field)
                    except (KeyError, IndexError):
                        return self.send(400, {"error": "a yes needs the step_id, field and quote it rests on"})
                    start = text.find(quote)
                    if start < 0:
                        return self.send(400, {"error": "a yes needs the step_id, field and quote it rests on"})
                    new_ann = {"id": aid, "trajectory_id": tid, "step_id": step.step_id,
                               "field": field, "start": start, "end": start + len(quote),
                               "quote": quote, "note": note_text, "by": "human-quick"}
                old_quick = next((a for a in ann["annotations"] if a["id"] == aid), None)
                on_tid = {a["id"] for a in ann["annotations"] if a["trajectory_id"] == tid}
                linked = [i for i in pat.get("annotation_ids", []) if i in on_tid]
                checked = set(pat.get("checked", []))
                history = replaced.setdefault((mode, tid), [])
                before = history.pop() if clear and history else None
                if not clear:
                    history.append({"quick": old_quick, "linked": linked, "checked": tid in checked})
                ann["annotations"] = [a for a in ann["annotations"] if a["id"] != aid]
                # A note on the trace makes it positive, so "no" unlinks the mode's other notes there
                # too. The notes themselves stay in annotations.json.
                drop = set(linked) if not clear and not failed else {aid}
                pat["annotation_ids"] = [i for i in pat.get("annotation_ids", []) if i not in drop]
                if before is not None:
                    new_ann = before["quick"]
                if new_ann is not None:
                    ann["annotations"].append(new_ann)
                    if before is None:
                        pat["annotation_ids"].append(aid)
                if before is not None:
                    present = {a["id"] for a in ann["annotations"]}
                    pat["annotation_ids"] += [i for i in before["linked"]
                                              if i in present and i not in pat["annotation_ids"]]
                keep_checked = before["checked"] if before is not None else not clear
                pat["checked"] = sorted(checked | {tid} if keep_checked else checked - {tid})
                if new_ann is None:
                    write("patterns", pats)
                    write("annotations", ann)
                else:
                    write("annotations", ann)
                    write("patterns", pats)
                if sugg_id:
                    sug = read("suggestions")
                    for x in sug:
                        if x["id"] == sugg_id:
                            x["status"] = "pending" if clear else "labeled"
                    write("suggestions", sug)
            elif p == "/api/checked":
                if (not isinstance(body, dict) or not isinstance(body.get("mode"), str)
                        or not isinstance(body.get("trajectory_id"), str)
                        or not isinstance(body.get("checked"), bool)):
                    return self.send(400, {"error": "checked requires trajectory_id, mode and boolean checked"})
                if body["trajectory_id"] not in trajs:
                    return self.send(400, {"error": f"unknown trajectory {body['trajectory_id']!r}"})
                try:
                    validate_mode_name(body["mode"])
                except ValueError as exc:
                    return self.send(400, {"error": str(exc)})
                doc = read("patterns")
                if not any(m["name"] == body["mode"] for m in doc["patterns"]):
                    return self.send(400, {"error": f"unknown mode {body['mode']!r}"})
                for m in doc["patterns"]:
                    if m["name"] == body["mode"]:
                        checked = set(m.get("checked", []))
                        (checked.add if body["checked"] else checked.discard)(body["trajectory_id"])
                        m["checked"] = sorted(checked)
                write("patterns", doc)
            else:
                return self.send(404, {"error": "not found"})
            self.send(200, {"ok": True})

    class ReviewServer(ThreadingHTTPServer):
        daemon_threads = True

        def __init__(self, server_address, RequestHandlerClass, dir_fd: int):
            self._data_fd: int | None = dir_fd
            super().__init__(server_address, RequestHandlerClass)

        def server_close(self):
            try:
                super().server_close()
            finally:
                if self._data_fd is not None:
                    fd, self._data_fd = self._data_fd, None
                    os.close(fd)

        def __del__(self):
            if getattr(self, "_data_fd", None) is not None:
                fd, self._data_fd = self._data_fd, None
                try:
                    os.close(fd)
                except OSError:
                    pass

    try:
        return ReviewServer(("127.0.0.1", port), H, data_fd)
    except BaseException:
        os.close(data_fd)
        raise
