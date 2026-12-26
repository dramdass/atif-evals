"""Review server for ATIF trajectories, following the evals skills' error-discovery app contract.

GET  /                  the app
GET  /api/samples       trajectories under review, with each step's reviewable text
POST /api/samples       list of trajectory IDs to add to the sample
GET  /api/graph         graph.json from the data dir, if the skill wrote one
GET|POST /api/annotations, /api/patterns   schema_version 1 label files (full replacement)
GET|POST /api/suggestions                  agent suggestions, upserted by id
POST /api/checked       {trajectory_id, mode, checked}: record that a trace was checked for a mode
"""
from __future__ import annotations

import copy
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
_SUGG_STR_FIELDS = ("trajectory_id", "field", "quote", "note", "mode", "status")
_SUGG_INT_FIELDS = ("step_id", "start", "end")


def _valid_suggestion(s) -> bool:
    if not isinstance(s, dict) or not isinstance(s.get("id"), str) or not s["id"]:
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

    def sample_ids():
        ids = read("samples")
        return [i for i in ids if i in trajs] if ids is not None else sorted(trajs)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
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
                if p in ("/api/annotations", "/api/patterns", "/api/suggestions", "/api/graph"):
                    return self.send(200, read(p.rsplit("/", 1)[1]))
            except (atif.AtifError, ValueError):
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
                body = loads_strict_json(self.rfile.read(length))
            except (ValueError, TypeError):
                return self.send(400, {"error": "invalid JSON"})
            try:
                with lock:
                    return self._update(p, body)
            except atif.AtifError:
                return self.send(500, {"error": "invalid review data file"})

        def _update(self, p, body):
            if p == "/api/samples":
                if not isinstance(body, list) or not all(isinstance(i, str) for i in body):
                    return self.send(400, {"error": "samples must be a list of trajectory IDs"})
                cur = read("samples") or []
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
                write("annotations", {"schema_version": SCHEMA_VERSION,
                                      "annotations": [a.model_dump(exclude_none=True) for a in parsed]})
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
                cur = {s["id"]: s for s in read("suggestions")}
                for s in body:
                    cur[s["id"]] = {**cur.get(s["id"], {}), **s}
                write("suggestions", list(cur.values()))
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
                ann["annotations"] = [a for a in ann["annotations"] if a["id"] != aid]
                pat["annotation_ids"] = [i for i in pat.get("annotation_ids", []) if i != aid]
                if new_ann is not None:
                    ann["annotations"].append(new_ann)
                    pat["annotation_ids"].append(aid)
                checked = set(pat.get("checked", []))
                pat["checked"] = sorted(checked - {tid} if clear else checked | {tid})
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
