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

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .. import atif
from ..labels import SCHEMA_VERSION
from .security import local_request, review_headers, write_private_json

APP = Path(__file__).parent / "app.html"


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
    data_dir.mkdir(parents=True,mode=0o700,exist_ok=True)
    trajs = atif.load_dir(atif_dir)
    lock = threading.RLock()
    defaults = {"annotations": {"schema_version": SCHEMA_VERSION, "annotations": []},
                "patterns": {"schema_version": SCHEMA_VERSION, "patterns": []},
                "suggestions": [], "graph": []}

    def read(name):
        f = data_dir / f"{name}.json"
        with lock:
            return json.loads(f.read_text()) if f.exists() else defaults.get(name)

    def write(name, obj):
        with lock:
            write_private_json(data_dir / f"{name}.json",obj)

    def sample_ids():
        ids = read("samples")
        return [i for i in ids if i in trajs] if ids is not None else sorted(trajs)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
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
            if p == "/":
                return self.send(200, APP.read_bytes(), "text/html; charset=utf-8")
            if p == "/api/samples":
                return self.send(200, [_sample(i, *trajs[i]) for i in sample_ids()])
            if p in ("/api/annotations", "/api/patterns", "/api/suggestions", "/api/graph"):
                return self.send(200, read(p.rsplit("/", 1)[1]))
            self.send(404, {"error": "not found"})

        def do_POST(self):
            if not local_request(self,write=True):
                return self.send(403, {"error": "local review only"})
            p = self.path.split("?")[0]
            # Browsers can't send application/json cross-origin without a preflight we never answer.
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                return self.send(415, {"error": "Content-Type must be application/json"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 16_000_000:
                    return self.send(413, {"error": "invalid request length"})
                body = json.loads(self.rfile.read(length))
            except (ValueError, TypeError):
                return self.send(400, {"error": "invalid JSON"})
            with lock:
                return self._update(p, body)

        def _update(self, p, body):
            if p == "/api/samples":
                cur = read("samples") or []
                write("samples", cur + [i for i in body if i in trajs and i not in cur])
            elif p in ("/api/annotations", "/api/patterns"):
                if not isinstance(body, dict) or body.get("schema_version") != SCHEMA_VERSION:
                    return self.send(400, {"error": f"needs schema_version {SCHEMA_VERSION}"})
                unknown = sorted({a.get("trajectory_id") for a in body.get("annotations", [])} - set(trajs))
                if unknown:
                    return self.send(400, {"error": f"notes for trajectories not in this directory: {unknown[:5]}"})
                write(p.rsplit("/", 1)[1], body)
            elif p == "/api/delete-note":
                aid = body.get("id") if isinstance(body, dict) else None
                ann, pats = read("annotations"), read("patterns")
                note = next((a for a in ann["annotations"] if a["id"] == aid), None)
                if note is None:
                    return self.send(400, {"error": "unknown annotation"})
                # Remove the positive anchor and checked flag together, so a
                # deleted note never silently turns into a negative label.
                for pat in pats["patterns"]:
                    if aid in pat.get("annotation_ids", []):
                        pat["annotation_ids"] = [i for i in pat["annotation_ids"] if i != aid]
                        pat["checked"] = [tid for tid in pat.get("checked", [])
                                          if tid != note["trajectory_id"]]
                ann["annotations"] = [a for a in ann["annotations"] if a["id"] != aid]
                # If interrupted after the first write, the old note is
                # unassigned rather than an invalid reference or false negative.
                write("patterns", pats)
                write("annotations", ann)
            elif p == "/api/suggestions":
                cur = {s["id"]: s for s in read("suggestions")}
                for s in body:
                    cur[s["id"]] = {**cur.get(s["id"], {}), **s}
                write("suggestions", list(cur.values()))
            elif p == "/api/label":
                tid, mode = body.get("trajectory_id"), body.get("mode")
                if tid not in trajs:
                    return self.send(400, {"error": f"unknown trajectory {tid!r}"})
                ann, pats = read("annotations"), read("patterns")
                pat = next((m for m in pats["patterns"] if m["name"] == mode), None)
                if pat is None:
                    return self.send(400, {"error": f"unknown mode {mode!r}"})
                aid = f"quick-{mode}-{tid}"
                ann["annotations"] = [a for a in ann["annotations"] if a["id"] != aid]
                pat["annotation_ids"] = [i for i in pat.get("annotation_ids", []) if i != aid]
                if body.get("clear"):
                    pass
                elif body.get("failed"):
                    t = trajs[tid][1]
                    step = next((s for s in t.steps if s.step_id == body.get("step_id")), None)
                    text = atif.field_text(step, body.get("field", "")) if step else ""
                    start = text.find(body.get("quote") or "\0")
                    if not body.get("quote") or start < 0:
                        return self.send(400, {"error": "a yes needs the step_id, field and quote it rests on"})
                    ann["annotations"].append({"id": aid, "trajectory_id": tid, "step_id": step.step_id,
                                               "field": body["field"], "start": start, "end": start + len(body["quote"]),
                                               "quote": body["quote"], "note": body.get("note", ""), "by": "human-quick"})
                    pat["annotation_ids"].append(aid)
                checked = set(pat.get("checked", []))
                pat["checked"] = sorted(checked - {tid} if body.get("clear") else checked | {tid})
                write("annotations", ann)
                write("patterns", pats)
                if body.get("suggestion_id"):
                    sug = read("suggestions")
                    for x in sug:
                        if x["id"] == body["suggestion_id"]:
                            x["status"] = "pending" if body.get("clear") else "labeled"
                    write("suggestions", sug)
            elif p == "/api/checked":
                doc = read("patterns")
                for m in doc["patterns"]:
                    if m["name"] == body["mode"]:
                        checked = set(m.get("checked", []))
                        (checked.add if body["checked"] else checked.discard)(body["trajectory_id"])
                        m["checked"] = sorted(checked)
                write("patterns", doc)
            else:
                return self.send(404, {"error": "not found"})
            self.send(200, {"ok": True})

    return ThreadingHTTPServer(("127.0.0.1", port), H)
