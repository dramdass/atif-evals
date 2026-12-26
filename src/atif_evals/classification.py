"""Blind review and held-out multiclass evaluation of ATIF-derived predictions.

Predictions come from the caller, not a model inside this package. All review
data and labels are local files. Representative and diagnostic cohorts must
never be pooled into a population accuracy estimate.
"""
from __future__ import annotations

import json
import os
import random
import re
import threading
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import atif, splits
from .review.security import loads_strict_json, local_request, review_headers, write_private_json

SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
COHORTS = {"representative", "diagnostic"}
RESOLUTIONS = {"direct", "context", "adjudicated", "mixed", "unresolved"}
APP = Path(__file__).parent / "review" / "classification.html"


class ReviewBundle:
    def __init__(self, root: Path, seed: str = splits.SEED):
        root = Path(root)
        if root.is_symlink():
            raise ValueError("review bundle root must not be a symlink")
        try:
            root_fd = atif.open_dir_nofollow(root)
        except atif.AtifError as exc:
            raise ValueError("review bundle root must be a local non-symlink directory") from exc
        self.root = root
        try:
            try:
                manifest = loads_strict_json(atif.read_regular_bytes(Path("manifest.json"), dir_fd=root_fd))
            except (atif.AtifError, UnicodeDecodeError, ValueError) as exc:
                raise ValueError("invalid classification manifest") from exc
            if not isinstance(manifest, dict) or set(manifest) != {"schema", "classifier", "classes", "samples"} or manifest["schema"] != "atif-classification/v1":
                raise ValueError("invalid classification manifest")
            self.classifier = manifest["classifier"]
            self.classes = manifest["classes"]
            if not isinstance(self.classifier, str) or not self.classifier:
                raise ValueError("classifier required")
            if not isinstance(self.classes, list) or "unknown" not in self.classes or len(self.classes) != len(set(self.classes)) or not all(isinstance(c, str) and SAFE.fullmatch(c) for c in self.classes):
                raise ValueError("classes must be unique closed identifiers including unknown")
            self.samples = {}
            self.traces = {}
            try:
                atif_fd = atif.open_dir_nofollow("atif", dir_fd=root_fd)
            except atif.AtifError as exc:
                raise ValueError("review bundle requires a local ATIF directory") from exc
            try:
                for item in manifest["samples"]:
                    if not isinstance(item, dict) or set(item) != {"id", "group", "focus_step_id", "prediction", "resolution", "cohort"}:
                        raise ValueError("invalid review sample")
                    sid, group = item["id"], item["group"]
                    if not isinstance(sid, str) or not SAFE.fullmatch(sid) or sid in self.samples or not isinstance(group, str) or not SAFE.fullmatch(group):
                        raise ValueError("invalid or repeated sample identity")
                    if item["prediction"] not in self.classes or item["resolution"] not in RESOLUTIONS or item["cohort"] not in COHORTS:
                        raise ValueError("invalid prediction, resolution or cohort")
                    fname = Path(f"{sid}.json")
                    try:
                        t = atif.load(fname, dir_fd=atif_fd)
                    except atif.AtifError as exc:
                        raise ValueError("review trajectory must be a regular local file in the bundle") from exc
                    if (atif.traj_id(t, fname) != sid
                            or type(item["focus_step_id"]) is not int
                            or not any(s.step_id == item["focus_step_id"] and s.source == "user" and s.message is not None
                                       for s in t.steps)):
                        raise ValueError("focus must reference a user step in this trajectory")
                    self.samples[sid] = item
                    self.traces[sid] = t
            finally:
                os.close(atif_fd)
            split_of = splits.assign(sorted({r["group"] for r in self.samples.values()}), seed)
            self.splits = {sid: split_of[r["group"]] for sid, r in self.samples.items()}
            self.lock = threading.RLock()
            self.labels_path = self.root / "classification-labels.json"
            self.labels = {}
            try:
                raw_labels = atif.read_regular_bytes(Path("classification-labels.json"), dir_fd=root_fd)
            except atif.AtifError as exc:
                if isinstance(exc.__cause__, FileNotFoundError):
                    raw_labels = None
                else:
                    raise ValueError("classification label file must be a regular local file") from exc
            if raw_labels is not None:
                try:
                    doc = loads_strict_json(raw_labels)
                except (ValueError, UnicodeDecodeError) as exc:
                    raise ValueError("invalid classification labels") from exc
                if not isinstance(doc, dict) or set(doc) != {"schema", "labels"} or doc["schema"] != "atif-classification-labels/v1":
                    raise ValueError("invalid classification labels")
                self.labels = doc["labels"]
                if not isinstance(self.labels, dict) or any(sid not in self.samples or label not in self.classes for sid, label in self.labels.items()):
                    raise ValueError("invalid saved label")
        finally:
            os.close(root_fd)

    def blind(self):
        """Only message prose, focus and label choices; predictions stay hidden."""
        rows = []
        with self.lock:
            for sid, item in self.samples.items():
                t = self.traces[sid]
                rows.append({"id": sid, "focus_step_id": item["focus_step_id"],
                             "cohort": item["cohort"], "split": self.splits[sid],
                             "label": self.labels.get(sid),
                             "steps": [{"step_id": s.step_id, "source": s.source,
                                        "text": atif.canonical(s.message)} for s in t.steps if s.message is not None]})
        return {"classes": self.classes, "samples": rows}

    def label(self, sid: str, label: str):
        if sid not in self.samples or label not in self.classes:
            raise ValueError("unknown sample or class")
        with self.lock:
            updated = {**self.labels, sid: label}
            try:
                root_fd = atif.open_dir_nofollow(self.root)
            except atif.AtifError as exc:
                raise ValueError("review bundle root must be a local non-symlink directory") from exc
            try:
                write_private_json(
                    Path("classification-labels.json"),
                    {"schema": "atif-classification-labels/v1", "labels": updated},
                    indent=2,
                    dir_fd=root_fd,
                )
                self.labels = updated
            finally:
                os.close(root_fd)


def _rates(rows):
    n=len(rows)
    accepted=sum(pred!="unknown" for _, pred, _ in rows)
    correct=sum(truth==pred for truth,pred,_ in rows)
    accepted_correct=sum(truth==pred!="unknown" for truth,pred,_ in rows)
    return {"labeled":n,"accepted":accepted,"correct":correct,"accepted_correct":accepted_correct,
            "coverage":accepted/n if n else None,"accuracy":correct/n if n else None,
            "selective_accuracy":accepted_correct/accepted if accepted else None}


def _cluster_intervals(rows, reps=500):
    groups=defaultdict(list)
    for truth,pred,g in rows:
        groups[g].append((truth,pred,g))
    keys=sorted(groups)
    if len(keys)<2:
        return None
    rng=random.Random(17)
    values=defaultdict(list)
    for _ in range(reps):
        sample=[row for g in rng.choices(keys,k=len(keys)) for row in groups[g]]
        for key in ("coverage","accuracy","selective_accuracy"):
            v=_rates(sample)[key]
            if v is not None:
                values[key].append(v)
    return {key:[sorted(v)[int(.025*(len(v)-1))],sorted(v)[int(.975*(len(v)-1))]] for key,v in values.items() if v}


def score_bundle(bundle: ReviewBundle, split="test"):
    if split not in {"train","dev","test","all"}:
        raise ValueError("unknown split")
    out={}
    for cohort in sorted(COHORTS):
        candidates=[s for sid,s in bundle.samples.items() if s["cohort"]==cohort and (split=="all" or bundle.splits[sid]==split)]
        rows=[(bundle.labels[s["id"]],s["prediction"],s["group"]) for s in candidates if s["id"] in bundle.labels]
        confusion={a:{b:0 for b in bundle.classes} for a in bundle.classes}
        for truth,pred,_ in rows:
            confusion[truth][pred]+=1
        classes={}
        for label in bundle.classes:
            support=sum(confusion[label].values())
            pred_count=sum(confusion[truth][label] for truth in bundle.classes)
            correct=confusion[label][label]
            classes[label]={"support":support,"predicted":pred_count,"precision":correct/pred_count if pred_count else None,"recall":correct/support if support else None}
        out[cohort]={**_rates(rows),"eligible":len(candidates),"unlabeled":len(candidates)-len(rows),
                     "groups":len({g for _,_,g in rows}),"confusion":confusion,"per_class":classes,
                     "session_bootstrap_95":_cluster_intervals(rows)}
    return {"schema":"atif-classification-score/v1","classifier":bundle.classifier,"split":split,"cohorts":out}


def make_review_server(bundle: ReviewBundle, port: int=8766):
    class Handler(BaseHTTPRequestHandler):
        timeout = 15.0
        def setup(self):
            super().setup()
            self.connection.settimeout(self.timeout)
        def log_message(self,*args):
            pass
        def send(self,status,body,ctype="application/json"):
            blob=body if isinstance(body,bytes) else json.dumps(body,allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type",ctype)
            self.send_header("Cache-Control","no-store")
            if ctype.startswith("text/html"):
                review_headers(self, blob)
            self.send_header("Content-Length",str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)
        def do_GET(self):
            if not local_request(self):return self.send(403,{"error":"local review only"})
            try:
                if self.path=="/":return self.send(200,APP.read_bytes(),"text/html; charset=utf-8")
                if self.path=="/api/review":return self.send(200,bundle.blind())
            except (ValueError,TypeError,KeyError,OSError):
                return self.send(500,{"error":"invalid review data"})
            return self.send(404,{"error":"not found"})
        def do_POST(self):
            if not local_request(self,write=True):return self.send(403,{"error":"local review only"})
            if self.path!="/api/label":return self.send(404,{"error":"not found"})
            if self.headers.get("Content-Type","").split(";")[0].strip().lower()!="application/json":
                return self.send(415,{"error":"application/json required"})
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 1<=length<=4096:raise ValueError()
                raw=self.rfile.read(length)
                if len(raw)!=length:raise ValueError()
                row=loads_strict_json(raw)
                if not isinstance(row,dict) or set(row)!={"id","label"}:raise ValueError()
                bundle.label(row["id"],row["label"])
            except TimeoutError:
                return self.send(408,{"error":"request timed out"})
            except (ValueError,TypeError,KeyError,UnicodeDecodeError):
                return self.send(400,{"error":"invalid label"})
            except OSError:
                return self.send(500,{"error":"unable to save label"})
            return self.send(200,{"ok":True})

    class ClassificationReviewServer(ThreadingHTTPServer):
        daemon_threads = True

    return ClassificationReviewServer(("127.0.0.1",port),Handler)
