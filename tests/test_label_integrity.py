"""Answers in the review app end up in the label files as given, and nothing saved gets lost."""
import json
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import atif_evals
from atif_evals import atif, labels
from test_labels import matrix
from test_quick_label import FINAL
from test_review_server import get, post, srv  # noqa: F401

APP = Path(atif_evals.__file__).parent / "review" / "app.html"


def label(base, tid, **kw):
    post(base + "/api/label", {"trajectory_id": tid, "mode": "grep", **kw})


def yes(base, tid):
    label(base, tid, failed=True, step_id=4, field="message", quote=FINAL)


def value(ddir, tid):
    return matrix(ddir.parent / "atif", ddir)[0][tid]["grep"]


def test_quick_no_overrides_an_earlier_note_and_undo_restores_it(srv):  # noqa: F811
    base, ddir = srv
    assert value(ddir, "r1") is True  # from note a1
    label(base, "r1", failed=False)
    assert value(ddir, "r1") is False
    assert [a["id"] for a in get(base + "/api/annotations")["annotations"]] == ["a1"]
    label(base, "r1", clear=True)
    assert value(ddir, "r1") is True


def test_undo_restores_an_earlier_negative_label(srv):  # noqa: F811
    base, ddir = srv
    post(base + "/api/checked", {"trajectory_id": "r2", "mode": "grep", "checked": True})
    assert value(ddir, "r2") is False
    yes(base, "r2")
    assert value(ddir, "r2") is True
    label(base, "r2", clear=True)
    assert value(ddir, "r2") is False


def test_undo_steps_back_through_repeated_answers(srv):  # noqa: F811
    base, ddir = srv
    yes(base, "r2")
    label(base, "r2", failed=False)
    label(base, "r2", clear=True)
    assert value(ddir, "r2") is True
    label(base, "r2", clear=True)
    assert value(ddir, "r2") is None
    labels.load_labels(ddir)


def test_stale_annotation_save_is_refused_not_merged_silently(srv):  # noqa: F811
    base, _ = srv
    with urllib.request.urlopen(base + "/api/annotations") as r:
        tag, doc = r.headers["ETag"], json.loads(r.read())

    def save(note_id, if_match):
        body = {**doc, "annotations": doc["annotations"] + [{**doc["annotations"][0], "id": note_id}]}
        req = urllib.request.Request(base + "/api/annotations", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "If-Match": if_match})
        with urllib.request.urlopen(req) as r:
            return r.headers["ETag"]

    new_tag = save("tab-a", tag)
    with pytest.raises(urllib.error.HTTPError) as err:
        save("tab-b", tag)
    assert err.value.code == 409
    assert [a["id"] for a in get(base + "/api/annotations")["annotations"]] == ["a1", "tab-a"]
    save("tab-b", new_tag)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
def test_page_merges_its_notes_after_a_conflict(srv, tmp_path):  # noqa: F811
    base, _ = srv
    source = APP.read_text(encoding="utf-8").split("// annotations-sync", 1)[1].split("// end annotations-sync", 1)[0]
    script = tmp_path / "tabs.mjs"
    script.write_text(
        "const raw=globalThis.fetch;const base=" + json.dumps(base) + ";\n"
        "const fetch=(p,o={})=>raw(base+p,{...o,headers:{...o.headers,'Sec-Fetch-Site':'same-origin',Origin:base}});\n"
        "const tab=()=>{//" + source + "\nreturn {loadAnn,putAnn}};\n"
        "const a=tab(),b=tab(),da=await a.loadAnn(),db=await b.loadAnn();\n"
        "const add=(d,id)=>({...d,annotations:[...d.annotations,{...d.annotations[0],id}]});\n"
        "await a.putAnn(add(da,'tab-a'));\n"
        "const edited=add(db,'tab-b');edited.annotations=edited.annotations.map(x=>x.id==='a1'?{...x,note:'edited in b'}:x);\n"
        "await b.putAnn(edited);\n", encoding="utf-8")
    r = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    saved = {a["id"]: a["note"] for a in get(base + "/api/annotations")["annotations"]}
    assert set(saved) == {"a1", "tab-a", "tab-b"} and saved["a1"] == "edited in b"
