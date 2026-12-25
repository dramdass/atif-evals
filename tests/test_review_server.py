import json
import threading
import urllib.request

import pytest

from atif_evals.review.server import make_server
from test_labels import mode, note, setup_data


@pytest.fixture
def srv(tmp_path):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1"])])
    s = make_server(adir, ddir, 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{s.server_address[1]}"
    yield base, ddir
    s.shutdown()


def get(url):
    return json.loads(urllib.request.urlopen(url).read())


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read())


def test_app_served(srv):
    base, _ = srv
    assert b"<html" in urllib.request.urlopen(base + "/").read()


def test_annotations_roundtrip_schema_v1(srv):
    base, ddir = srv
    doc = get(base + "/api/annotations")
    assert doc["schema_version"] == 1 and doc["annotations"][0]["id"] == "a1"
    doc["annotations"].append(note("a2", "r2"))
    post(base + "/api/annotations", doc)
    saved = json.loads((ddir / "annotations.json").read_text())
    assert [a["id"] for a in saved["annotations"]] == ["a1", "a2"]


def test_annotations_reject_wrong_schema(srv):
    base, _ = srv
    with pytest.raises(urllib.error.HTTPError) as e:
        post(base + "/api/annotations", {"annotations": []})
    assert e.value.code == 400


def test_suggestions_upsert_by_id(srv):
    base, _ = srv
    post(base + "/api/suggestions", [{"id": "s1", "status": "pending", "note": "n"}])
    post(base + "/api/suggestions", [{"id": "s1", "status": "dismissed"}])
    assert get(base + "/api/suggestions") == [{"id": "s1", "status": "dismissed", "note": "n"}]


def test_checked_marks_land_in_patterns(srv):
    base, ddir = srv
    post(base + "/api/checked", {"trajectory_id": "r2", "mode": "grep", "checked": True})
    pats = json.loads((ddir / "patterns.json").read_text())["patterns"]
    assert pats[0]["checked"] == ["r1", "r2"]
    post(base + "/api/checked", {"trajectory_id": "r1", "mode": "grep", "checked": False})
    assert json.loads((ddir / "patterns.json").read_text())["patterns"][0]["checked"] == ["r2"]


def test_samples_serve_atif_steps_with_field_text(srv):
    base, _ = srv
    samples = get(base + "/api/samples")
    assert [s["id"] for s in samples] == ["r1", "r2", "r3"]
    step3 = samples[0]["steps"][2]
    fields = {f["field"]: f["text"] for f in step3["fields"]}
    assert fields["observation.results[0].content"] == "no model-deployment*.yaml found"
    assert fields["tool_calls[0].arguments"].startswith("{\n  ")


def test_posted_samples_replace_order(srv):
    base, _ = srv
    post(base + "/api/samples", ["r3", "r1"])
    assert [s["id"] for s in get(base + "/api/samples")] == ["r3", "r1"]


def test_delete_note_clears_mode_references_and_check(srv):
    base, ddir = srv
    post(base + "/api/delete-note", {"id": "a1"})
    assert get(base + "/api/annotations")["annotations"] == []
    pat = get(base + "/api/patterns")["patterns"][0]
    assert pat["annotation_ids"] == []
    assert pat["checked"] == []


def test_app_content_security_policy_pins_only_bundled_script(srv):
    import base64
    import hashlib
    import re

    base, _ = srv
    with urllib.request.urlopen(base + "/") as response:
        html = response.read()
        policy = response.headers["Content-Security-Policy"]
    script, = re.findall(rb"<script>(.*?)</script>", html, flags=re.DOTALL)
    assert "script-src 'sha256-" + base64.b64encode(hashlib.sha256(script).digest()).decode() + "'" in policy
    assert "frame-ancestors 'none'" in policy
    assert "connect-src 'self'" in policy
    assert b"localStorage" not in html
