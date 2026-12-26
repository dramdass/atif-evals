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
    assert b"${esc(lbl)}" in html


def test_review_dir_has_private_permissions(srv):
    import stat
    _, ddir = srv
    assert stat.S_IMODE(ddir.stat().st_mode) == 0o700


def test_label_endpoint_rejects_dunder_traversal(srv):
    import urllib.error
    base, _ = srv
    for bad_field in ("__class__.__init__.__globals__", "model_dump.__globals__", "model_dump", "extra"):
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + "/api/label", {
                "trajectory_id": "r1", "mode": "grep", "failed": True,
                "step_id": 3, "field": bad_field, "quote": "a",
            })
        assert e.value.code == 400


def test_write_requests_enforce_origin_and_fetch_metadata(srv):
    import urllib.error
    base, _ = srv
    port = int(base.rsplit(":", 1)[1])

    def send(path, body, headers):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(body).encode(),
            method="POST",
            headers={"Content-Type": "application/json", **headers},
        )
        return urllib.request.urlopen(req)

    # Same-origin loopback browser write succeeds
    with send("/api/samples", ["r1"], {
        "Origin": f"http://127.0.0.1:{port}",
        "Sec-Fetch-Site": "same-origin",
    }) as resp:
        assert resp.status == 200

    # Cross-origin Origin, null Origin, cross-host Origin, bad Sec-Fetch-Site, missing Origin with fetch metadata, bad Referer
    bad_headers = [
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Origin": f"http://localhost:{port}"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
        {"Sec-Fetch-Site": "none"},
        {"Sec-Fetch-Site": "same-origin"},
        {"Sec-Fetch-Mode": "cors"},
        {"Referer": "https://evil.example/page"},
    ]
    for hdrs in bad_headers:
        with pytest.raises(urllib.error.HTTPError) as e:
            send("/api/samples", ["r1"], hdrs)
        assert e.value.code == 403, hdrs

    # Cross-site GET is also rejected
    req = urllib.request.Request(base + "/api/samples", headers={"Sec-Fetch-Site": "cross-site"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 403


def test_malformed_write_payloads_return_400(srv):
    import urllib.error
    base, _ = srv
    cases = [
        ("/api/samples", {"not": "a list"}),
        ("/api/samples", [123]),
        ("/api/patterns", {"schema_version": 1, "patterns": "not-a-list"}),
        ("/api/patterns", {"schema_version": 1, "patterns": [{"name": "../evil"}]}),
        ("/api/patterns", {"schema_version": 1, "patterns": [{"name": "a/b"}]}),
        ("/api/patterns", {"schema_version": 1, "patterns": [{"name": "dup"}, {"name": "dup"}]}),
        ("/api/annotations", {"schema_version": 1, "annotations": [123]}),
        ("/api/annotations", {"schema_version": 1, "annotations": [note("x", "r1", field="__class__.__init__.__globals__")]}),
        ("/api/suggestions", {"not": "a list"}),
        ("/api/suggestions", [{"status": "pending"}]),
        ("/api/suggestions", [{"id": 123}]),
        ("/api/checked", {"trajectory_id": "r1"}),
        ("/api/checked", {"trajectory_id": "r1", "mode": "grep", "checked": "yes"}),
        ("/api/checked", {"trajectory_id": "r1", "mode": "../evil", "checked": True}),
        ("/api/checked", {"trajectory_id": "missing", "mode": "grep", "checked": True}),
        ("/api/label", ["not", "an", "object"]),
        ("/api/label", {"trajectory_id": "r1", "mode": "grep", "failed": True, "step_id": True, "field": "message", "quote": "a"}),
        ("/api/delete-note", ["not", "an", "object"]),
    ]
    for path, payload in cases:
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + path, payload)
        assert e.value.code == 400, (path, payload)
