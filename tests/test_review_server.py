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


def test_wave2_review_server_hardening(srv, tmp_path):
    import urllib.error
    from atif_evals.review.security import write_private_json

    base, ddir = srv

    # 1. /api/label validates suggestion_id BEFORE mutating annotations or patterns
    before_ann = (ddir / "annotations.json").read_text()
    before_pat = (ddir / "patterns.json").read_text()
    with pytest.raises(urllib.error.HTTPError) as e:
        post(base + "/api/label", {
            "trajectory_id": "r2", "mode": "grep", "failed": True,
            "step_id": 4, "field": "message", "quote": "Done: raised max batch size.",
            "suggestion_id": 123,
        })
    assert e.value.code == 400
    assert (ddir / "annotations.json").read_text() == before_ann
    assert (ddir / "patterns.json").read_text() == before_pat

    # 2. /api/delete-note keeps trajectory in pat["checked"] if another note for same traj remains in pat
    doc = get(base + "/api/annotations")
    doc["annotations"].append(note("a2", "r1"))
    post(base + "/api/annotations", doc)
    pats = get(base + "/api/patterns")
    pats["patterns"][0]["annotation_ids"] = ["a1", "a2"]
    pats["patterns"][0]["checked"] = ["r1"]
    post(base + "/api/patterns", pats)
    post(base + "/api/delete-note", {"id": "a1"})
    pat_after_first = get(base + "/api/patterns")["patterns"][0]
    assert pat_after_first["annotation_ids"] == ["a2"]
    assert pat_after_first["checked"] == ["r1"]
    post(base + "/api/delete-note", {"id": "a2"})
    pat_after_second = get(base + "/api/patterns")["patterns"][0]
    assert pat_after_second["annotation_ids"] == []
    assert pat_after_second["checked"] == []

    # 3. Nonfinite JSON constants rejected in POST and in write_private_json
    for raw in (b'[{"id": "s1", "score": NaN}]', b'[{"id": "s1", "score": Infinity}]', b'[{"id": "s1", "score": -Infinity}]'):
        req = urllib.request.Request(
            base + "/api/suggestions", data=raw, method="POST",
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 400
    with pytest.raises(ValueError):
        write_private_json(tmp_path / "nan.json", {"x": float("nan")})
    assert not (tmp_path / "nan.json").exists()

    # 4. /api/suggestions validates string and int (non-bool) field types
    bad_suggs = [
        [{"id": "s1", "trajectory_id": 123}],
        [{"id": "s1", "field": None}],
        [{"id": "s1", "quote": 42}],
        [{"id": "s1", "note": ["x"]}],
        [{"id": "s1", "mode": True}],
        [{"id": "s1", "status": 0}],
        [{"id": "s1", "step_id": True}],
        [{"id": "s1", "start": False}],
        [{"id": "s1", "end": 1.5}],
    ]
    for payload in bad_suggs:
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + "/api/suggestions", payload)
        assert e.value.code == 400, payload

    # 5. Bool schema_version rejected and normalized model_dump persisted
    for path, key in (("/api/annotations", "annotations"), ("/api/patterns", "patterns")):
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + path, {"schema_version": True, key: []})
        assert e.value.code == 400

    post(base + "/api/annotations", {
        "schema_version": 1,
        "annotations": [{**note("n1", "r1"), "by": None, "extra_ignored": "drop-me"}],
    })
    saved_ann = json.loads((ddir / "annotations.json").read_text())["annotations"][0]
    assert "by" not in saved_ann and "extra_ignored" not in saved_ann

    post(base + "/api/patterns", {
        "schema_version": 1,
        "patterns": [{"name": "grep", "extra_ignored": "drop-me"}],
    })
    saved_pat = json.loads((ddir / "patterns.json").read_text())["patterns"][0]
    assert saved_pat == {"name": "grep", "description": "", "annotation_ids": [], "checked": []}

    # 6. Case-insensitive Content-Type accepted
    req = urllib.request.Request(
        base + "/api/samples", data=json.dumps(["r1"]).encode(), method="POST",
        headers={"Content-Type": "APPLICATION/JSON; charset=utf-8"},
    )
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200

    # 7. app.html escapes step_id, guards null quote, and checks r.ok before mutating
    html = urllib.request.urlopen(base + "/").read().decode("utf-8")
    assert "CSS.escape(String(a.step_id" in html
    assert "String(a.quote ?? '').slice(0,140)" in html
    assert "if(!res.ok)throw" in html and "throw Error('save failed')" in html and "if(!rs.ok)" in html

    # 8. Symlink data_dir and symlink file inside data_dir rejected
    sym_data = tmp_path / "sym_data"
    sym_data.symlink_to(ddir, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        make_server(ddir.parent / "atif", sym_data, 0)

    target = tmp_path / "secret.json"
    target.write_text('[{"id":"leak"}]')
    (ddir / "suggestions.json").unlink(missing_ok=True)
    (ddir / "suggestions.json").symlink_to(target)
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(base + "/api/suggestions")
    assert e.value.code == 500
