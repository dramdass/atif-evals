import json

import pytest

from atif_evals.classification import ReviewBundle, score_bundle
from atif_evals.splits import assign


def make_bundle(tmp_path):
    atif_dir=tmp_path / "atif"
    atif_dir.mkdir()
    rows=[]
    classes=["inference","agents","unknown"]
    for i,(truth,pred,group,cohort) in enumerate([
        ("inference","inference","group-a","representative"),
        ("agents","unknown","group-a","representative"),
        ("agents","inference","group-b","representative"),
        ("agents","agents","group-c","diagnostic"),
        ("unknown","unknown","group-d","representative"),
    ]):
        sid=f"sample-{i}"
        doc={"schema_version":"ATIF-v1.8","trajectory_id":sid,
             "agent":{"name":"synthetic","version":"test"},
             "extra":{"partial_capture":True},
             "steps":[{"step_id":1,"source":"user","message":"synthetic sample"}]}
        (atif_dir/f"{sid}.json").write_text(json.dumps(doc))
        rows.append({"id":sid,"group":group,"focus_step_id":1,"prediction":pred,
                     "resolution":"context","cohort":cohort})
    manifest={"schema":"atif-classification/v1","classifier":"synthetic-v1",
              "classes":classes,"samples":rows}
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    b=ReviewBundle(tmp_path)
    for row,truth in zip(rows,["inference","agents","agents","agents","unknown"]):
        b.label(row["id"],truth)
    return b


def test_blind_review_and_cohort_separated_metrics(tmp_path):
    b=make_bundle(tmp_path)
    blind=b.blind()
    assert "prediction" not in blind["samples"][0]
    assert "resolution" not in blind["samples"][0]
    r=score_bundle(b,split="all")
    rep=r["cohorts"]["representative"]
    assert rep["labeled"]==4 and rep["accepted"]==2
    assert rep["correct"]==2 and rep["accepted_correct"]==1
    assert rep["coverage"]==0.5 and rep["accuracy"]==0.5
    assert rep["selective_accuracy"]==0.5
    assert r["cohorts"]["diagnostic"]["labeled"]==1
    assert rep["confusion"]["agents"]["unknown"]==1
    assert b.splits["sample-0"]==b.splits["sample-1"]


def test_invalid_labels_and_path_ids_fail(tmp_path):
    b=make_bundle(tmp_path)
    with pytest.raises(ValueError):
        b.label("sample-0","not-a-class")
    with pytest.raises(ValueError):
        b.label("../outside","inference")
    manifest=json.loads((tmp_path/"manifest.json").read_text())
    manifest["samples"][0]["id"]="../outside"
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        ReviewBundle(tmp_path)


def test_classification_http_rejects_nonlocal_host(tmp_path):
    import threading, urllib.request, urllib.error
    from atif_evals.classification import make_review_server
    server=make_review_server(make_bundle(tmp_path),0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        url=f"http://127.0.0.1:{server.server_address[1]}/api/review"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(url,headers={"Host":"untrusted.example"}))
        assert e.value.code==403
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)


def test_classification_bundle_rejects_symlinks_and_fifo(tmp_path):
    import os
    b_dir = tmp_path / "bundle"
    b_dir.mkdir()
    make_bundle(b_dir)
    # Symlinked labels file rejected
    other = tmp_path / "other.json"
    other.write_text((b_dir / "classification-labels.json").read_text())
    (b_dir / "classification-labels.json").unlink()
    (b_dir / "classification-labels.json").symlink_to(other)
    with pytest.raises(ValueError):
        ReviewBundle(b_dir)
    (b_dir / "classification-labels.json").unlink()
    os.mkfifo(b_dir / "classification-labels.json")
    with pytest.raises(ValueError):
        ReviewBundle(b_dir)
    (b_dir / "classification-labels.json").unlink()
    # FIFO trajectory rejected without blocking
    p = b_dir / "atif" / "sample-0.json"
    p.unlink()
    os.mkfifo(p)
    with pytest.raises(ValueError):
        ReviewBundle(b_dir)


def test_classification_wave2_focus_content_type_and_nonfinite(tmp_path, monkeypatch):
    import threading, urllib.request, urllib.error
    from types import SimpleNamespace
    from atif_evals import atif
    from atif_evals.classification import make_review_server

    # Bool focus_step_id rejected
    b1 = tmp_path / "b_bool"
    b1.mkdir()
    make_bundle(b1)
    m = json.loads((b1 / "manifest.json").read_text())
    m["samples"][0]["focus_step_id"] = True
    (b1 / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="focus"):
        ReviewBundle(b1)

    # Focus user step with null message rejected even if a loader returns message=None
    b2 = tmp_path / "b_null"
    b2.mkdir()
    make_bundle(b2)
    orig_load = atif.load
    def fake_load(path, *, dir_fd=None):
        t = orig_load(path, dir_fd=dir_fd)
        if t.trajectory_id == "sample-0":
            return SimpleNamespace(
                trajectory_id="sample-0", session_id=None,
                steps=[SimpleNamespace(step_id=1, source="user", message=None)],
            )
        return t
    monkeypatch.setattr(atif, "load", fake_load)
    with pytest.raises(ValueError, match="focus"):
        ReviewBundle(b2)
    monkeypatch.undo()

    # Case-insensitive Content-Type accepted and nonfinite JSON rejected with 400
    b3 = tmp_path / "b_http"
    b3.mkdir()
    server = make_review_server(make_bundle(b3), 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/api/label"
        req = urllib.request.Request(
            url, data=json.dumps({"id": "sample-0", "label": "agents"}).encode(), method="POST",
            headers={"Content-Type": " Application/JSON ; charset=utf-8"},
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
        bad_req = urllib.request.Request(
            url, data=b'{"id":"sample-0","label":NaN}', method="POST",
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad_req)
        assert e.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
