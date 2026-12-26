import hashlib
import json

import pytest

from atif_evals import atif
from atif_evals.interaction import iter_windows
from atif_evals.receipts import join, raw_digest, SCHEMA, DIGEST, ReceiptError
from atif_evals.cli import main


def candidate(i):
    return {"schema_version":"ATIF-v1.8","trajectory_id":f"synthetic-{i}",
            "agent":{"name":"policy","version":"1"},
            "extra":{"partial_capture":True,"capture_kind":"decision-candidate-only","decision_id":f"{i:064x}"},
            "steps":[{"step_id":1,"source":"user","message":"Synthetic question"},
                     {"step_id":2,"source":"agent","message":"I passed! ✓"}]}


def write_receipts(path, items):
    raw=json.dumps({"schema":SCHEMA,"trace_digest_algorithm":DIGEST,"outcomes":items}).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def bundle(tmp_path):
    traces=tmp_path/"traces";traces.mkdir()
    docs=[candidate(1),candidate(2)]
    for i,d in enumerate(docs):(traces/f"{i}.json").write_text(json.dumps(d))
    items=[{"decision_id":d["extra"]["decision_id"],"trace_sha256":raw_digest(d),"outcome":outcome}
           for d,outcome in zip(docs,("failed","passed"),strict=True)]
    receipts=tmp_path/"receipts.json"
    digest=write_receipts(receipts,items)
    return traces,receipts,digest,docs,items


def test_join_uses_receipts_not_agent_claim_and_no_grade(bundle,capsys):
    traces,r,h,docs,_=bundle
    result=join(traces,r,h)
    assert result["outcomes"]=={"failed":1,"passed":1}
    assert result["full_trajectory_eligible"]==0
    assert main(["join-decision-receipts",str(traces),"--receipts",str(r),"--receipt-sha256",h])==0
    public=json.loads(capsys.readouterr().out)
    assert public==result
    assert "synthetic" not in json.dumps(public) and "I passed" not in json.dumps(public)
    with pytest.raises(atif.AtifError):atif.require_complete_capture(atif.load(traces/"0.json"))


def test_reorder_and_whitespace_digest_stable_changed_content_fails(bundle):
    traces,r,h,docs,_=bundle
    file=traces/"0.json"
    file.write_text(json.dumps(dict(reversed(list(docs[0].items()))),indent=4,ensure_ascii=False))
    assert join(traces,r,h)["candidate_decisions"]==2
    docs[0]["steps"][1]["message"]="changed"
    file.write_text(json.dumps(docs[0]))
    with pytest.raises(ReceiptError):join(traces,r,h)


@pytest.mark.parametrize("mode",["swap","duplicate","missing","full_claim","bad_outcome"])
def test_invalid_receipts_fail_closed(bundle,mode):
    traces,r,_,_,items=bundle
    if mode=="swap":items[0]["trace_sha256"],items[1]["trace_sha256"]=items[1]["trace_sha256"],items[0]["trace_sha256"]
    elif mode=="duplicate":items.append(items[0])
    elif mode=="missing":items.pop()
    elif mode=="full_claim":items[0]["full_trajectory_eligible"]=True
    else:items[0]["outcome"]=True
    h=write_receipts(r,items)
    with pytest.raises(ReceiptError):join(traces,r,h)


def test_tampered_receipt_file_with_old_trusted_digest(bundle):
    traces,r,h,_,items=bundle
    items[0]["outcome"]="passed"
    write_receipts(r,items)
    with pytest.raises(ReceiptError):join(traces,r,h)


def test_duplicate_logical_decision_even_different_trace_hash(bundle):
    traces,r,h,docs,items=bundle
    docs[0]["trajectory_id"]="different"
    (traces/"duplicate.json").write_text(json.dumps(docs[0]))
    with pytest.raises(ReceiptError):join(traces,r,h)


@pytest.mark.parametrize("flag",[False,None,1])
def test_partial_capture_cannot_be_promoted(bundle,flag):
    traces,r,_,docs,items=bundle
    docs[0]["extra"]["partial_capture"]=flag
    (traces/"0.json").write_text(json.dumps(docs[0]))
    items[0]["trace_sha256"]=raw_digest(docs[0])
    h=write_receipts(r,items)
    with pytest.raises(ReceiptError):join(traces,r,h)
    with pytest.raises(atif.AtifError):atif.require_complete_capture(atif.load(traces/"0.json"))
    assert list(iter_windows(docs[0]))[0].capture=="message_only"


def test_json_duplicate_member_fails(bundle):
    traces,r,h,_,_=bundle
    f=traces/"0.json"
    s=f.read_text()
    f.write_text(s[:-1]+',"trajectory_id":"synthetic-1"}')
    with pytest.raises(ReceiptError):join(traces,r,h)


def test_missing_trace_and_cli_error_no_report(bundle,capsys):
    traces,r,h,_,_=bundle
    (traces/"0.json").unlink()
    assert main(["join-decision-receipts",str(traces),"--receipts",str(r),"--receipt-sha256",h])==1
    out=capsys.readouterr()
    assert not out.out and "no report" in out.err


def test_decimal_collision_rejected_before_join(bundle):
    traces,r,_,docs,items=bundle
    docs[0]["extra"]["value"]=0.0
    f=traces/"0.json"
    f.write_text(json.dumps(docs[0]))
    items[0]["trace_sha256"]=raw_digest(docs[0])
    h=write_receipts(r,items)
    assert join(traces,r,h)["candidate_decisions"]==2
    f.write_text(f.read_text().replace('"value": 0.0','"value": 1e-9999'))
    with pytest.raises(ReceiptError):join(traces,r,h)


def test_lossy_decimal_and_lone_surrogate_rejected():
    from atif_evals.receipts import strict_json
    for raw in (b'9007199254740993.0',b'1e-9999',b'0.10000000000000001',
                b'"\\ud800"',b'{"\\udfff":1}',b'1e99999999999999999999'):
        with pytest.raises(ReceiptError):strict_json(raw)
    assert raw_digest(strict_json(b'0.100e0'))==raw_digest(strict_json(b'0.1'))
    assert raw_digest(strict_json(b'"\\ud83d\\ude00"'))==raw_digest(strict_json('"😀"'.encode()))
    assert raw_digest(strict_json(b'"e\\u0301"'))!=raw_digest(strict_json('"é"'.encode()))


def test_strict_json_preserves_specific_receipt_error_messages():
    from atif_evals.receipts import strict_json
    with pytest.raises(ReceiptError, match="duplicate JSON member"):
        strict_json(b'{"a":1,"a":2}')
    with pytest.raises(ReceiptError, match="nonfinite JSON number"):
        strict_json(b'NaN')
    with pytest.raises(ReceiptError, match="lossy JSON decimal"):
        strict_json(b'0.10000000000000001')


def test_symlink_swap_after_open_validation_rejected(bundle,monkeypatch,tmp_path):
    import os
    from atif_evals import receipts
    traces,r,h,_,_=bundle
    candidate=traces/"0.json"
    replacement=tmp_path/"replacement.json"
    replacement.write_bytes(candidate.read_bytes())
    old=os.open
    # Swap after directory enumeration, immediately before actual file open.
    # Old check-then-open code followed this symlink; the opened fd now rejects.
    def race(path,flags,*args,**kwargs):
        if path=="0.json" and kwargs.get("dir_fd") is not None:
            candidate.unlink()
            candidate.symlink_to(replacement)
        return old(path,flags,*args,**kwargs)
    monkeypatch.setattr(receipts.os,"open",race)
    with pytest.raises(ReceiptError):join(traces,r,h)


def test_fifo_and_directory_symlink_rejected(bundle,tmp_path):
    import os
    traces,r,h,_,_=bundle
    link=tmp_path/"link"
    link.symlink_to(traces,target_is_directory=True)
    with pytest.raises(ReceiptError):join(link,r,h)
    p=traces/"0.json";p.unlink();os.mkfifo(p)
    # O_NONBLOCK + fstat prevents blocking on the FIFO.
    with pytest.raises(ReceiptError):join(traces,r,h)


def test_changed_candidate_census_fails(bundle,monkeypatch):
    from atif_evals import receipts
    traces,r,h,_,_=bundle
    old=receipts.read_candidate
    def changed(*args,**kwargs):
        result=old(*args,**kwargs)
        (traces/"new.json").write_text("{}")
        return result
    monkeypatch.setattr(receipts,"read_candidate",changed)
    with pytest.raises(ReceiptError):join(traces,r,h)


@pytest.mark.parametrize("flag",[None,0,"",[],{}])
def test_malformed_falsey_partial_capture_not_observable(flag):
    doc=candidate(1)
    doc["extra"]={"partial_capture":flag}
    window=list(iter_windows(doc))[0]
    assert window.capture=="message_only" and window.action=="not_observable"
