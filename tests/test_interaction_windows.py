import pytest
from atif_evals.interaction import iter_windows

def trajectory(extra=None):
    return {"extra": extra or {}, "steps":[
        {"source":"system","message":"instruction"},
        {"source":"user","message":"try this"},
        {"source":"agent","tool_calls":[{"function_name":"bash","arguments":{"command":"pytest -q"}}]},
        {"source":"user","message":"fix it"},
        {"source":"agent","message":"working"},
        {"source":"user","message":"next"},
        {"source":"user","message":"last"},
        {"source":"agent","tool_calls":[{"function_name":"read_file","arguments":{"path":"README.md"}}]},
    ]}

def test_windows_have_exclusive_states_and_positions():
    windows=list(iter_windows(trajectory()))
    assert [(w.ordinal,w.step_index,w.end_index,w.next_step_index,w.capture,w.action) for w in windows]==[
        (0,1,3,3,"full","verification_like"),(1,3,5,5,"full","response_only"),
        (2,5,6,6,"full","no_response"),(3,6,8,None,"full","tool_activity")]
    assert [w.step_index for w in iter_windows(trajectory(),user_step_indices=[1,5])]==[1,5]

@pytest.mark.parametrize("extra,expected", [
    ({"partial_capture":True,"capture_kind":"human-input-history"},"history_only"),
    ({"partial_capture":True,"capture_kind":"message-projection"},"message_only")])
def test_partial_capture_never_claims_action(extra,expected):
    assert all(w.capture==expected and w.action=="not_observable" for w in iter_windows(trajectory(extra)))

def test_override_and_bad_positions():
    assert all(w.action=="not_observable" for w in iter_windows(trajectory(),capture="message_only"))
    with pytest.raises(ValueError):list(iter_windows(trajectory(),user_step_indices=[3,1]))
    with pytest.raises(ValueError):list(iter_windows(trajectory(),user_step_indices=[2]))
    with pytest.raises(ValueError):list(iter_windows(trajectory(),capture="guess"))
    with pytest.raises(ValueError):list(iter_windows(trajectory({"partial_capture":True}),capture="full"))


def test_v2_snapshot_has_clear_diagnostic(tmp_path):
    from atif_evals.atif import load,load_dir,AtifError
    p=tmp_path/"trajectory.atif.jsonl"
    p.write_text('{"type":"header","schema_version":"ATIF-v2.0"}\n')
    with pytest.raises(AtifError,match="ATIF v2"):load(p)
    with pytest.raises(AtifError,match="ATIF v2"):load_dir(tmp_path)
