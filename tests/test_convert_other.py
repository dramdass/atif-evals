import json

from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
from inspect_ai.solver import solver
from inspect_ai.tool import ToolCall

from atif_evals import atif
from atif_evals.convert import convert, iter_trajectories
from conftest import FIX


def steps(p):
    return atif.load(p).steps


def test_openai_chat_order_ids_and_results(tmp_path):
    out = convert(FIX / "openai" / "chats.jsonl", "openai-chat", tmp_path)
    assert [p.name for p in out] == ["chat-1.json", "chats-2.json"]
    s = steps(out[0])
    assert [x.source for x in s] == ["system", "user", "agent", "agent"]
    assert [c.tool_call_id for c in s[2].tool_calls] == ["c1", "c2"]
    assert s[2].tool_calls[0].arguments == {"path": "recipe.yaml"}
    assert [(r.source_call_id, r.content) for r in s[2].observation.results] == [("c1", "batch: 8"), ("c2", "no notes")]
    assert s[3].message == "Raise batch to 16."


@solver
def scripted():
    async def solve(state, generate):
        state.messages.append(ChatMessageAssistant(content="Reading.", tool_calls=[
            ToolCall(id="c1", function="read_file", arguments={"path": "recipe.yaml"})]))
        state.messages.append(ChatMessageTool(content="batch: 8", tool_call_id="c1", function="read_file"))
        state.messages.append(ChatMessageAssistant(content="Raise batch to 16."))
        return state
    return solve


def test_inspect_log_one_trajectory_per_sample(tmp_path):
    task = Task(dataset=[Sample(input="Tune A.", id="a"), Sample(input="Tune B.", id="b")], solver=scripted())
    [log] = inspect_eval(task, model="mockllm/model", log_dir=str(tmp_path / "logs"), display="none")
    out = convert(log.location, "inspect-log", tmp_path / "atif")
    assert len(out) == 2
    s = steps(out[0])
    assert [x.source for x in s] == ["user", "agent", "agent"]
    assert s[1].tool_calls[0].tool_call_id == "c1"
    assert s[1].observation.results[0].content == "batch: 8"


def test_otel_groups_by_trace_id(tmp_path):
    out = convert(FIX / "otel" / "spans.json", "otel", tmp_path)
    assert sorted(p.stem for p in out) == ["aaaa", "bbbb"]
    s = steps(tmp_path / "aaaa.json")
    assert [x.source for x in s] == ["system", "user", "agent", "agent"]
    assert s[2].tool_calls[0].function_name == "read_file"
    assert s[2].observation.results[0].source_call_id == "c1"
    assert s[2].observation.results[0].content == "batch: 8"
    assert s[3].message == "Raise batch to 16."


def test_openai_duplicate_identity_fails_in_memory_and_disk(tmp_path):
    import pytest
    path = tmp_path / "duplicate.jsonl"
    rows = [{"id": "same", "messages": [{"role": "user", "content": m}]}
            for m in ("first distinct input", "second distinct input")]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    # In-memory callers previously bypassed the disk writer's duplicate
    # identity guard, leaving consumers to discard a distinct conversation.
    with pytest.raises(ValueError, match="duplicate trajectory ID"):
        list(iter_trajectories(path, "openai-chat"))
    with pytest.raises(ValueError, match="duplicate trajectory ID"):
        convert(path, "openai-chat", tmp_path / "out")


def test_harbor_claude_session_id_cannot_escape_private_temp(tmp_path):
    import pytest
    from atif_evals.convert.harbor_agents import _session_id
    source = tmp_path / "session.jsonl"
    for sid in ("../../../outside", "/tmp/outside", "..", "bad\\name", "\x00"):
        source.write_text(json.dumps({"session_id": sid}))
        with pytest.raises(ValueError, match="unsafe session identity"):
            _session_id(source)
    source.write_text(json.dumps({"session_id": "ordinary-session-123"}))
    assert _session_id(source) == "ordinary-session-123"
