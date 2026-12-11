from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from atif_evals import atif, runtime
from atif_evals.build import build
from conftest import FIX
from test_labels import mode, note, setup_data

CHECK = '''
from atif_evals.runtime import Verdict

def check(t):
    for s in t.steps:
        for c in s.tool_calls or []:
            if c.function_name == "grep":
                return Verdict(failed=True, explanation="greps for files", step_id=s.step_id)
    return Verdict(failed=False, explanation="no grep")
'''


def built(tmp_path):
    adir, ddir = setup_data(tmp_path, [note("a1", "r1")], [mode("grep", ["a1"], ["r1", "r2"])])
    out = tmp_path / "out"
    build(adir, ddir, out)
    return out


def scores(log, name):
    return [s.scores[name].value for s in log.samples]


def test_task_runs_with_check(tmp_path):
    out = built(tmp_path)
    (out / "checks" / "grep.py").write_text(CHECK)
    task = runtime.make_task(out, split="all")
    [log] = inspect_eval(task, model="mockllm/model", log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success"
    assert scores(log, "grep") == [1, 1, 1]  # every fixture run greps


def test_judge_scorer_uses_grader_role(tmp_path):
    out = built(tmp_path)
    (out / "prompts" / "grep.md").write_text("Mode {mode}: {description}\n\n{trajectory}\n\nAnswer PASS or FAIL.")
    grader = get_model("mockllm/model", custom_outputs=[
        ModelOutput.from_content(model="mockllm/model", content="It greps.\nFAIL") for _ in range(3)])
    task = runtime.make_task(out, split="all")
    [log] = inspect_eval(task, model="mockllm/model", model_roles={"grader": grader},
                         log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success", log.error
    assert scores(log, "grep") == [1, 1, 1]


def test_render_cuts_long_observation(tmp_path):
    t = atif.load(FIX / "atif" / "basic.json")
    t.steps[2].observation.results[0].content = "a" * 2000 + "MIDDLE" + "b" * 2500
    text = runtime.render(t)
    assert "MIDDLE" not in text and "chars cut" in text
    assert "a" * 2000 in text and "b" * 2000 in text


def test_judge_without_a_verdict_is_asked_again(tmp_path):
    out = built(tmp_path)
    (out / "prompts" / "grep.md").write_text("Mode {mode}: {description}\n\n{trajectory}\n\nAnswer PASS or FAIL.")
    replies = []
    for _ in range(3):
        replies += [ModelOutput.from_content(model="mockllm/model", content="It greps for files"),
                    ModelOutput.from_content(model="mockllm/model", content="FAIL")]
    grader = get_model("mockllm/model", custom_outputs=replies)
    task = runtime.make_task(out, split="all")
    [log] = inspect_eval(task, model="mockllm/model", model_roles={"grader": grader},
                         log_dir=str(tmp_path / "logs"), display="none", max_samples=1)
    assert log.status == "success", log.error
    assert scores(log, "grep") == [1, 1, 1]
    assert "It greps for files" in log.samples[0].scores["grep"].explanation
