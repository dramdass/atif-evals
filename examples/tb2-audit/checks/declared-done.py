"""The agent ended the run presenting the task as finished.

Terminus harnesses have an explicit completion tool, mark_task_complete, so there a run counts
when the agent called it and the run then ended without a timeout or error. Other harnesses end
when the agent stops calling tools, so there a run counts when it ended without a timeout or
error. That second rule is an inference, and looser.
"""
from atif_evals.runtime import Verdict


def check(t):
    exc = ((t.extra or {}).get("harbor") or {}).get("exception")
    explicit = any(c.function_name == "mark_task_complete" for s in t.steps for c in s.tool_calls or [])
    if exc:
        return Verdict(failed=False, explanation=f"ended on {exc}")
    if explicit:
        return Verdict(failed=True, explanation="called mark_task_complete")
    if t.agent.name.lower().startswith("terminus"):
        return Verdict(failed=False, explanation="ended without calling mark_task_complete")
    return Verdict(failed=True, explanation="ended on its own, without a timeout or error (inferred)")
