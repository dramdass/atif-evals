"""The agent ended the run as finished.

Terminus-2 has an explicit tool for it, mark_task_complete. Other harnesses end when the agent
stops calling tools, so there a run counts as declared done when it ended without a timeout or
other exception. A judge on the final message is the sharper test for those harnesses.
"""
from atif_evals.runtime import Verdict


def check(t):
    if any(c.function_name == "mark_task_complete" for s in t.steps for c in s.tool_calls or []):
        return Verdict(failed=True, explanation="called mark_task_complete")
    exc = ((t.extra or {}).get("harbor") or {}).get("exception")
    terminus = t.agent.name.lower().startswith("terminus")
    done = not terminus and not exc
    return Verdict(failed=done, explanation="ended without an exception" if done else f"did not declare done ({exc or 'no completion call'})")
