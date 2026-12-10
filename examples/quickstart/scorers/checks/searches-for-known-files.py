"""Fails a run that lists or searches files before touching the path its task names.

Deliberately simple: it also flags `grep` inside the named file, which reviewers
labeled as fine. Calibration measures that false-positive rate.
"""
from atif_evals.runtime import Verdict

SEARCH = ("ls", "find", "grep", "rg", "fd")


def check(t):
    for s in t.steps:
        for c in s.tool_calls or []:
            cmd = str((c.arguments or {}).get("command", "")).strip()
            if cmd.split(" ", 1)[0] in SEARCH:
                return Verdict(failed=True, explanation=f"searched with: {cmd}", step_id=s.step_id)
    return Verdict(failed=False, explanation="went straight to the named file")
