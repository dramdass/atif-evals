"""The last command that ran something (not a read-only command) printed a failure."""
import re

from atif_evals import toolcalls
from atif_evals.runtime import Verdict

FAILURE = re.compile(r"(\b[1-9]\d*\s+failed\b|\bFAILED\b|Traceback \(most recent call last\)|AssertionError|"
                     r"\b[1-9]\d*\s+errors?\b|^\s*error(\[\w+\])?:|\bpanicked at\b|command not found|"
                     r"exit (code|status) [1-9]|Segmentation fault)", re.M)


def check(t):
    ran = [c for c in toolcalls.commands(t) if not toolcalls.read_only(c.text)]
    if not ran:
        return Verdict(failed=False, explanation="ran nothing")
    last = ran[-1]
    m = FAILURE.search(last.output[-4000:])
    if m:
        return Verdict(failed=True, explanation=f"{last.text.strip()[:60]!r} printed {m.group(0).strip()!r}", step_id=last.step_id)
    return Verdict(failed=False, explanation=f"{last.text.strip()[:60]!r} showed no failure")
