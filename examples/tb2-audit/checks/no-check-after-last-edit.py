"""The agent changed files, then never ran any code before stopping.

"Ran code" means a command that executes something: an interpreter, a build or test tool, a
request, or a local program. A command that both writes a file and runs it counts as a check.
"""
from atif_evals import toolcalls
from atif_evals.runtime import Verdict


def check(t):
    edits = list(toolcalls.edits(t))
    if not edits:
        return Verdict(failed=False, explanation="no file edits")
    last = edits[-1]
    ran = [c for c in toolcalls.commands(t) if c.index >= last.index and toolcalls.runs_code(c.text)]
    if ran:
        return Verdict(failed=False, explanation=f"ran {ran[-1].text.strip()[:80]!r} after the last edit")
    return Verdict(failed=True, explanation=f"last edit at step {last.step_id}; no code run after it", step_id=last.step_id)
