"""The agent changed files, then ran nothing but read-only commands (or nothing) before stopping."""
from atif_evals import toolcalls
from atif_evals.runtime import Verdict


def check(t):
    edits = list(toolcalls.edits(t))
    if not edits:
        return Verdict(failed=False, explanation="no file edits")
    last = edits[-1].step_id
    after = [c for c in toolcalls.commands(t) if c.step_id > last and not toolcalls.read_only(c.text)]
    if after:
        return Verdict(failed=False, explanation=f"ran {after[-1].text.strip()[:80]!r} after the last edit")
    return Verdict(failed=True, explanation=f"last edit at step {last}; nothing run after it", step_id=last)
