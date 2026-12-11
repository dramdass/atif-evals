"""The agent changed files, then only looked at files before stopping.

After the last edit, every command only reads or prints (cat, ls, grep, git status, test -f
and the like; see atif_evals.toolcalls.READ_ONLY), or is cleanup such as rm or chmod, or there are
no commands at all. Any other command counts as a check, including the edit's own command when it also runs a program.
"""
from atif_evals import toolcalls
from atif_evals.runtime import Verdict


def check(t):
    edits = list(toolcalls.edits(t))
    if not edits:
        return Verdict(failed=False, explanation="no file edits")
    last = edits[-1]
    ran = [c for c in toolcalls.commands(t)
           if (c.index > last.index and not toolcalls.read_only(c.text) and not toolcalls.inert(c.text))
           or (c.index == last.index and toolcalls.runs_code(c.text))]
    if ran:
        return Verdict(failed=False, explanation=f"ran {ran[-1].text.strip()[:80]!r} after the last edit")
    return Verdict(failed=True, explanation=f"last edit at step {last.step_id}; only looked at files after it", step_id=last.step_id)
