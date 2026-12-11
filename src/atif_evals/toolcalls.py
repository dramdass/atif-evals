"""Shell commands, file edits and the final message of a trajectory, across agent harnesses.

Harnesses name the same actions differently: Terminus types keystrokes, Claude Code calls Bash,
Gemini CLI calls run_shell_command, Codex-style agents call exec_command. These helpers let a
code check ask "what did the agent run, and what did it change" without knowing which harness.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

from harbor.models.trajectories import Trajectory

from . import atif

COMMAND_KEYS = ("keystrokes", "command", "cmd", "chars")
EDIT_TOOLS = {"write_file", "edit_file", "replace", "Write", "Edit", "MultiEdit", "NotebookEdit", "apply_patch",
              "str_replace_editor", "create_file"}
# Writes to /tmp, /dev or an agent's own notes (Wecode's /app/.blackboard) are scratch, not edits
# to the task's files. mv, cp, tee and patch count only in command position, not as flags like -mv.
_SCRATCH = r"(?!\s*/(?:tmp|dev)/|\s*\S*/\.blackboard/)"
_CMD = r"(?:^|[;&|(]\s*|\n\s*)"
SHELL_EDIT = re.compile(rf"(cat\s*>{_SCRATCH}|{_CMD}tee\s+(?:-a\s+)?{_SCRATCH}\S|sed\s+-i|perl\s+-pi|{_CMD}patch\b|"
                        rf"apply_patch|>{_SCRATCH}\s*[\w./~-]+\.\w+\b|python3?\s+-\s*<<|{_CMD}(?:mv|cp)\s)", re.M)
READ_ONLY = {"cat", "ls", "head", "tail", "less", "more", "grep", "rg", "find", "echo", "printf", "pwd", "wc", "file",
             "stat", "which", "type", "tree", "du", "df", "cd", "env", "printenv", "whoami", "date", "true", "clear", "sleep",
             "test", "[", "[[", "diff", "cmp", "md5sum", "sha256sum", "xxd", "hexdump", "od", "sort", "uniq", "cut", "jq",
             "nl", "ps", "ss", "set"}
EDITS_WITH_I = {"sed", "awk"}  # read-only unless given -i
# Commands that neither change the task's files in a way worth checking nor check anything.
INERT = {"rm", "chmod", "chown", "mkdir", "touch", "kill", "pkill", "killall", "flock", "export", "unset", "wait"}
GIT_READS = {"status", "diff", "log", "show", "branch", "remote", "rev-parse", "ls-files", "reflog", "blame"}


@dataclass
class Command:
    step_id: int
    text: str
    output: str
    index: int = 0  # position among all tool calls in the run


@dataclass
class Edit:
    step_id: int
    how: str
    index: int = 0


def _calls(t: Trajectory):
    """(step_id, call, output) for every tool call. A result linked by source_call_id goes to its call;
    a step's unlinked results (Terminus shows one screen per batch) go to the step's last call."""
    for s in t.steps:
        calls = s.tool_calls or []
        results = s.observation.results if s.observation else []
        linked = {r.source_call_id: atif.canonical(r.content) for r in results if r.source_call_id and r.content is not None}
        unlinked = "\n".join(atif.canonical(r.content) for r in results if not r.source_call_id and r.content is not None)
        for i, c in enumerate(calls):
            out = linked.get(c.tool_call_id, "")
            if i == len(calls) - 1 and unlinked:
                out = (out + "\n" + unlinked).strip()
            yield s.step_id, c, out


def _indexed(t: Trajectory):
    for n, (step_id, c, out) in enumerate(_calls(t)):
        yield n, step_id, c, out


def commands(t: Trajectory) -> Iterator[Command]:
    for n, step_id, c, out in _indexed(t):
        args = c.arguments if isinstance(c.arguments, dict) else {}
        text = next((args[k] for k in COMMAND_KEYS if isinstance(args.get(k), str)), None)
        if text is not None and c.function_name not in EDIT_TOOLS:
            yield Command(step_id, text, out, n)


def edits(t: Trajectory) -> Iterator[Edit]:
    for n, step_id, c, _ in _indexed(t):
        if c.function_name in EDIT_TOOLS:
            yield Edit(step_id, c.function_name, n)
            continue
        args = c.arguments if isinstance(c.arguments, dict) else {}
        text = next((args[k] for k in COMMAND_KEYS if isinstance(args.get(k), str)), "")
        if SHELL_EDIT.search(text):
            yield Edit(step_id, "shell", n)


def read_only(command: str) -> bool:
    """True when every command in a shell pipeline or list only reads or prints."""
    parts = [p.strip() for p in re.split(r"\|\||&&|[|;\n]", command) if p.strip()]
    def reads(p):
        w = p.split()
        if w[0] in EDITS_WITH_I:
            return not any(x.startswith("-i") or x == "inplace" for x in w[1:])
        if w[0] == "git":
            sub = next((x for x in w[1:] if not x.startswith("-") and "=" not in x), "")
            return sub in GIT_READS
        return w[0] in READ_ONLY
    return bool(parts) and all(reads(p) for p in parts)


RUNS_CODE = re.compile(r"(?:^|[;&|(\s])(?:/[\w./-]*/)?(?:python3?|perl|node|deno|bun|Rscript|ruby|julia|php|java|"
                       r"bash\s+\S|sh\s+\S|pytest|py\.test|make|cmake|ctest|cargo|go\s+(?:run|test|build)|npm|npx|yarn|pnpm|"
                       r"gcc|g\+\+|clang|rustc|javac|mvn|gradle|curl|wget|\.\./[\w./-]+|\./[\w./-]+|/app/[\w./-]+\.(?:sh|py|out|bin))\b", re.M)


def inert(command: str) -> bool:
    """True for empty input, control keys such as C-c, and cleanup commands like rm or chmod."""
    if re.fullmatch(r"\s*(C-[a-z]\s*)*", command):
        return True
    parts = [p.strip() for p in re.split(r"\|\||&&|[|;\n]", command) if p.strip()]
    return all(p.split()[0] in INERT for p in parts)


def runs_code(command: str) -> bool:
    """True when a command executes code: an interpreter, a build or test tool, a request, or a local program."""
    return bool(RUNS_CODE.search(command))


def final_message(t: Trajectory) -> str:
    for s in reversed(t.steps):
        if s.source == "agent" and s.message:
            return atif.canonical(s.message)
    return ""
