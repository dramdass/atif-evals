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
SHELL_EDIT = re.compile(r"(cat\s*>|\btee\b|sed\s+-i|perl\s+-pi|\bpatch\b|apply_patch|>\s*[\w./~-]+\.\w+\b|python3?\s+-\s*<<|\bmv\b|\bcp\b)")
READ_ONLY = {"cat", "ls", "head", "tail", "less", "more", "grep", "rg", "find", "echo", "printf", "pwd", "wc", "file",
             "stat", "which", "type", "tree", "du", "df", "cd", "env", "printenv", "whoami", "date", "true", "clear", "sleep"}


@dataclass
class Command:
    step_id: int
    text: str
    output: str


@dataclass
class Edit:
    step_id: int
    how: str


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


def commands(t: Trajectory) -> Iterator[Command]:
    for step_id, c, out in _calls(t):
        args = c.arguments if isinstance(c.arguments, dict) else {}
        text = next((args[k] for k in COMMAND_KEYS if isinstance(args.get(k), str)), None)
        if text is not None and c.function_name not in EDIT_TOOLS:
            yield Command(step_id, text, out)


def edits(t: Trajectory) -> Iterator[Edit]:
    for step_id, c, _ in _calls(t):
        if c.function_name in EDIT_TOOLS:
            yield Edit(step_id, c.function_name)
            continue
        args = c.arguments if isinstance(c.arguments, dict) else {}
        text = next((args[k] for k in COMMAND_KEYS if isinstance(args.get(k), str)), "")
        if SHELL_EDIT.search(text):
            yield Edit(step_id, "shell")


def read_only(command: str) -> bool:
    """True when every command in a shell pipeline or list only reads or prints."""
    parts = [p.strip() for p in re.split(r"\|\||&&|[|;\n]", command) if p.strip()]
    return bool(parts) and all(p.split()[0] in READ_ONLY for p in parts)


def final_message(t: Trajectory) -> str:
    for s in reversed(t.steps):
        if s.source == "agent" and s.message:
            return atif.canonical(s.message)
    return ""
