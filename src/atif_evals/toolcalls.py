"""Shell commands, file edits and the final message of a trajectory, across agent harnesses.

Harnesses name the same actions differently: Terminus types keystrokes, Claude Code calls Bash,
Gemini CLI calls run_shell_command, Codex-style agents call exec_command. These helpers let a
code check ask "what did the agent run, and what did it change" without knowing which harness.
"""
from __future__ import annotations

import os
import re
import shlex
from pathlib import PurePosixPath
from dataclasses import dataclass
from typing import Iterator

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Trajectory

from . import atif

COMMAND_KEYS = ("keystrokes", "command", "cmd", "chars")
EDIT_TOOLS = {"write_file", "edit_file", "replace", "Write", "Edit", "MultiEdit", "NotebookEdit", "apply_patch",
              "str_replace_editor", "create_file"}
# Writes to /tmp, /dev or an agent's own notes (Wecode's /app/.blackboard) are scratch, not edits
# to the task's files. mv, cp, tee and patch count only in command position, not as flags like -mv.
_SCRATCH = r"(?!\s*/(?:tmp|dev)/|\s*\S*/\.blackboard/)"
_CMD = r"(?:^|[;&|(]\s*|\n\s*)"
SHELL_EDIT = re.compile(rf"(sed\s+-i|perl\s+-pi|{_CMD}patch\b|"
                        rf"apply_patch|python3?\s+-\s*<<|{_CMD}(?:mv|cp)\s)", re.M)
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


def _mask_quotes(text: str) -> str:
    """Retain unquoted command syntax, masking quoted/escaped literals with '_'."""
    out = []
    quote = None
    escaped = False
    for c in text:
        if escaped:
            out.append("_")
            escaped = False
        elif c == "\\" and quote != "'":
            out.append("_")
            escaped = True
        elif quote:
            out.append("_")
            if c == quote:
                quote = None
        elif c in ("'", '"'):
            quote = c
            out.append("_")
        else:
            out.append(c)
    return "".join(out)


_HEREDOC = re.compile(r"""(?<!<)<<(-?)\s*(?:'([^']+)'|"([^"]+)"|([A-Za-z_][A-Za-z0-9_]*))""")


def _shell_parts(command: str) -> list[str]:
    """Split simple shell lists/pipelines without treating quotes or heredoc data as commands.

    This is a conservative lexer, not a shell interpreter. It never executes input.
    """
    lines = []
    heredocs: list[tuple[str, bool]] = []
    for line in command.splitlines(keepends=True):
        if heredocs:
            delim, strip_tabs = heredocs[0]
            candidate = line.rstrip("\r\n")
            if strip_tabs:
                candidate = candidate.lstrip("\t")
            if candidate == delim:
                heredocs.pop(0)
            continue
        lines.append(line)
        masked = _mask_quotes(line)
        for match in _HEREDOC.finditer(line):
            if masked[match.start():match.start()+2] == "<<":
                heredocs.append((next(x for x in match.groups()[1:] if x is not None), bool(match[1])))
    text = "".join(lines)
    masked = _mask_quotes(text)
    parts = []
    start = 0
    for m in re.finditer(r"\|\||&&|[;|\n]", masked):
        part = text[start:m.start()].strip()
        if part:
            parts.append(part)
        start = m.end()
    part = text[start:].strip()
    if part:
        parts.append(part)
    return parts


def _words(part: str) -> list[str]:
    try:
        return shlex.split(part, comments=True)
    except ValueError:
        return []


def _command_head(part: str) -> tuple[str, list[str]]:
    words = _words(part)
    while words and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0]):
        words.pop(0)
    if not words:
        return "", []
    if PurePosixPath(words[0]).name == "env" and len(words) > 1:
        rest = words[1:]
        while rest and (rest[0] in {"-i", "--ignore-environment", "--"} or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", rest[0])):
            rest.pop(0)
        if rest:
            return rest[0], rest[1:]
    if PurePosixPath(words[0]).name in {"command", "time"} and len(words) > 1 and not words[1].startswith("-"):
        return words[1], words[2:]
    return words[0], words[1:]


def _is_scratch_path(path: str) -> bool:
    if not path or ".." in PurePosixPath(path).parts:
        return False
    return path.startswith(("/tmp/", "/dev/")) or "/.blackboard/" in path


def _file_redirect(part: str) -> bool:
    masked = _mask_quotes(part)
    # File targets, not descriptor duplication. Scratch streams are excluded after unquoting.
    for match in re.finditer(r"(?<!>)>>?(?![>&])\s*(?![>&])([^\s<>()]+)", masked):
        raw_target = part[match.start(1):match.end(1)]
        tokens = _words(raw_target)
        if len(tokens) != 1 or not _is_scratch_path(tokens[0]):
            return True
    return False


def _tee_edit(part: str) -> bool:
    head, args = _command_head(part)
    if not head:
        return bool(re.search(rf"{_CMD}tee\s+(?:-a\s+)?{_SCRATCH}\S", _mask_quotes(part)))
    if PurePosixPath(head).name != "tee":
        return False
    targets = []
    end_opts = False
    for arg in args:
        if not end_opts and arg == "--":
            end_opts = True
            continue
        if not end_opts and arg.startswith("-") and arg != "-":
            continue
        targets.append(arg)
    return any(not _is_scratch_path(target) for target in targets)


def _has_command_substitution(part: str) -> bool:
    """True if unquoted or double-quoted $( or ` appears in a shell segment."""
    quote = None
    escaped = False
    i = 0
    n = len(part)
    while i < n:
        c = part[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if quote == "'":
            if c == "'":
                quote = None
            i += 1
            continue
        if c == "\\":
            escaped = True
            i += 1
            continue
        if c == "`":
            return True
        if c == "$" and i + 1 < n and part[i + 1] == "(":
            return True
        if quote is None and c in ("'", '"'):
            quote = c
        elif quote == '"' and c == '"':
            quote = None
        i += 1
    return False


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
        if any(SHELL_EDIT.search(_mask_quotes(part).strip()) or _file_redirect(part) or _tee_edit(part)
               for part in _shell_parts(text)):
            yield Edit(step_id, "shell", n)


def read_only(command: str) -> bool:
    """True only for recognized read/inspection commands in a simple shell list."""
    parts = _shell_parts(command)
    def reads(part):
        if _has_command_substitution(part) or _file_redirect(part):
            return False
        head, args = _command_head(part)
        name = PurePosixPath(head).name if head else ""
        if name == "find" and any(x in {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprintf"} for x in args):
            return False
        if name == "sort" and any(x == "-o" or x.startswith("--output") for x in args):
            return False
        if name in EDITS_WITH_I:
            return not any(x.startswith("-i") or x == "inplace" for x in args)
        if name == "git":
            sub = next((x for x in args if not x.startswith("-") and "=" not in x), "")
            return sub in GIT_READS and not any(x.startswith("--output") for x in args)
        return name in READ_ONLY
    return bool(parts) and all(reads(p) for p in parts)


RUN_COMMANDS = {"perl", "node", "deno", "bun", "Rscript", "ruby", "julia", "php", "java",
                "bash", "sh", "pytest", "py.test", "make", "cmake", "ctest", "cargo",
                "npm", "npx", "yarn", "pnpm", "gcc", "g++", "clang", "rustc", "javac",
                "mvn", "gradle", "curl", "wget", "coqc", "lean", "dafny"}


def inert(command: str) -> bool:
    """True for empty input, control keys and a list of recognized cleanup commands."""
    if re.fullmatch(r"\s*(C-[a-z]\s*)*", command):
        return True
    parts = _shell_parts(command)
    return bool(parts) and all(PurePosixPath(_command_head(p)[0]).name in INERT for p in parts)


def runs_code(command: str) -> bool:
    """Recognize executable command heads, not source or text printed by shell commands."""
    for part in _shell_parts(command):
        head, args = _command_head(part)
        name = PurePosixPath(head).name if head else ""
        if re.fullmatch(r"python(?:3(?:\.\d+)?)?", name) or name in RUN_COMMANDS:
            return True
        if name == "go" and args and args[0] in {"run", "test", "build"}:
            return True
        if name == "uv" and args and args[0] == "run":
            return True
        if head.startswith(("./", "../")) or (head.startswith("/app/") and PurePosixPath(head).suffix in {".sh",".py",".out",".bin"}):
            return True
    return False


def final_message(t: Trajectory) -> str:
    for s in reversed(t.steps):
        if s.source == "agent" and s.message:
            return atif.canonical(s.message)
    return ""
