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


def _has_process_substitution(part: str) -> bool:
    """True if unquoted >( or <( appears in a shell segment."""
    return bool(re.search(r"[<>]\(", _mask_quotes(part)))


def _awk_read_only(args: list[str]) -> bool:
    end_opts = False
    for x in args:
        if x == "inplace":
            return False
        if re.search(r"\bsystem\s*\(|\bgetline\b|>>|(?<!\|)\|(?!\|)|>", x):
            return False
        if not end_opts and x == "--":
            end_opts = True
            continue
        if not end_opts and x.startswith("-") and len(x) > 1:
            if x.startswith(("-f", "-E", "-l", "-i", "-W", "--file", "--exec", "--load", "--include")):
                return False
            if not x.startswith("--"):
                for ch in x[1:]:
                    if ch in ("f", "E", "l", "i", "W"):
                        return False
                    if ch in ("F", "v", "e"):
                        break
    return True


def _sed_expr_read_only(expr: str) -> bool:
    i, n = 0, len(expr)
    safe_cmds = set("pPdDnNqQ=lhHgGxz")
    safe_s_flags = set("giImMp0123456789")
    while i < n:
        while i < n and expr[i] in " \t\r\n;{}!":
            i += 1
        if i >= n:
            break
        # Optional address(es): numbers, $, /, \c, comma, ~, +
        while i < n:
            if expr[i] in "0123456789$,+~ \t":
                i += 1
            elif expr[i] == "/":
                i += 1
                while i < n and expr[i] != "/":
                    if expr[i] == "\\":
                        i += 1
                    i += 1
                if i >= n:
                    return False
                i += 1
            elif expr[i] == "\\" and i + 1 < n:
                delim = expr[i + 1]
                i += 2
                while i < n and expr[i] != delim:
                    if expr[i] == "\\":
                        i += 1
                    i += 1
                if i >= n:
                    return False
                i += 1
            else:
                break
        while i < n and expr[i] in " \t!":
            i += 1
        if i >= n:
            break
        cmd = expr[i]
        if cmd in "{};":
            i += 1
            continue
        if cmd in safe_cmds:
            i += 1
            if cmd in ("q", "Q"):
                while i < n and expr[i] in " \t0123456789":
                    i += 1
            continue
        if cmd in ("s", "y"):
            i += 1
            if i >= n:
                return False
            delim = expr[i]
            i += 1
            for _ in range(2):
                while i < n and expr[i] != delim:
                    if expr[i] == "\\":
                        i += 1
                    i += 1
                if i >= n:
                    return False
                i += 1
            if cmd == "s":
                while i < n and expr[i] not in ";\n}":
                    if expr[i] in " \t":
                        i += 1
                        continue
                    if expr[i] not in safe_s_flags:
                        return False
                    i += 1
            continue
        return False
    return True


def _sed_read_only(args: list[str]) -> bool:
    scripts: list[str] = []
    i = 0
    saw_expr_flag = False
    end_opts = False
    while i < len(args):
        x = args[i]
        if not end_opts and x == "--":
            end_opts = True
            i += 1
            continue
        if not end_opts and x.startswith("-") and len(x) > 1:
            if x.startswith("--"):
                if x in {"--file", "--in-place"} or x.startswith(("--in-place=", "--file=")):
                    return False
                if x == "--expression":
                    if i + 1 >= len(args):
                        return False
                    scripts.append(args[i + 1])
                    saw_expr_flag = True
                    i += 2
                    continue
                if x.startswith("--expression="):
                    scripts.append(x.split("=", 1)[1])
                    saw_expr_flag = True
                    i += 1
                    continue
                if x not in {"--quiet", "--silent", "--regexp-extended", "--posix", "--separate", "--unbuffered", "--null-data"}:
                    return False
                i += 1
                continue
            cluster = x[1:]
            consumed_next = False
            for k, ch in enumerate(cluster):
                if ch in ("i", "f"):
                    return False
                if ch == "e":
                    rest = cluster[k + 1:]
                    if rest:
                        scripts.append(rest)
                    else:
                        if i + 1 >= len(args):
                            return False
                        scripts.append(args[i + 1])
                        consumed_next = True
                    saw_expr_flag = True
                    break
            i += 2 if consumed_next else 1
            continue
        if not saw_expr_flag and not scripts:
            scripts.append(x)
        i += 1
    return bool(scripts) and all(_sed_expr_read_only(s) for s in scripts)


def _sort_read_only(args: list[str]) -> bool:
    for x in args:
        if x == "--":
            break
        if x.startswith(("--output", "--compress-program")):
            return False
        if x.startswith("-") and not x.startswith("--") and len(x) > 1 and "o" in x[1:]:
            return False
    return True


def _git_read_only(args: list[str]) -> bool:
    i = 0
    # Strict allowlist for global git options before subcommand; reject -c / --config-env / --exec-path.
    while i < len(args) and args[i].startswith("-"):
        opt = args[i]
        if opt in {"-C", "--git-dir", "--work-tree"}:
            if i + 1 >= len(args):
                return False
            i += 2
            continue
        if opt in {"-P", "--no-pager", "--literal-pathspecs", "--no-optional-locks"} or opt.startswith(("--git-dir=", "--work-tree=")):
            i += 1
            continue
        return False
    if i >= len(args):
        return False
    sub, rest = args[i], args[i + 1:]
    if sub not in GIT_READS:
        return False
    if any(x.startswith("--output") or x in {"--ext-diff", "--textconv"} for x in rest):
        return False
    if sub == "branch":
        mutating_flags = {"-d", "-D", "--delete", "-m", "-M", "--move", "-c", "-C", "--copy",
                          "-u", "--set-upstream", "--unset-upstream", "-f", "--force",
                          "--edit-description", "--create-reflog"}
        has_list = any(x in {"-l", "--list"} for x in rest)
        positional = 0
        j = 0
        while j < len(rest):
            x = rest[j]
            if x in mutating_flags or x.startswith(("--set-upstream-to", "--delete=", "--move=", "--copy=")):
                return False
            if x.startswith("-") and not x.startswith("--") and any(ch in x[1:] for ch in ("d", "D", "m", "M", "c", "C", "u", "f")):
                return False
            if x in {"--contains", "--no-contains", "--merged", "--no-merged", "--points-at", "--sort", "--format"}:
                j += 2
                continue
            if not x.startswith("-"):
                positional += 1
            j += 1
        if positional > 0 and not has_list:
            return False
    elif sub == "remote":
        non_opts = [x for x in rest if not x.startswith("-")]
        if non_opts and non_opts[0] != "get-url":
            return False
        if any(x not in {"-v", "--verbose", "--push", "--all"} for x in rest if x.startswith("-")):
            return False
    elif sub == "reflog":
        non_opts = [x for x in rest if not x.startswith("-")]
        if non_opts and non_opts[0] in {"expire", "delete", "drop"}:
            return False
    return True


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
        if _has_command_substitution(part) or _has_process_substitution(part) or _file_redirect(part):
            return False
        head, args = _command_head(part)
        name = PurePosixPath(head).name if head else ""
        if name == "find" and any(
            x in {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls"}
            for x in args
        ):
            return False
        if name == "sort":
            return _sort_read_only(args)
        if name == "awk":
            return _awk_read_only(args)
        if name == "sed":
            return _sed_read_only(args)
        if name == "git":
            return _git_read_only(args)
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
    return bool(parts) and all(
        not _has_command_substitution(p)
        and not _has_process_substitution(p)
        and not _file_redirect(p)
        and PurePosixPath(_command_head(p)[0]).name in INERT
        for p in parts
    )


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
