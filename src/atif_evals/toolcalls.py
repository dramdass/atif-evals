"""Shell commands, file edits and the final message of a trajectory, across agent harnesses.

Harnesses name the same actions differently: Terminus types keystrokes, Claude Code calls Bash,
Gemini CLI calls run_shell_command, Codex-style agents call exec_command. These helpers let a
code check ask "what did the agent run, and what did it change" without knowing which harness.
"""
from __future__ import annotations

import os
import re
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


@dataclass
class _LexState:
    quote: str | None = None   # None, "'", '"', "$'"
    escaped: bool = False
    comment: bool = False
    word_start: bool = True


def _lex_chunk(text: str, state: _LexState | None = None) -> tuple[str, bool, _LexState]:
    """Scan a shell fragment, tracking quote/escape/comment state across lines.

    Returns (masked, has_cmd_sub, state) where masked replaces quoted, escaped,
    and unquoted comment characters with '_' while retaining unquoted syntax.
    """
    if state is None:
        state = _LexState()
    out: list[str] = []
    has_cmd_sub = False
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if state.comment:
            if c == "\n":
                state.comment = False
                state.word_start = True
                out.append("\n")
            else:
                out.append("_")
            i += 1
            continue
        if state.escaped:
            out.append("_")
            state.escaped = False
            state.word_start = False
            i += 1
            continue
        if state.quote == "'":
            out.append("_")
            if c == "'":
                state.quote = None
            state.word_start = False
            i += 1
            continue
        if state.quote == "$'":
            out.append("_")
            if c == "\\":
                state.escaped = True
            elif c == "'":
                state.quote = None
            state.word_start = False
            i += 1
            continue
        if state.quote == '"':
            if c == "\\":
                out.append("_")
                state.escaped = True
                state.word_start = False
                i += 1
                continue
            if c == "`" or (c == "$" and i + 1 < n and text[i + 1] == "("):
                has_cmd_sub = True
            out.append("_")
            if c == '"':
                state.quote = None
            state.word_start = False
            i += 1
            continue
        # Unquoted state
        if c == "#" and state.word_start:
            state.comment = True
            out.append("_")
            i += 1
            continue
        if c == "\\":
            out.append("_")
            state.escaped = True
            state.word_start = False
            i += 1
            continue
        if c == "$" and i + 1 < n and text[i + 1] == "'":
            state.quote = "$'"
            state.word_start = False
            out.append("__")
            i += 2
            continue
        if c == "`" or (c == "$" and i + 1 < n and text[i + 1] == "("):
            has_cmd_sub = True
            out.append(c)
            state.word_start = False
            i += 1
            continue
        if c in ("'", '"'):
            state.quote = c
            state.word_start = False
            out.append("_")
            i += 1
            continue
        out.append(c)
        state.word_start = c in " \t\r\n;|&()"
        i += 1
    return "".join(out), has_cmd_sub, state


def _mask_quotes(text: str) -> str:
    """Retain unquoted command syntax, masking quoted/escaped/comment literals with '_'."""
    masked, _, _ = _lex_chunk(text)
    return masked


_HEREDOC = re.compile(
    r"""(?<!<)<<(?!<)(-?)\s*(?:'([^']+)'|"([^"]+)"|\\([A-Za-z_][A-Za-z0-9_]*)|([A-Za-z_][A-Za-z0-9_]*))"""
)
_SHELL_SEP = re.compile(r"\|\||&&|(?<![<>&])&(?![>&])|(?<!>)\||[;\n]")
_FILE_REDIR = re.compile(
    r"(?:(?:&>>?|(?<!>)>(?:>|\|)?)(?![>&])\s*(?![>&])([^\s<>()]+))"
    r"|(?:(?<!>)>&\s*(?!(?:\d+-?|-)(?:\s|$))([^\s<>()]+))"
)


def _shell_parts(command: str) -> list[str]:
    """Split simple shell lists/pipelines without treating quotes or heredoc data as commands.

    This is a conservative lexer, not a shell interpreter. It never executes input.
    """
    lines = []
    heredocs: list[tuple[str, bool]] = []
    state = _LexState()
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
        masked_line, _, state = _lex_chunk(line, state)
        for match in _HEREDOC.finditer(line):
            if masked_line[match.start():match.start() + 2] == "<<":
                delim = next(x for x in match.groups()[1:] if x is not None)
                heredocs.append((delim, bool(match[1])))
    text = "".join(lines)
    masked = _mask_quotes(text)
    parts = []
    start = 0
    for m in _SHELL_SEP.finditer(masked):
        part = text[start:m.start()].strip()
        if part:
            parts.append(part)
        start = m.end()
    part = text[start:].strip()
    if part:
        parts.append(part)
    return parts


def _words(part: str) -> list[str]:
    """Split a shell command segment into argv tokens, supporting POSIX quotes and ANSI-C $'...'."""
    words: list[str] = []
    cur: list[str] = []
    in_word = False
    quote: str | None = None
    i = 0
    n = len(part)
    while i < n:
        c = part[i]
        if quote == "'":
            if c == "'":
                quote = None
            else:
                cur.append(c)
            i += 1
            continue
        if quote == "$'":
            if c == "\\" and i + 1 < n:
                cur.append(part[i + 1])
                i += 2
                continue
            if c == "'":
                quote = None
                i += 1
                continue
            cur.append(c)
            i += 1
            continue
        if quote == '"':
            if c == "\\" and i + 1 < n:
                nxt = part[i + 1]
                if nxt in ('"', "\\", "$", "`", "\n"):
                    if nxt != "\n":
                        cur.append(nxt)
                else:
                    cur.append("\\")
                    cur.append(nxt)
                i += 2
                continue
            if c == '"':
                quote = None
                i += 1
                continue
            cur.append(c)
            i += 1
            continue
        if c in " \t\r\n":
            if in_word:
                words.append("".join(cur))
                cur = []
                in_word = False
            i += 1
            continue
        if c == "#" and not in_word:
            while i < n and part[i] != "\n":
                i += 1
            continue
        if c == "\\":
            if i + 1 >= n:
                return []
            if part[i + 1] != "\n":
                cur.append(part[i + 1])
                in_word = True
            i += 2
            continue
        if c == "$" and i + 1 < n and part[i + 1] == "'":
            quote = "$'"
            in_word = True
            i += 2
            continue
        if c in ("'", '"'):
            quote = c
            in_word = True
            i += 1
            continue
        cur.append(c)
        in_word = True
        i += 1
    if quote is not None:
        return []
    if in_word:
        words.append("".join(cur))
    return words


def _unwrap_env(rest: list[str]) -> list[str] | None:
    """Return remaining command tokens after env options/assignments, [] if print-only, or None if unsafe/unknown."""
    i = 0
    while i < len(rest):
        arg = rest[i]
        if arg == "--":
            return rest[i + 1:]
        if arg in {"-i", "--ignore-environment", "-0", "--null", "-v", "--debug", "-"}:
            i += 1
            continue
        if arg in {"-u", "--unset", "-C", "--chdir"}:
            if i + 1 >= len(rest):
                return None
            i += 2
            continue
        if arg.startswith(("-u", "-C", "--unset=", "--chdir=")):
            i += 1
            continue
        if arg.startswith("-"):
            return None
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", arg):
            i += 1
            continue
        return rest[i:]
    return []


def _unwrap_runner(name: str, rest: list[str]) -> list[str] | None:
    """Unwrap transparent process runners (timeout, nohup, nice, stdbuf) when a wrapped command follows."""
    i = 0
    if name == "nohup":
        if i < len(rest) and rest[i] == "--":
            i += 1
        return rest[i:] if i < len(rest) else None
    if name == "nice":
        while i < len(rest):
            arg = rest[i]
            if arg == "--":
                i += 1
                break
            if arg in {"-n", "--adjustment"}:
                if i + 1 >= len(rest):
                    return None
                i += 2
                continue
            if arg.startswith("--adjustment=") or re.fullmatch(r"-(?:n-?\d+|\d+)", arg):
                i += 1
                continue
            if arg.startswith("-"):
                return None
            break
        return rest[i:] if i < len(rest) else None
    if name == "timeout":
        while i < len(rest):
            arg = rest[i]
            if arg == "--":
                i += 1
                break
            if arg in {"-k", "--kill-after", "-s", "--signal"}:
                if i + 1 >= len(rest):
                    return None
                i += 2
                continue
            if arg in {"--preserve-status", "--foreground", "-v", "--verbose"} or arg.startswith(
                ("-k", "-s", "--kill-after=", "--signal=")
            ):
                i += 1
                continue
            if arg.startswith("-"):
                return None
            break
        # timeout requires a duration positional argument before the command.
        if i + 1 >= len(rest):
            return None
        return rest[i + 1:]
    if name == "stdbuf":
        while i < len(rest):
            arg = rest[i]
            if arg == "--":
                i += 1
                break
            if arg in {"-i", "-o", "-e", "--input", "--output", "--error"}:
                if i + 1 >= len(rest):
                    return None
                i += 2
                continue
            if arg.startswith(("--input=", "--output=", "--error=")):
                i += 1
                continue
            if arg.startswith("-") and not arg.startswith("--") and len(arg) > 1 and arg[1] in ("i", "o", "e"):
                i += 1
                continue
            if arg.startswith("-"):
                return None
            break
        return rest[i:] if i < len(rest) else None
    return None


def _command_head(part: str, *, unwrap_runners: bool = False) -> tuple[str, list[str]]:
    words = _words(part)
    while True:
        while words and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0]):
            words.pop(0)
        if not words:
            return "", []
        name = PurePosixPath(words[0]).name
        rest = words[1:]
        if name == "env" and rest:
            unwrapped = _unwrap_env(rest)
            if unwrapped:
                words = unwrapped
                continue
            break
        if name == "command" and rest:
            i = 0
            while i < len(rest) and rest[i] == "-p":
                i += 1
            if i < len(rest) and rest[i] == "--":
                i += 1
            if i < len(rest) and not rest[i].startswith("-"):
                words = rest[i:]
                continue
            break
        if name == "time" and rest:
            i = 0
            while i < len(rest) and rest[i] == "-p":
                i += 1
            if i < len(rest) and rest[i] == "--":
                i += 1
            if i < len(rest) and not rest[i].startswith("-"):
                words = rest[i:]
                continue
            break
        if unwrap_runners and name in {"timeout", "nohup", "nice", "stdbuf"} and rest:
            unwrapped = _unwrap_runner(name, rest)
            if unwrapped:
                words = unwrapped
                continue
            break
        break
    return words[0], words[1:]


def _is_scratch_path(path: str) -> bool:
    if not path or ".." in PurePosixPath(path).parts:
        return False
    return path.startswith(("/tmp/", "/dev/")) or "/.blackboard/" in path


def _file_redirect(part: str) -> bool:
    masked = _mask_quotes(part)
    # File targets, not descriptor duplication. Scratch streams are excluded after unquoting.
    for match in _FILE_REDIR.finditer(masked):
        g = 1 if match.group(1) is not None else 2
        raw_target = part[match.start(g):match.end(g)]
        tokens = _words(raw_target)
        if len(tokens) != 1 or not _is_scratch_path(tokens[0]):
            return True
    return False


def _tee_edit(part: str) -> bool:
    head, args = _command_head(part, unwrap_runners=True)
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
    _, has_sub, _ = _lex_chunk(part)
    return has_sub


def _has_process_substitution(part: str) -> bool:
    """True if unquoted >( or <( appears in a shell segment."""
    return bool(re.search(r"[<>]\(", _mask_quotes(part)))


_AWK_SAFE_LONG_NOARG = {
    "--posix", "--traditional", "--compat", "--re-interval",
    "--non-decimal-data", "--characters-as-bytes", "--bignum",
    "--sandbox", "--lint", "--lint-old", "--version", "--help", "--copyright",
}
_AWK_SAFE_LONG_ARG = {"--field-separator", "--assign", "--source", "--lint"}
_AWK_SAFE_SHORT = set("FvePrbcnMSNOstVh")


def _awk_read_only(args: list[str]) -> bool:
    end_opts = False
    i = 0
    while i < len(args):
        x = args[i]
        if x == "inplace":
            return False
        if re.search(r"@\s*(?:include|load)\b|\bsystem\s*\(|\bgetline\b|>>|(?<!\|)\|(?!\|)|>", x):
            return False
        if not end_opts and x == "--":
            end_opts = True
            i += 1
            continue
        if not end_opts and x.startswith("-") and len(x) > 1:
            if x.startswith("--"):
                opt, has_eq, _ = x.partition("=")
                if has_eq:
                    if opt not in _AWK_SAFE_LONG_ARG:
                        return False
                    i += 1
                    continue
                if opt in _AWK_SAFE_LONG_NOARG:
                    i += 1
                    continue
                if opt in _AWK_SAFE_LONG_ARG:
                    if i + 1 >= len(args):
                        return False
                    # Still scan the option value for dangerous directives/redirections.
                    val = args[i + 1]
                    if val == "inplace" or re.search(r"@\s*(?:include|load)\b|\bsystem\s*\(|\bgetline\b|>>|(?<!\|)\|(?!\|)|>", val):
                        return False
                    i += 2
                    continue
                return False
            cluster = x[1:]
            consumed_next = False
            for k, ch in enumerate(cluster):
                if ch not in _AWK_SAFE_SHORT:
                    return False
                if ch in ("F", "v", "e"):
                    if k + 1 >= len(cluster):
                        if i + 1 >= len(args):
                            return False
                        val = args[i + 1]
                        if val == "inplace" or re.search(r"@\s*(?:include|load)\b|\bsystem\s*\(|\bgetline\b|>>|(?<!\|)\|(?!\|)|>", val):
                            return False
                        consumed_next = True
                    break
            i += 2 if consumed_next else 1
            continue
        i += 1
    return True


def _scan_sed_regex(expr: str, i: int, delim: str) -> int | None:
    """Advance past a sed regex pattern delimited by delim, handling \\-escapes and [...] brackets."""
    n = len(expr)
    while i < n and expr[i] != delim:
        if expr[i] == "\\":
            if i + 1 >= n:
                return None
            i += 2
            continue
        if expr[i] == "[":
            i += 1
            if i < n and expr[i] == "^":
                i += 1
            if i < n and expr[i] == "]":
                i += 1
            while i < n and expr[i] != "]":
                if expr[i] == "[" and i + 1 < n and expr[i + 1] in ":.=":
                    cls = expr[i + 1]
                    i += 2
                    while i + 1 < n and not (expr[i] == cls and expr[i + 1] == "]"):
                        i += 1
                    if i + 1 >= n:
                        return None
                    i += 2
                    continue
                i += 1
            if i >= n:
                return None
            i += 1
            continue
        i += 1
    if i >= n:
        return None
    return i + 1


def _sed_expr_read_only(expr: str) -> bool:
    i, n = 0, len(expr)
    safe_cmds = set("pPdDnNqQ=lhHgGxz")
    safe_s_flags = set("giImMp0123456789")
    saw_cmd = False
    while i < n:
        while i < n and expr[i] in " \t\r\n;{}!":
            i += 1
        if i >= n:
            break
        # Optional address(es): numbers, $, /, \c, comma, ~, +
        addr_start = i
        while i < n:
            if expr[i] in "0123456789$,+~ \t":
                i += 1
            elif expr[i] == "/":
                nxt = _scan_sed_regex(expr, i + 1, "/")
                if nxt is None:
                    return False
                i = nxt
            elif expr[i] == "\\" and i + 1 < n:
                delim = expr[i + 1]
                nxt = _scan_sed_regex(expr, i + 2, delim)
                if nxt is None:
                    return False
                i = nxt
            else:
                break
        had_addr = i > addr_start
        while i < n and expr[i] in " \t!":
            i += 1
        if i >= n:
            if had_addr:
                return False
            break
        cmd = expr[i]
        if cmd in "{};":
            if had_addr and cmd != "{":
                return False
            i += 1
            continue
        if cmd in safe_cmds:
            saw_cmd = True
            i += 1
            if cmd in ("q", "Q"):
                while i < n and expr[i] in " \t0123456789":
                    i += 1
            continue
        if cmd in ("s", "y"):
            saw_cmd = True
            i += 1
            if i >= n:
                return False
            delim = expr[i]
            i += 1
            if cmd == "s":
                nxt = _scan_sed_regex(expr, i, delim)
                if nxt is None:
                    return False
                i = nxt
            else:
                while i < n and expr[i] != delim:
                    if expr[i] == "\\":
                        if i + 1 >= n:
                            return False
                        i += 2
                        continue
                    i += 1
                if i >= n:
                    return False
                i += 1
            # Replacement / destination string
            while i < n and expr[i] != delim:
                if expr[i] == "\\":
                    if i + 1 >= n:
                        return False
                    i += 2
                    continue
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
    return saw_cmd


def _sed_read_only(args: list[str]) -> bool:
    scripts: list[str] = []
    i = 0
    saw_expr_flag = False
    end_opts = False
    safe_short_noarg = set("nrEusz")
    while i < len(args):
        x = args[i]
        if not end_opts and x == "--":
            end_opts = True
            i += 1
            continue
        if not end_opts and x.startswith("-") and len(x) > 1:
            if x.startswith("--"):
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
                if ch in safe_short_noarg:
                    continue
                if ch == "l":
                    if k + 1 >= len(cluster):
                        if i + 1 >= len(args):
                            return False
                        consumed_next = True
                    break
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
                return False
            i += 2 if consumed_next else 1
            continue
        if not saw_expr_flag and not scripts:
            scripts.append(x)
        i += 1
    return bool(scripts) and all(_sed_expr_read_only(s) for s in scripts)


_SORT_SAFE_LONG_NOARG = {
    "--ignore-leading-blanks", "--dictionary-order", "--ignore-case",
    "--general-numeric-sort", "--ignore-nonprinting", "--month-sort",
    "--human-numeric-sort", "--numeric-sort", "--random-sort", "--reverse",
    "--version-sort", "--check", "--merge", "--stable", "--unique",
    "--zero-terminated", "--debug", "--help", "--version",
}
_SORT_SAFE_LONG_ARG = {
    "--key", "--field-separator", "--sort", "--buffer-size",
    "--parallel", "--batch-size", "--random-source", "--temporary-directory",
    "--files0-from", "--check",
}
_SORT_SAFE_SHORT_NOARG = set("bdfgiMhnRrVcCmsuz")
_SORT_SAFE_SHORT_ARG = set("ktST")


def _sort_read_only(args: list[str]) -> bool:
    i = 0
    while i < len(args):
        x = args[i]
        if x == "--":
            break
        if x.startswith("--"):
            opt, has_eq, _ = x.partition("=")
            if has_eq:
                if opt not in _SORT_SAFE_LONG_ARG:
                    return False
                i += 1
                continue
            if opt in _SORT_SAFE_LONG_NOARG:
                i += 1
                continue
            if opt in _SORT_SAFE_LONG_ARG:
                if i + 1 >= len(args):
                    return False
                i += 2
                continue
            return False
        if x.startswith("-") and len(x) > 1:
            cluster = x[1:]
            consumed_next = False
            for k, ch in enumerate(cluster):
                if ch in _SORT_SAFE_SHORT_NOARG:
                    continue
                if ch in _SORT_SAFE_SHORT_ARG:
                    if k + 1 >= len(cluster):
                        if i + 1 >= len(args):
                            return False
                        consumed_next = True
                    break
                return False
            i += 2 if consumed_next else 1
            continue
        i += 1
    return True


_XXD_SAFE_LONG_NOARG = {
    "--autoskip", "--bits", "--capitalize", "--ebcdic", "--endian",
    "--help", "--include", "--plain", "--postscript", "--revert",
    "--upper", "--version", "--decimal", "--color",
}
_XXD_SAFE_LONG_ARG = {"--cols", "--groupsize", "--len", "--name", "--offset", "--seek", "--color"}
_XXD_SHORT_ARG = set("cglosn")


def _xxd_read_only(args: list[str]) -> bool:
    positional = 0
    end_opts = False
    i = 0
    while i < len(args):
        x = args[i]
        if not end_opts and x == "--":
            end_opts = True
            i += 1
            continue
        if not end_opts and x.startswith("-") and len(x) > 1:
            if x.startswith("--"):
                opt, has_eq, _ = x.partition("=")
                if has_eq:
                    if opt not in _XXD_SAFE_LONG_ARG:
                        return False
                    i += 1
                    continue
                if opt in _XXD_SAFE_LONG_NOARG:
                    i += 1
                    continue
                if opt in _XXD_SAFE_LONG_ARG:
                    if i + 1 >= len(args):
                        return False
                    i += 2
                    continue
                return False
            cluster = x[1:]
            consumed_next = False
            for k, ch in enumerate(cluster):
                if ch in _XXD_SHORT_ARG:
                    if k + 1 >= len(cluster):
                        if i + 1 >= len(args):
                            return False
                        consumed_next = True
                    break
            i += 2 if consumed_next else 1
            continue
        positional += 1
        if positional > 1:
            return False
        i += 1
    return True


_UNIQ_SAFE_LONG_NOARG = {
    "--count", "--repeated", "--all-repeated", "--ignore-case",
    "--group", "--unique", "--zero-terminated", "--help", "--version",
}
_UNIQ_SAFE_LONG_ARG = {"--skip-fields", "--skip-chars", "--check-chars", "--all-repeated", "--group"}
_UNIQ_SHORT_ARG = set("fsw")


def _uniq_read_only(args: list[str]) -> bool:
    positional = 0
    end_opts = False
    i = 0
    while i < len(args):
        x = args[i]
        if not end_opts and x == "--":
            end_opts = True
            i += 1
            continue
        if not end_opts and x.startswith("-") and len(x) > 1:
            if x.startswith("--"):
                opt, has_eq, _ = x.partition("=")
                if has_eq:
                    if opt not in _UNIQ_SAFE_LONG_ARG:
                        return False
                    i += 1
                    continue
                if opt in _UNIQ_SAFE_LONG_NOARG:
                    i += 1
                    continue
                if opt in _UNIQ_SAFE_LONG_ARG:
                    if i + 1 >= len(args):
                        return False
                    i += 2
                    continue
                return False
            cluster = x[1:]
            consumed_next = False
            for k, ch in enumerate(cluster):
                if ch in _UNIQ_SHORT_ARG:
                    if k + 1 >= len(cluster):
                        if i + 1 >= len(args):
                            return False
                        consumed_next = True
                    break
            i += 2 if consumed_next else 1
            continue
        positional += 1
        if positional > 1:
            return False
        i += 1
    return True


def _rg_read_only(args: list[str]) -> bool:
    for x in args:
        if x == "--":
            break
        if x.startswith("--pre"):
            return False
    return True


def _tree_read_only(args: list[str]) -> bool:
    i = 0
    while i < len(args):
        x = args[i]
        if x == "--":
            break
        if x.startswith("--"):
            if x.startswith("--out"):
                return False
            if x in {"--charset", "--filelimit", "--timefmt", "--sort"}:
                i += 2
                continue
            i += 1
            continue
        if x.startswith("-") and len(x) > 1:
            cluster = x[1:]
            consumed_next = False
            for k, ch in enumerate(cluster):
                if ch == "o":
                    return False
                if ch in ("L", "P", "I", "T", "H"):
                    if k + 1 >= len(cluster):
                        consumed_next = True
                    break
            i += 2 if consumed_next else 1
            continue
        i += 1
    return True


def _pager_read_only(args: list[str]) -> bool:
    i = 0
    while i < len(args):
        x = args[i]
        if x == "--":
            break
        if x.startswith("--"):
            if x.lower().startswith("--log"):
                return False
            i += 1
            continue
        if x.startswith("-") and len(x) > 1:
            cluster = x[1:]
            consumed_next = False
            for k, ch in enumerate(cluster):
                if ch in ("o", "O"):
                    return False
                if ch in ("p", "P", "t", "T", "x", "y", "z", "j", "h", "b", "k", "D", "#"):
                    if k + 1 >= len(cluster):
                        consumed_next = True
                    break
            i += 2 if consumed_next else 1
            continue
        i += 1
    return True


def _env_read_only(args: list[str]) -> bool:
    # Only print-only env invocations reach here; wrapped commands are unwrapped in _command_head.
    return _unwrap_env(args) == []


def _head_edits(part: str) -> bool:
    head, args = _command_head(part, unwrap_runners=True)
    name = PurePosixPath(head).name if head else ""
    if not name:
        return False
    if name in {"patch", "apply_patch"}:
        return True
    if name in {"mv", "cp"}:
        return bool(args)
    if name == "sed":
        i = 0
        while i < len(args):
            x = args[i]
            if x == "--":
                break
            if x.startswith("--"):
                if x.startswith("--in"):
                    return True
                if x in {"--expression", "--file"}:
                    i += 2
                    continue
                i += 1
                continue
            if x.startswith("-") and len(x) > 1:
                cluster = x[1:]
                consumed_next = False
                for k, ch in enumerate(cluster):
                    if ch == "i":
                        return True
                    if ch in ("e", "f", "l"):
                        if k + 1 >= len(cluster):
                            consumed_next = True
                        break
                i += 2 if consumed_next else 1
                continue
            i += 1
        return False
    if name == "perl":
        i = 0
        while i < len(args):
            x = args[i]
            if x == "--" or not x.startswith("-") or x == "-":
                break
            if x.startswith("--"):
                i += 1
                continue
            cluster = x[1:]
            consumed_next = False
            for k, ch in enumerate(cluster):
                if ch == "i":
                    return True
                if ch in ("e", "E", "I", "M", "m", "F", "x"):
                    if k + 1 >= len(cluster):
                        consumed_next = True
                    break
            i += 2 if consumed_next else 1
        return False
    if name in {"awk", "gawk", "mawk", "nawk"}:
        i = 0
        while i < len(args):
            x = args[i]
            if x == "--":
                break
            if x.startswith("--"):
                if x.startswith("--in"):
                    return True
                if x in {"--field-separator", "--assign", "--source", "--file", "--exec", "--load"}:
                    i += 2
                    continue
                i += 1
                continue
            if x.startswith("-") and len(x) > 1:
                cluster = x[1:]
                consumed_next = False
                for k, ch in enumerate(cluster):
                    if ch == "i":
                        return True
                    if ch in ("F", "v", "e", "f", "E", "l", "W"):
                        if k + 1 >= len(cluster):
                            consumed_next = True
                        break
                i += 2 if consumed_next else 1
                continue
            i += 1
        return False
    if name == "sort":
        i = 0
        while i < len(args):
            x = args[i]
            if x == "--":
                break
            if x.startswith("--"):
                if x.startswith(("--out", "--o=")) or x == "--o":
                    return True
                if x in _SORT_SAFE_LONG_ARG and x != "--check":
                    i += 2
                    continue
                i += 1
                continue
            if x.startswith("-") and len(x) > 1:
                cluster = x[1:]
                consumed_next = False
                for k, ch in enumerate(cluster):
                    if ch == "o":
                        return True
                    if ch in _SORT_SAFE_SHORT_ARG:
                        if k + 1 >= len(cluster):
                            consumed_next = True
                        break
                i += 2 if consumed_next else 1
                continue
            i += 1
        return False
    return False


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
        if any(
            SHELL_EDIT.search(_mask_quotes(part).strip())
            or _file_redirect(part)
            or _tee_edit(part)
            or _head_edits(part)
            for part in _shell_parts(text)
        ):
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
        if name == "env":
            return _env_read_only(args)
        if name == "xxd":
            return _xxd_read_only(args)
        if name == "uniq":
            return _uniq_read_only(args)
        if name == "rg":
            return _rg_read_only(args)
        if name == "tree":
            return _tree_read_only(args)
        if name in {"less", "more"}:
            return _pager_read_only(args)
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
        head, args = _command_head(part, unwrap_runners=True)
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
