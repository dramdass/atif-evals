#!/usr/bin/env bash
# Claude Code SessionEnd hook: convert the session transcript to ATIF.
# Captures only in projects that have an atif/ directory.
set -uf
payload=$(cat)
transcript=""
cwd=""
{
  IFS= read -r -d '' transcript || true
  IFS= read -r -d '' cwd || true
} < <(python3 -c 'import json,sys; d=json.load(sys.stdin); sys.stdout.write(str(d.get("transcript_path",""))+"\0"+str(d.get("cwd",""))+"\0")' <<<"$payload" 2>/dev/null)
[ -n "$transcript" ] && [ -n "$cwd" ] && [ -f "$transcript" ] && [ ! -L "$transcript" ] || exit 0
[ -d "$cwd/atif" ] && [ ! -L "$cwd/atif" ] && [ ! -L "$cwd/atif/.capture.log" ] || exit 0
# Transcripts hold whatever the agent read, so keep them private and out of git.
# An existing .gitignore is left alone.
umask 077
[ -e "$cwd/atif/.gitignore" ] || (set -C; printf '*\n' >"$cwd/atif/.gitignore") 2>/dev/null || true
cmd_str=${ATIF_EVALS_CMD:-"uvx --from git+https://github.com/dramdass/atif-evals@v0.2.0 atif-evals"}
read -r -a cmd <<<"$cmd_str"
[ "${#cmd[@]}" -gt 0 ] || exit 0
"${cmd[@]}" convert "$transcript" --from claude-session --out "$cwd/atif" >>"$cwd/atif/.capture.log" 2>&1 || true
exit 0
