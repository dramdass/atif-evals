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
cmd_str=${ATIF_EVALS_CMD:-"uvx --from git+https://github.com/dramdass/atif-evals@v0.1.11 atif-evals"}
read -r -a cmd <<<"$cmd_str"
[ "${#cmd[@]}" -gt 0 ] || exit 0
"${cmd[@]}" convert "$transcript" --from claude-session --out "$cwd/atif" >>"$cwd/atif/.capture.log" 2>&1 || true
exit 0
