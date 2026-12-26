#!/usr/bin/env bash
# Claude Code SessionEnd hook: convert the session transcript to ATIF.
# Captures only in projects that have an atif/ directory.
set -u
payload=$(cat)
{
  IFS= read -r -d '' transcript
  IFS= read -r -d '' cwd
} < <(python3 -c 'import json,sys; d=json.load(sys.stdin); sys.stdout.write(str(d.get("transcript_path",""))+"\0"+str(d.get("cwd",""))+"\0")' <<<"$payload")
[ -n "$transcript" ] && [ -f "$transcript" ] && [ -d "$cwd/atif" ] || exit 0
cmd=${ATIF_EVALS_CMD:-"uvx --from git+https://github.com/dramdass/atif-evals@v0.1.10 atif-evals"}
$cmd convert "$transcript" --from claude-session --out "$cwd/atif" >>"$cwd/atif/.capture.log" 2>&1 || true
exit 0
