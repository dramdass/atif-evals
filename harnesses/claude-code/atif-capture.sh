#!/usr/bin/env bash
# Claude Code SessionEnd hook: convert the session transcript to ATIF.
# Captures only in projects that have an atif/ directory.
set -u
payload=$(cat)
read -r transcript cwd < <(python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("transcript_path",""), d.get("cwd",""))' <<<"$payload")
[ -n "$transcript" ] && [ -f "$transcript" ] && [ -d "$cwd/atif" ] || exit 0
cmd=${ATIF_EVALS_CMD:-"uvx --from git+https://github.com/dramdass/atif-evals@v0.1.1 atif-evals"}
$cmd convert "$transcript" --from claude-session --out "$cwd/atif" >>"$cwd/atif/.capture.log" 2>&1 || true
exit 0
