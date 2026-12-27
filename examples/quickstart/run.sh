#!/usr/bin/env bash
# The whole loop on the synthetic runs in runs/: convert, check, build, score,
# calibrate, and write Harbor tasks. With no GRADER it makes no model calls and
# scores only the code check. Set GRADER (an Inspect model ID) to add the judge.
#   uv run examples/quickstart/run.sh [work dir]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mkdir -p "${1:-$here/work}" && cd "${1:-$here/work}" && pwd)
cli=${ATIF_EVALS_CMD:-atif-evals}
rm -rf "$work"/{atif,evals,logs,harbor-tasks}

for run in "$here"/runs/*.jsonl; do
  $cli convert "$run" --from claude-stream --prompt "@${run%.jsonl}.prompt.txt" --out "$work/atif" >/dev/null
done
$cli check "$work/atif" --labels "$here/labels"
$cli build "$work/atif" --labels "$here/labels" --out "$work/evals"

cp "$here"/scorers/checks/*.py "$work/evals/checks/"
grader=()
if [[ -n "${GRADER:-}" ]]; then
  cp "$here"/scorers/prompts/*.md "$work/evals/prompts/"
  grader=(--model-role "grader=$GRADER")
fi
inspect eval "$work/evals/task.py" -T split=test ${grader[@]+"${grader[@]}"} --model mockllm/model \
  --log-dir "$work/logs" --display none
shopt -s nullglob
evals=("$work"/logs/*.eval)
if [ "${#evals[@]}" -ne 1 ]; then
  echo "Expected exactly one .eval log in $work/logs, found ${#evals[@]}" >&2
  exit 1
fi
$cli calibrate "${evals[0]}" --split test --eval-dir "$work/evals"

$cli harbor "$work/atif" --eval-dir "$work/evals" --env "$here/env" --out "$work/harbor-tasks"
echo "Harbor tasks: $work/harbor-tasks"
