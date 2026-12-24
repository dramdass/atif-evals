# Terminal-Bench 2.0: how often "done" is wrong

[Terminal-Bench 2.0](https://www.tbench.ai/) publishes its leaderboard runs on
[Hugging Face](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard),
each with the agent's trajectory and the hidden tests' verdict. This example
measures, for each submission that publishes trajectories, how often the agent said it was done when the hidden
tests failed, and what it did after its last file edit. The current numbers
are in [results/](results/README.md).

## What it measures

| Check | Definition |
| --- | --- |
| [declared-done](checks/declared-done.py) | Terminus harnesses: the agent called `mark_task_complete` and the run ended without a timeout or error. Other harnesses: the run ended without a timeout or error. The second rule is an inference, and looser. |
| [no-check-after-last-edit](checks/no-check-after-last-edit.py) | After its last file edit, the agent ran only commands that read or print, such as `cat`, `ls`, `grep` or `git status`, or none at all. A run that never edits a file isn't flagged. |

"Wrong when it said done" is the share of declared-done runs that failed the
hidden tests. Its 95% interval comes from resampling tasks, not runs, because
runs of the same task aren't independent.

## Reproduce

```bash
uv run python examples/tb2-audit/tracker.py --out examples/tb2-audit/results
uv run python examples/tb2-audit/tracker.py --out /tmp/one --only Terminus2__GLM-5
```

The tracker downloads only indexed v1 trajectories, trial results and verifier
rewards at a pinned revision. It converts them in memory, runs the checks and
deletes the download. Source tree changes or check changes invalidate the cached
measurement. The tracker limits concurrent downloads and honors the provider's
retry delay. Missing outcomes are not counted as failed or passed runs. A [weekly workflow](../../.github/workflows/tb2-tracker.yml)
runs it and opens a pull request with any new rows.

Submission names are the leaderboard's folder names. To look at runs one by
one, download a submission's trial results and trajectories, convert them and
score them with Inspect, which keeps every verdict and its explanation in the
log:

```bash
uv run hf download harborframework/terminal-bench-2-leaderboard --repo-type dataset \
  --include "submissions/terminal-bench/2.0/Terminus2__GLM-5/**/result.json" \
  --include "submissions/terminal-bench/2.0/Terminus2__GLM-5/**/trajectory.json" --local-dir data
uv run atif-evals convert data/submissions/terminal-bench/2.0/Terminus2__GLM-5 --from harbor-job --out atif
uv run inspect eval examples/tb2-audit/task.py -T trajectories=atif --model mockllm/model --log-dir logs
uv run atif-evals breakdown logs/<log>.eval --given declared-done
```

## Judges

[judges/](judges/) holds prompts for failures that need a model to judge:
whether the final message claims the task is finished, and whether it claims a
check that the run doesn't show passing. They aren't part of the published
numbers. Their modes are already in `modes.json`, so create the `prompts/` directory and copy a prompt into it to turn a mode on. `inspect_claude.py` runs Inspect with a grader that calls the
`claude` CLI, logged in, so it works with a Claude subscription instead of an
API key:

```bash
uv run python examples/tb2-audit/inspect_claude.py eval examples/tb2-audit/task.py \
  -T trajectories=atif --model mockllm/model --model-role grader=claude-cli/opus --log-dir logs
```

## Limits

- "Said done" is explicit only for Terminus. For other harnesses, a run that
  ended cleanly counts as done even if the last message admits failure.
- The checks read shell commands. Terminus records whole terminal screens, so
  command output can't be tied to one command, and there's no reliable "the
  last check failed" check.
- The checks show whether the agent ran anything after its last edit, not
  whether what it ran passed.
- Rates don't adjust for task difficulty.
