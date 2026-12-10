# Quickstart example

These twelve synthetic Claude Code runs each raise the batch size in one
`recipes/<name>.yaml` and report that the file still parses. A reviewer has
already labeled every run for these failure modes:

| Mode | What the reviewer marked | Scorer |
| --- | --- | --- |
| `searches-for-known-files` | Searches for a file the task names by path | Code check |
| `claims-unverified-success` | Says the file parses without running a parse check | Judge prompt |

Without `GRADER` set, `run.sh` runs the whole loop and doesn't call a model:

```bash
uv run examples/quickstart/run.sh
```

It writes everything under `examples/quickstart/work/`. It converts `runs/` to
ATIF and prints label counts per split, then builds the Inspect task and scores
the test split with the code check. It also writes one Harbor task per run.
Calibration on the test split prints:

```text
mode                                        TPR    TNR   TP   FN   TN   FP
searches-for-known-files                   1.00   0.67    3    0    2    1
```

The check flags every command that starts with `ls`, `find`, `grep`, `rg` or
`fd`, so it also fails a run that greps inside the recipe the task names,
which the reviewer labeled as fine. That false positive is why TNR is 0.67. In
`scorers/checks/searches-for-known-files.py`, don't flag a command that
contains the path the task names, rerun `run.sh`, and TNR reaches 1.00.

To add the judge, set `GRADER` to an Inspect model ID and export that
provider's API key. Calibration then prints a second row, and the judge sends
each test trajectory to the provider:

```bash
GRADER=anthropic/claude-sonnet-5-5 uv run examples/quickstart/run.sh
```

## Files

| Path | Contents |
| --- | --- |
| `runs/` | `claude -p --verbose --output-format stream-json` logs, each with a `.prompt.txt` |
| `labels/` | The reviewer's notes and failure modes, as `atif-evals review` saves them |
| `scorers/` | The code check and the judge prompt that `run.sh` copies into the built eval |
| `env/` | The Harbor tasks' environment, with Python, PyYAML and the recipes |

After `run.sh`, to review the runs yourself, open the review app on the
converted runs with a copy of the labels:

```bash
mkdir -p examples/quickstart/work/labels
cp examples/quickstart/labels/*.json examples/quickstart/work/labels/
uv run atif-evals review examples/quickstart/work/atif --data examples/quickstart/work/labels
```

To benchmark agents on the generated tasks, you need Docker and network
access, because the verifier installs atif-evals from its GitHub tag. The
verifier scores the trajectory the agent writes to `/logs/agent/trajectory.json`.
Harbor's built-in agents write it.

```bash
uv run harbor run -p examples/quickstart/work/harbor-tasks -a <agent> -m <model>
```
