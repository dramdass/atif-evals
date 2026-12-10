---
name: atif-evals
description: Turn an agent's recorded runs into calibrated evals and Harbor benchmarks through ATIF. Use when the user asks for evals of an agent built from real traces, to convert Claude Code, Pi, Codex, OpenAI-style, Inspect or OpenTelemetry logs to ATIF, to capture agent runs as they end, or to compare agents or models on a project's own tasks. Works with the evals skills (error-discovery, write-code-eval, write-judge-prompt, validate-evaluator) from ai-evals-course/evals-skills.
---

# atif-evals

The `atif-evals` CLI does the deterministic steps. The evals skills and the
reviewer do the judgment. Run the CLI as `atif-evals` if it's installed, and
otherwise as `uvx --from git+https://github.com/dramdass/atif-evals@v0.1.0 atif-evals`.

The evals skills come from the `evals` plugin. If `evals:error-discovery` isn't
available, ask the user to install it:
`claude plugin marketplace add ai-evals-course/evals-skills` and
`claude plugin install evals@ai-evals-course`.

## 1. Get runs into ATIF

Find where the project's agent runs are, and convert them into `atif/`:

| Source | Format flag |
| --- | --- |
| Claude Code session transcript | `claude-session` |
| `claude -p --output-format stream-json` output | `claude-stream`, plus `--prompt @prompt.txt` |
| Pi session file | `pi-session` |
| Codex rollout file | `codex-session` |
| OpenAI-style chat JSONL | `openai-chat` |
| Inspect eval log | `inspect-log` |
| OTLP JSON of OpenInference spans | `otel` |

```bash
atif-evals convert <file> --from <format> --out atif [--task-id <id>]
atif-evals validate atif
```

Pass `--task-id` when the source knows which task a run attempted. Runs of
the same task then share a split. To capture future runs as they end, point
the user at `harnesses/README.md` in the atif-evals repo.

## 2. Review

Run `evals:error-discovery` on the `atif/` directory. Use
`atif-evals review atif --data error_discovery_data` as its review app
instead of building one. The app reads ATIF, anchors notes to a step, field
and character range, and keeps per failure mode which trajectories the
reviewer has checked. Write failure modes to `error_discovery_data/patterns.json`
with `"schema_version": 1`, and push suggestions and samples to the app's API
as the skill describes.

A trajectory is unlabeled for a mode until the reviewer checks it for that
mode. When a mode appears after some traces were read, ask the reviewer to
check those traces for it, or they won't count as negatives.

## 3. Check and build

```bash
atif-evals check atif --labels error_discovery_data
atif-evals build atif --labels error_discovery_data --out evals/atif
```

`check` prints positive, negative and unlabeled counts per mode and split.
Show the counts to the reviewer. `validate-evaluator` asks for about 30 to 50
of each class across dev and test. When a mode is short, send the reviewer
back to label more before writing its scorer.

## 4. Write scorers

For each mode, decide with the reviewer whether code can decide it.

- Code can decide it: use `evals:write-code-eval` to write
  `evals/atif/checks/<mode>.py` with `check(t) -> Verdict`, where `t` is a
  Harbor `Trajectory` and `Verdict` comes from `atif_evals.runtime`. `Verdict`
  takes `failed`, `explanation` and an optional `step_id`.
- It needs judgment: use `evals:write-judge-prompt` to write
  `evals/atif/prompts/<mode>.md`. The template gets `{mode}`, `{description}`
  and `{trajectory}`, and its answer must end with `PASS` or `FAIL` on the last
  line. Quote examples only from the train split.

## 5. Calibrate

Follow `evals:validate-evaluator`. Iterate on dev, then run test once:

```bash
inspect eval evals/atif/task.py -T split=dev --model-role grader=<model> --model mockllm/model
atif-evals calibrate <log> --split dev --eval-dir evals/atif
# once the scorer is final:
inspect eval evals/atif/task.py -T split=test --model-role grader=<model> --model mockllm/model
atif-evals calibrate <log> --split test --eval-dir evals/atif
```

The test run writes `calibration.json`. To measure failure rates on new
runs, score them and correct for scorer error:

```bash
inspect eval evals/atif/task.py -T trajectories=atif-new --model-role grader=<model> --model mockllm/model
atif-evals calibrate <log> --split unlabeled --eval-dir evals/atif
```

## 6. Benchmark

When the user asks to compare agents or models on the project's tasks, ask for an
environment directory (a Dockerfile, shared or one subdirectory per task ID),
then:

```bash
atif-evals harbor atif --eval-dir evals/atif --env <env dir> --out harbor-tasks
harbor run -p harbor-tasks -a <agent> -m <model>
atif-evals report <job dir> --calibration evals/atif/calibration.json
```

The verifier sends trajectories to the grader model's provider, so confirm
the traces may go there.
