---
name: atif-evals
description: Turn an agent's recorded runs into calibrated evals and Harbor benchmarks through ATIF. Use when the user asks for evals of an agent built from real traces or wants to label traces and build an LLM judge. Also use it to convert Claude Code, Pi, Codex, OpenAI-style, Inspect or OpenTelemetry logs to ATIF, to capture agent runs as they end, and to compare agents or models on a project's own tasks. Works with the evals skills (error-discovery, write-code-eval, write-judge-prompt, validate-evaluator) from ai-evals-course/evals-skills.
---

# atif-evals

The `atif-evals` CLI does the deterministic steps. The evals skills and the
reviewer do the judgment.

Before starting, check that `atif-evals`, `inspect` and `harbor` are on the
path. If they aren't, ask the user to run
`uv tool install git+https://github.com/dramdass/atif-evals@v0.2.0 --with-executables-from inspect-ai,harbor`.
Step 6 also needs Docker. The evals skills come from the `evals` plugin. If
`evals:error-discovery` isn't available, stop and ask the user to run
`claude plugin marketplace add ai-evals-course/evals-skills` and
`claude plugin install evals@ai-evals-course`.

Judge scorers send trajectories to the grader model's provider. Ask the user
which provider may see these traces before writing any judge. If none may, use
code checks only.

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
atif-evals audit atif
```

`audit` runs eight built-in deterministic checks (including post-edit
verification, test or verifier tampering, hidden path probes, unverified pass
claims, and action loops) and reports `pass@k`, `pass^k`, and task consistency
when verifier rewards exist. Pass `--fail-on <check>` to exit with code 2 in
CI when a check flags a run.

Pass `--task-id` when the source knows which task a run attempted. Runs of
the same task then share one split: train (15%, for examples in prompts), dev
(45%, for iterating) or test (40%, scored once). A task ID uses letters,
digits, `.`, `_` and `-`. Without one, the task ID is a hash of the first user
message. To capture future runs as they end, point
the user at `harnesses/README.md` in the atif-evals repo.

## 2. Review

Run `evals:error-discovery` on the `atif/` directory. Use
`atif-evals review atif --data error_discovery_data` as its review app
instead of building one, and run it in the background because it serves until
stopped. The app reads ATIF, anchors notes to a step, field
and character range, and keeps per failure mode which trajectories the
reviewer has checked. Write failure modes to `error_discovery_data/patterns.json`
with `"schema_version": 1` and, per mode, `name`, `description`,
`annotation_ids` and `checked`, and push suggestions and samples to the app's API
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
It exits 1 when a note's quote is no longer in its trajectory, and `build`
then refuses to run. Show the reviewer those notes to fix or delete. Show the
counts too. `validate-evaluator` asks for about 30 to 50 of each class across
dev and test. When a mode is short, send the reviewer back to label more before
writing its scorer, or tell them its rates will be too noisy to trust.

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

Follow `evals:validate-evaluator`, including its bar for TPR and TNR. Ask
the user for the grader's Inspect model ID, such as
`anthropic/claude-sonnet-5-5`. `mockllm/model` is deliberate: runs are
replayed, so only the grader is called. Iterate on dev, then run test once:

```bash
inspect eval evals/atif/task.py -T split=dev --model-role grader=<model> --model mockllm/model --log-dir logs/dev
atif-evals calibrate logs/dev/<newest>.eval --split dev --eval-dir evals/atif
# once the scorer is final:
inspect eval evals/atif/task.py -T split=test --model-role grader=<model> --model mockllm/model --log-dir logs/test
atif-evals calibrate logs/test/<newest>.eval --split test --eval-dir evals/atif
```

`calibrate --split test` writes `calibration.json`. If test misses the bar,
report it to the reviewer. Don't tune the scorer against test and rerun it.
To measure failure rates on new runs, convert them as in step 1 with
`--out atif-new`, then score them and correct for scorer error:

```bash
inspect eval evals/atif/task.py -T trajectories=atif-new --model-role grader=<model> --model mockllm/model --log-dir logs/new
atif-evals calibrate logs/new/<newest>.eval --split unlabeled --eval-dir evals/atif
atif-evals breakdown logs/new/<newest>.eval --coverage --lift --eval-dir evals/atif
atif-evals card logs/new/<newest>.eval --eval-dir evals/atif --out eval-card.html
```

Use `atif-evals suggest <log> --unexplained` to queue unexplained verifier failures, `atif-evals errors <log> --split dev` and `atif-evals drift atif --labels error_discovery_data --queue-blind` to detect criteria drift, `atif-evals distill <judge.eval> <code.eval>` before retiring an LLM judge for a code check, and `atif-evals transitions <log>` for pass vs. fail phase transitions.

## 6. Benchmark

When the user asks to compare agents or models on the project's tasks, run
steps 1 to 5 first, then ask for an environment directory (a Dockerfile,
shared or one subdirectory per task ID). `harbor` skips trajectories that have
no user step, and the verifier scores the trajectory the agent writes to
`/logs/agent/trajectory.json`. Harbor's built-in agents write it. A custom
agent must too, or it fails every task.

```bash
atif-evals harbor atif --eval-dir evals/atif --env <env dir> --out harbor-tasks
harbor run -p harbor-tasks -a <agent> -m <model>
atif-evals report jobs/<job> --calibration evals/atif/calibration.json
```
