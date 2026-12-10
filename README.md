# atif-evals

Get agent runs into [ATIF](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md),
and turn them into calibrated [Inspect](https://inspect.aisi.org.uk/) evals and
[Harbor](https://github.com/harbor-framework/harbor) benchmarks.

It follows the method in Hamel Husain and Shreya Shankar's
[evals skills](https://github.com/ai-evals-course/evals-skills): read traces and
name failure modes before writing evals, and trust a judge only once it agrees
with human labels. Their skills guide the judgment. This repo supplies the
trajectory format and the deterministic code between their steps. The
[design](docs/design.md) explains the pieces.

## Quick start

```bash
uvx --from git+https://github.com/dramdass/atif-evals@v0.1.0 atif-evals --help
atif-evals convert run.jsonl --from claude-stream --prompt @prompt.txt --out atif
atif-evals review atif                       # label failure modes in the browser
atif-evals check atif                        # counts per mode and split
atif-evals build atif --out evals/atif       # Inspect task, dataset and splits
# write evals/atif/checks/<mode>.py or prompts/<mode>.md, then:
inspect eval evals/atif/task.py -T split=test --model-role grader=<model> --model mockllm/model
atif-evals calibrate <log> --split test --eval-dir evals/atif
atif-evals harbor atif --eval-dir evals/atif --env env --out harbor-tasks
```

## As a Claude Code plugin

```bash
claude plugin marketplace add dramdass/atif-evals
claude plugin install atif-evals@atif-evals
claude plugin marketplace add ai-evals-course/evals-skills
claude plugin install evals@ai-evals-course
```

The `atif-evals` skill runs the steps in order and hands each judgment to the
evals skills.

## Capturing runs

[harnesses/](harnesses/README.md) has recipes that convert each session to
ATIF as it ends: a Claude Code `SessionEnd` hook and a Pi extension. Codex,
OpenAI-style logs, Inspect logs and OpenInference spans convert in a batch.

## Development

```bash
uv sync
uv run pytest -q -p no:logging
vale sync && vale README.md docs/design.md harnesses/README.md skills/atif-evals/SKILL.md
```

Test fixtures are synthetic. Don't commit real traces.
