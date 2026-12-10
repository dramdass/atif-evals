# atif-evals

Get agent runs into [ATIF](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md),
and turn them into [Inspect](https://inspect.aisi.org.uk/) evals and
[Harbor](https://github.com/harbor-framework/harbor) benchmarks with calibrated
scorers, whose agreement with human labels is measured and corrected for.

It follows the method in Hamel Husain and Shreya Shankar's
[evals skills](https://github.com/ai-evals-course/evals-skills): read traces and
name failure modes before writing evals, and trust a judge only once it agrees
with human labels. Their skills guide labeling and writing scorers. This repo
does the mechanical work around them: converting runs to ATIF, the review app,
the Inspect task and its splits, scorer agreement, and Harbor tasks. The
[design](docs/design.md) explains the pieces.

## Quick start

[examples/quickstart](examples/quickstart/README.md) runs the loop on twelve
synthetic, already-labeled runs. Without `GRADER` set it doesn't call a model
and scores only the code check. It needs [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/dramdass/atif-evals && cd atif-evals
uv run examples/quickstart/run.sh
```

On your own runs, install the CLI, `inspect` and `harbor` with
`uv tool install git+https://github.com/dramdass/atif-evals@v0.1.1 --with-executables-from inspect-ai,harbor`.
Then:

```bash
atif-evals convert run.jsonl --from claude-stream --prompt @prompt.txt --out atif
atif-evals review atif                 # label in the browser; saves to error_discovery_data/
atif-evals check atif                  # label counts per mode and split
atif-evals build atif --out evals/atif # Inspect task, dataset and splits
# Write evals/atif/checks/<mode>.py or prompts/<mode>.md (see examples/quickstart/scorers).
# Score dev until the scorer is right, then test once. Runs are replayed, so mockllm/model
# stands in for the agent and only the grader model is called.
inspect eval evals/atif/task.py -T split=test --model-role grader=<model> --model mockllm/model --log-dir logs
atif-evals calibrate logs/<log>.eval --split test --eval-dir evals/atif
# env/ holds a Dockerfile, shared or one subdirectory per task ID
atif-evals harbor atif --eval-dir evals/atif --env env --out harbor-tasks
harbor run -p harbor-tasks -a <agent> -m <model>
atif-evals report jobs/<job> --calibration evals/atif/calibration.json
```

`atif-evals convert --help` lists the source formats.

## As a Claude Code plugin

```bash
claude plugin marketplace add dramdass/atif-evals
claude plugin install atif-evals@atif-evals
claude plugin marketplace add ai-evals-course/evals-skills
claude plugin install evals@ai-evals-course
```

The `atif-evals` skill runs the steps in order. It hands labeling to
`evals:error-discovery`, scorers to `evals:write-code-eval` and
`evals:write-judge-prompt`, and calibration to `evals:validate-evaluator`.

## Capturing runs

[harnesses/](harnesses/README.md) has recipes that convert each session to
ATIF as it ends: a Claude Code `SessionEnd` hook and a Pi extension. Codex,
OpenAI-style logs, Inspect logs and OpenInference spans convert in a batch.

## Development

[AGENTS.md](AGENTS.md) has the commands and rules. Test fixtures are
synthetic. Don't commit real traces.
