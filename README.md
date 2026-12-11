# atif-evals

Coding agents end most runs by saying the task is done. atif-evals measures
how often that's true. It reads agent runs from any harness and joins each
one to its real outcome, such as a benchmark's verifier or your CI. Per agent,
it reports how often "done" was wrong and what the agent did before saying
it, with confidence intervals.

Runs are stored as
[ATIF](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md),
the trajectory format [Harbor](https://github.com/harbor-framework/harbor)
uses, so one set of checks works across Terminus, Claude Code, Gemini CLI,
Codex-style agents and others.

## Example: the Terminal-Bench 2.0 leaderboard

[examples/tb2-audit](examples/tb2-audit/README.md) measures every leaderboard
submission that publishes trajectories. On the top agents, "done" is wrong
about one time in eight. On most open models it's wrong a third to half the
time. When it's wrong, the agent usually ran a check that passed, and its
check was weaker than the hidden tests. The
[results](examples/tb2-audit/results/README.md) update weekly.

## Audit your own runs

Install the CLI with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install git+https://github.com/dramdass/atif-evals@v0.1.1 --with-executables-from inspect-ai,harbor
```

For Harbor jobs, the outcome comes with each trial:

```bash
atif-evals convert jobs/<job> --from harbor-job --out atif
inspect eval examples/tb2-audit/task.py -T trajectories=atif --model mockllm/model --log-dir logs
atif-evals breakdown logs/<log>.eval --outcome failed --given declared-done
```

The checks are short Python files over the trajectory, such as
[no-check-after-last-edit](examples/tb2-audit/checks/no-check-after-last-edit.py),
and they don't call a model. `atif-evals convert --help` lists the other
source formats, and [harnesses/](harnesses/README.md) has recipes that convert
Claude Code and Pi sessions as they end.

## Judges and labels

Some failures need a model to judge them, such as "claims a test passed that
never ran". atif-evals runs judges as Inspect scorers and measures their
agreement with your labels before trusting their rates, following Hamel Husain
and Shreya Shankar's [evals skills](https://github.com/ai-evals-course/evals-skills).
`atif-evals review` serves a labeling app with a yes/no mode for checking a
judge's verdicts quickly, and `atif-evals calibrate` reports each judge's true
positive and true negative rates and corrects its observed rate.
[examples/quickstart](examples/quickstart/README.md) runs that loop on twelve
synthetic labeled runs, and the [design](docs/design.md) explains the pieces,
including turning labeled modes into Harbor tasks.

## As a Claude Code plugin

```bash
claude plugin marketplace add dramdass/atif-evals
claude plugin install atif-evals@atif-evals
```

The `atif-evals` skill runs the steps in order and hands labeling and judge
writing to the `evals` plugin.

## Development

[AGENTS.md](AGENTS.md) has the commands and rules. Test fixtures are
synthetic. Don't commit real traces.
