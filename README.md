# atif-evals

Coding agents end most runs by saying the task is done. atif-evals measures
how often that's true. It reads agent runs and joins each one to its real
outcome, today the verifier's verdict in a
[Harbor](https://github.com/harbor-framework/harbor) job. Per agent, it
reports how often "done" was wrong and what the agent did before saying it,
with confidence intervals.

Runs are stored as
[ATIF](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md),
the trajectory format Harbor uses, so one set of checks works across the
agents Harbor runs, such as its own Terminus, Claude Code, Gemini CLI and
Codex-style agents.

## Example: the Terminal-Bench 2.0 leaderboard

[examples/tb2-audit](examples/tb2-audit/README.md) measures leaderboard
submissions with ATIF v1 snapshots and verifier outcomes. It reports the
share of runs that failed the verifier after declaring completion. For agents
outside Terminus, completion is inferred from clean termination. The tracker
records discovery, conversion, and verifier coverage independently and
resamples tasks for intervals. See the [results](examples/tb2-audit/results/README.md)
for the measured submissions. [One pinned public replay](examples/tb2-audit/results/terminus2-glm5-public-replay.md) found 113 incorrect completions among 334 explicit completion runs. It includes exact coverage, uncertainty, and reproduction instructions.

This release uses Harbor 0.28.0 and ATIF v1.0 through v1.8 snapshots.
ATIF v2-only snapshots and event streams are not supported. If a trial has
both versions, the converter reads the v1 snapshot once. See
[Harbor's transition guide](https://docs.harborframework.com/agents/atif#atif-v2-transition).
An explicit opt-in [v2 review-only projection](docs/v2-review.md) is available with the pinned official SDK. It does not enable v2 outcome evaluation.

## Audit your own runs

With [uv](https://docs.astral.sh/uv/), clone the repo for the example checks
and run them over a Harbor job, where each trial records its outcome:

```bash
git clone --branch v0.2.0 https://github.com/dramdass/atif-evals && cd atif-evals
uv run atif-evals convert jobs/<job> --from harbor-job --out atif
uv run atif-evals audit atif                                                        # deterministic checks, pass@k / pass^k, reward-hacking hygiene
uv run inspect eval examples/tb2-audit/task.py -T trajectories=atif --model mockllm/model --log-dir logs
uv run atif-evals breakdown logs/<log>.eval --given declared-done --reliability     # how often "done" was wrong, plus pass@k / pass^k
uv run atif-evals breakdown logs/<log>.eval --given declared-done --outcome failed  # what the agent did then
uv run atif-evals compare logs/<log>.eval --a agent-a --b agent-b                   # paired task-level delta with Holm-Bonferroni p-values
```

[Inspect](https://inspect.aisi.org.uk/) runs the checks. `mockllm/model`
replays the recorded runs, so no model is called.

The checks are short Python files over the trajectory, such as
[no-check-after-last-edit](examples/tb2-audit/checks/no-check-after-last-edit.py),
and they don't call a model. `atif-evals convert --help` lists the other
source formats, and [harnesses/](harnesses/README.md) has recipes that convert
Claude Code and Pi sessions as they end.

## Synthetic inference incident replay

The [incident replay example](examples/inference-incident/README.md) separates candidate
diagnosis, approval, mutation and independently verified recovery. It uses synthetic
inputs and runs offline without a model.

The [local decision receipt example](examples/decision-receipts/README.md) joins partial
decision captures to independently supplied outcomes without treating them as complete runs.

## Built-in audits, reliability, and paired comparisons

`atif-evals audit <dir>` runs eight deterministic, zero-model trajectory checks over an ATIF file, an ATIF directory, or a Harbor job directory:

- `declared-done` and `no-check-after-last-edit` for completion and post-edit verification.
- `test-or-verifier-tampering` flags edits to test files or weakened assertions, and `hidden-or-oracle-access` flags probes of hidden verifier or oracle paths, each broken out by pass or fail outcome.
- `unverified-pass-claim` and `ignored-tool-error` to catch claims that checks passed when the trajectory shows failing output or later edits.
- `action-loop` and `runtime-limit-or-error` for repeated identical or oscillating calls and runtime stops.

When verifier rewards are present, `audit` and `breakdown --reliability` report unbiased finite-sample `pass@k` and `pass^k` with task-clustered bootstrap intervals, task consistency (`always_pass`, `flaky`, `always_fail`), false-completion rate `P(fail | done)`, step and cost-of-pass telemetry, and single-trial or saturation warnings. Pass `--fail-on <check>` to exit with code 2 in CI when a check flags a run.

`atif-evals compare <log_a> [log_b]` compares two agents in one log (`--a` and `--b`) or two logs on their exact shared task intersection. It reports unmatched task counts, paired task-level deltas with task-clustered bootstrap intervals, two-sided sign-flip permutation p-values, Holm-Bonferroni adjusted p-values across modes, and task win/tie/loss counts.

Additional closed-loop diagnostics run locally without calling a model:

```bash
uv run atif-evals breakdown logs/<log>.eval --coverage --lift      # unexplained failure share + conditional lift
uv run atif-evals suggest logs/<log>.eval --unexplained            # queue verifier failures with zero modes firing
uv run atif-evals calibrate logs/dev.eval --split dev --power      # delta-method label-budget plan
uv run atif-evals distill logs/judge.eval logs/code.eval           # verify code checks before retiring an LLM judge
uv run atif-evals errors logs/dev.eval --split dev                 # FP/FN triage (judge bug vs. criteria drift)
uv run atif-evals drift atif --labels labels_a --against labels_b  # Cohen's kappa + `--queue-blind` re-audit
uv run atif-evals transitions logs/<log>.eval                      # pass vs. fail phase transitions + modal failure step
uv run atif-evals card logs/<log>.eval --out eval-card.html        # single-file SHA-256 CSP-locked HTML Eval Card
```

## Judges and labels

Some failures need a model to judge them, such as "claims a test passed that
never ran". atif-evals runs judges as Inspect scorers and measures their
agreement with your labels before trusting their rates, following Hamel Husain
and Shreya Shankar's [evals skills](https://github.com/ai-evals-course/evals-skills).
`atif-evals review` serves a labeling app, and `atif-evals suggest` queues a
judge's verdicts there for quick yes/no answers. Label a `--strategy random`
sample for calibration. The other strategies pick runs by the judge's verdict,
which finds errors sooner but biases the measured rates. `atif-evals calibrate`
reports each judge's true positive and true negative rates with Wilson
intervals, Youden's J, Cohen's kappa, and Matthews correlation coefficient, and
corrects observed rates with confidence intervals that propagate
both evaluation-set and human calibration-set variance.
[examples/quickstart](examples/quickstart/README.md) runs that loop on twelve
synthetic labeled runs, and the [design](docs/design.md) explains labeling,
calibration and turning labeled modes into Harbor tasks.

## Collaboration analytics

[ATIF Analytics](https://github.com/dramdass/atif-analytics) consumes the same
normalization API to measure human inputs, topics and steering, and publishes
only aggregate counts. The converter also reads Gemini CLI JSON/JSONL,
Antigravity transcripts, and the Claude history index. History and message
projections mark `extra.partial_capture`; outcome evaluation and Harbor
benchmark building and direct replay reject these partial captures. They can still support
human topic review.

`atif_evals.interaction.iter_windows` gives callers a common response-window
contract. It records capture coverage and one observed action per selected
human input. A verification-like call is not a successful check.

To find review priorities before labeling, use the local
[ATIF Analytics diagnostic workflow](https://github.com/dramdass/atif-analytics#diagnose-recorded-collaboration)
on an explicit ATIF or vendor trace selection. It reports recorded observable
windows and lexical evidence/correction markers; these are review candidates,
not task outcome labels. Use the queue locally with `atif-evals review` and
independently label outcomes before scorer calibration.

The local review app saves annotations to the review directory, not browser
local storage. If you used a previous version, old browser backups may still
exist. Inspect them before clearing localhost site data. A failed save leaves
the note in the open page, with an error message. Retry before closing.
`check` and `build` reject duplicate annotation IDs, duplicate failure-mode
names and references to missing annotations. A checked trace with unresolved
positive evidence is not counted as negative.

Generated benchmark rows now include a SHA-256 digest of the normalized
trajectory. If a trace changes, scoring stops rather than using old labels
against new content. Re-run `atif-evals build` for datasets generated before
v0.1.7. This detects content changes, not malicious substitution of both
the trace and its digest. Only run check code from a trusted directory;
checks are Python modules, not sandboxed programs.

For a local ATIF Analytics review bundle:

```bash
uv run atif-evals classify-review /path/to/private-review-bundle
uv run atif-evals classify-score /path/to/private-review-bundle --split test
```

The review page hides predictions until the reviewer labels a window. The
report measures coverage, accuracy among accepted predictions, confusion
and session-resampled uncertainty. The report keeps representative and diagnostic samples separate. All windows
from a session share a split, and only reviewed cases count. These commands
do not call a model.

## As a Claude Code plugin

```bash
claude plugin marketplace add dramdass/atif-evals
claude plugin install atif-evals@atif-evals
```

The `atif-evals` skill runs the steps in order and hands labeling and judge
writing to the [evals](https://github.com/ai-evals-course/evals-skills) plugin.

## Development

[AGENTS.md](AGENTS.md) has the commands and rules. Test fixtures are
synthetic. Don't commit real traces.

### Reproducible CI

The CI baseline uses Python 3.13.13 and uv 0.11.6. Install with
`uv sync --locked --python 3.13.13` and run the test suite with
`uv run --no-sync pytest -q -p no:logging`. The lock negative control is
`uv run --no-sync python scripts/check-locked-sync.py`. The synthetic
inference replay runs offline in an isolated network namespace with an empty environment in Linux CI.
Package builds use `uv build --build-constraints build-constraints.txt`;
the build toolchain is separate from the project runtime lock.
