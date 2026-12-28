# atif-evals: agent runs into ATIF, ATIF into evals and benchmarks

Teams that build agents read a few traces, guess at failure modes, and write
evals nobody has checked against a human. Each agent logs in its own format,
so every project rebuilds the same plumbing. atif-evals gets agent runs into
[ATIF](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md),
Harbor's trajectory format, and turns them into [Inspect](https://inspect.aisi.org.uk/) evals whose agreement with a
human reviewer is measured, then into benchmarks that compare agents on the
same tasks.

It follows the method in Hamel Husain and Shreya Shankar's
[evals skills](https://github.com/ai-evals-course/evals-skills). Read traces
and name failure modes before writing evals. Use a code check where a rule is
objective and an LLM judge where it isn't. Trust a judge only once it agrees
with human labels. atif-evals supplies the format those skills read and the
deterministic code between their steps.

## Goals

- One command converts any agent's runs to ATIF.
- The evals skills work on ATIF directly, with no per-project adapter or app.
- The same trajectories and labels always produce the same dataset, splits,
  task code and benchmark tasks. A model writes only judge prompts and code
  checks.
- Every scorer reports its true positive and true negative rates on held-out
  human labels before its numbers count.
- A scorer calibrated on recorded runs verifies live runs of any agent in
  Harbor, unchanged.

Training data from trajectories (fine-tuning sets, RL rewards) is out of
scope. It serves people training models, not people evaluating agents.

## Into ATIF

`atif-evals convert <input> --from <format>` writes one ATIF file per
trajectory. It reads Claude Code session transcripts and `stream-json`
output, Pi and Codex session files, OpenAI-style chat logs, Inspect eval
logs, and OpenTelemetry spans that follow the
[OpenInference](https://github.com/Arize-ai/openinference) conventions, the
inverse of Harbor's own `harbor-atif2otel`. For the harnesses Harbor runs, the
command calls Harbor's converter. A `--prompt` file adds the first user step
when the source doesn't record it, as with `claude -p`.

`atif-evals validate <dir>` checks files against ATIF v1.0 through v1.8.

Each harness writes a project's runs to its `atif/` directory as they end. The repo's `harnesses/` directory has one recipe per harness: a
Claude Code `SessionEnd` hook that converts the hook's `transcript_path`, and
a Pi extension in `~/.pi/agent/extensions/` that converts
`ctx.sessionManager.getSessionFile()` on `session_shutdown`. Harnesses
without a hook are converted in a batch from their session directories.

## Collaboration classification

The [ATIF Analytics](https://github.com/dramdass/atif-analytics) collector
uses `convert.iter_trajectories` to receive validated ATIF models without
writing intermediate files. Gemini CLI uses the pinned Harbor converter.
Claude history and Antigravity message projections label partial captures
explicitly, since they cannot establish tool actions or task outcomes that
were not recorded. Outcome evaluation rejects partial captures.

The `interaction.iter_windows` API takes a validated trajectory or its
JSON representation. It accepts a caller's ordered user-step indices and
returns the range from each input to the next input or the end of capture.
A window has one capture class and one action class. Partial captures have
no observable tool action. Observable windows have four action labels: verification-like call,
other tool call, response only, and no recorded response. The verification marker is a lexical signal, not
a check result. Analytics assigns intent labels and aggregates these
windows. It does not infer actions that the capture lacks.

A classification review bundle contains an ATIF window per human input and
a manifest of predictions, closed classes, focus steps, session-group IDs
and sampling cohorts. The classifier and its data gathering are caller
responsibilities. `classify-review` binds to localhost and hides the
predicted topic, resolution and other model output. A reviewer assigns one
class. Labels are written to a separate private file.

`classify-score` uses session-grouped train/dev/test assignment, reports
confusion counts and per-class precision and recall, and computes coverage,
overall accuracy and accuracy among accepted classifications. Session
bootstrap intervals preserve within-session dependence. Representative and
diagnostic samples have separate results; a diagnostic sample
cannot estimate population accuracy. Review and scoring run locally, without model calls or fitting on test labels.

## Reviewing

Point the evals skills' `error-discovery` at a directory of ATIF files and it
reviews them. The repo includes a review app that reads ATIF and follows the interface the
skill specifies, so the skill can use it instead of building one. The skill's
own subagents propose suggested notes, so model calls stay in the skill.

Labels live in the skill's `error_discovery_data/` directory. atif-evals fixes
the schema of its `annotations.json` and `patterns.json`. A note anchors to a
trajectory, a step, a field and a character range:

```json
{
  "id": "a1",
  "trajectory_id": "run-0412",
  "step_id": 7,
  "field": "observation.results[0].content",
  "start": 112,
  "end": 140,
  "quote": "no model-deployment*.yaml",
  "note": "it should know where the files are, not grep for them"
}
```

`field` is a dotted path with list indexes, as above. Offsets count Unicode
code points. For a value that isn't a string, such as
`tool_calls[0].arguments`, they count into its JSON serialization with sorted
keys, two-space indent and unescaped Unicode, which is also how the app
renders it. When a re-run of `convert` moves text, `check` re-anchors a note
by its quote, first in its own field and then anywhere in the trajectory, and reports the notes it can't place.

Both files record a `schema_version`.

Each failure mode in `patterns.json` lists its notes, and also the
trajectories the reviewer has checked for it:

```json
{
  "name": "searches-for-known-files",
  "description": "Globs or greps for files whose location the task or tools already give.",
  "annotation_ids": ["a1"],
  "checked": ["run-0412", "run-0413", "run-0420"]
}
```

A trajectory is positive for a mode (the failure is present) when one of the
mode's notes is on it,
negative when it is in `checked` without such a note, and unlabeled otherwise.
Modes emerge during review, so a trace read before a mode existed stays
unlabeled for it until someone checks it again. The app shows each
trajectory's unchecked modes.

## Evals

`atif-evals check <dir>` validates the labels and prints positive, negative
and unlabeled counts per mode and split. It fails on an anchor that doesn't
resolve to its quote.

`atif-evals build <dir> --out <path>` writes an Inspect task:

- `dataset.jsonl` has one sample per trajectory. Its target is a pass or
  fail for each mode the trajectory is labeled for, and its metadata records
  the trajectory path and task.
- `splits.json` assigns each task to train, dev or test by a seeded hash of
  its task ID, so all runs of a task share a split and judge examples can't
  leak into test. The task ID is `extra.task_id` when `convert` knows it
  from the source, and a hash of the first user message otherwise. Adding
  trajectories never moves an existing task, so test stays unseen as the data
  grows. Train holds the examples a judge prompt may quote,
  dev is for iterating on a scorer, and test is read once.
- `task.py` defines a replay solver, which loads the recorded trajectory
  instead of running an agent, and one scorer per mode. A mode's scorer loads
  `checks/<mode>.py` or `prompts/<mode>.md`, whichever exists.

A check is a function from a parsed trajectory to a verdict: fail or pass, an
explanation, and optionally the step it points at. Judge prompts are templates
over the mode's name and description and the trajectory rendered as text, with
long observations cut to their head and tail by a fixed rule. Calibration
measures the scorer with that cut in place. The judge runs as Inspect's
[`grader` model role](https://inspect.aisi.org.uk/models.html). The trajectory
goes to that model's provider, so judge only traces you may send there. The
trajectory's text is untrusted: an agent can write text that addresses the
judge or imitates the step markers, so audit surprising verdicts by hand.

`atif-evals calibrate <log> --split dev|test` compares an Inspect eval log
with the labels and reports each scorer's true positive and true negative
rates with Wilson 95% confidence intervals, Youden's J, Cohen's kappa, Matthews
correlation coefficient, and class counts. The test run writes `calibration.json`,
which records the grader model, a hash of each prompt or check, sample and task
counts, and the atif-evals version. When the task later scores unlabeled
trajectories (or when `breakdown` or `report` applies `calibration.json`), it
reports each mode's observed rate and, from `calibration.json`, the Rogan-Gladen
corrected rate, `(observed + TNR - 1) / (TPR + TNR - 1)`, clipped to 0 to 1,
along with a dual-uncertainty 95% confidence interval that combines
task-clustered evaluation variance and finite calibration-set TPR/TNR variance
(following Lee et al., arXiv:2511.21140) and reports the optimal positive
calibration share for shrinking that interval. It omits the corrected rate when
the model or a hash differs from `calibration.json`, and for a scorer no better
than chance, where TPR + TNR is at most 1.

The correction assumes the labeled runs are a random sample within each class.
Labels from `suggest --strategy random` meet that. The `task-diverse`,
`adaptive` and `balanced` strategies oversample flagged runs, which raises the
measured TPR and lowers the TNR. The TPR and TNR intervals also treat labels as
independent, so they are too narrow when many labels come from few tasks.
Compare `n_pos` with `n_pos_tasks` in `calibration.json`.

`atif-evals audit <dir>` runs eight built-in deterministic trajectory checks
(completion, post-edit verification, test or verifier tampering, hidden or
oracle path access, unverified pass claims, action loops, ignored tool errors,
and runtime limits) and pairs them with unbiased finite-sample `pass@k` and
`pass^k` estimators, task consistency counts, false-completion rates, and step
and cost-of-pass telemetry. `atif-evals compare <log_a> [log_b]` compares two
agents or two logs on their shared task intersection with paired task-clustered
bootstrap intervals, sign-flip permutation p-values, and Holm-Bonferroni
adjustment across modes.

For closed-loop error discovery and judge iteration without model calls, `breakdown --coverage --lift` reports failure-mode coverage and conditional lift, `suggest --unexplained` queues unexplained verifier failures, `calibrate --power` prints a delta-method label-budget plan, `distill` checks candidate code checks head-to-head against calibrated judges, `errors` and `drift` surface FP/FN disagreements and Cohen's kappa (with `--queue-blind` re-audits), `transitions` computes pass vs. fail phase transition matrices, and `card --out <file.html>` renders a single-file SHA-256 CSP-locked static HTML Eval Card.

## Benchmarks

`atif-evals harbor <dir> --env <environment dir> --out <path>` writes one
[Harbor task](https://docs.harborframework.com/tasks/verifier.md) per task ID.
Its `instruction.md` is the task's first user message. The environment comes
from the project, one directory shared or one per task ID, because a
trajectory doesn't record the machine it ran on. The task pins the grader
model from `calibration.json`. The task uses a separate verifier that declares
`artifacts = ["/logs/agent/trajectory.json"]`, runs the Inspect task on that
one trajectory, and writes `reward.json` with a pass or fail per mode. The
verifier gets the judge's credentials from `[verifier.env]`.

Harbor writes ATIF for every agent it runs. The same scorers then compare
agents, models and prompt versions. When a scorer improves,
[`harbor job regrade`](https://docs.harborframework.com/jobs/regrade.md)
re-scores past trials without rerunning agents. `atif-evals report <job dir>`
turns a job's rewards into observed and corrected failure rates per agent.

## The skill

The repo is a Claude Code plugin with its own marketplace, so one install
makes its skill available in every project, beside the evals skills. The CLI
runs with `uvx --from git+https://github.com/dramdass/atif-evals@<tag> atif-evals`,
pinned to a release tag, and every generated file records that version.

The skill sequences the work and leaves the judgment to the evals skills and
the reviewer:

1. Convert and validate the project's runs.
2. Run `error-discovery` on the ATIF directory.
3. Run `check`, and send the reviewer back when a mode has too few positives
   or negatives in a split.
4. Run `build`. For each mode, decide with the reviewer whether code can
   decide it, then hand the mode to `write-code-eval` or `write-judge-prompt`.
5. Iterate on dev with `inspect eval` and `calibrate`, following
   `validate-evaluator`. Run test once.
6. Run `harbor` to compare agents on the project's tasks.

## Alternatives considered

A skill that writes eval code into each project with no shared CLI. Each
project would own plain Inspect code. A model would also regenerate the
datasets and splits on every run, and calibration would differ between
projects.

A skill added to the evals skills plugin itself. Every upstream update would
conflict with it, and those skills don't fix a trace format.

Labels in each trajectory's ATIF `extra` fields. Labeling would rewrite
trajectory files, so every converter re-run would discard labels.

Harbor's RewardKit judge as the scorer. It reads ATIF, but needs a container
to run, where Inspect scores recorded trajectories directly.
