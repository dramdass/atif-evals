# Working on atif-evals

atif-evals converts agent runs to [ATIF](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md)
(Agent Trajectory Interchange Format) and turns them into calibrated Inspect
evals and Harbor benchmarks. [docs/design.md](docs/design.md) explains the
pieces. Read it before changing behaviour.

## Commands

`uv` runs everything. Linting the docs also needs `vale`, and checking the
plugin needs `claude`.

```bash
uv sync                                   # Python 3.12+, pinned harbor==0.28.0
uv run pytest -q -p no:logging            # whole suite, including the example
uv run examples/quickstart/run.sh         # the loop end to end; no model calls unless GRADER is set
vale sync && vale README.md AGENTS.md docs/design.md harnesses/README.md \
  examples/quickstart/README.md examples/tb2-audit/README.md \
  docs/rfcs/atif-termination.md skills/atif-evals/SKILL.md
claude plugin validate .                  # plugin and marketplace manifests
```

## Layout

| Path | Contents |
| --- | --- |
| `src/atif_evals/cli.py` | Every subcommand, registered with `@command` |
| `src/atif_evals/atif.py` | Loading ATIF, trajectory and task IDs, field text that note offsets count against |
| `src/atif_evals/convert/` | The `FORMATS` registry and its converters, each returning a list of Harbor `Trajectory` models |
| `src/atif_evals/labels.py` | `annotations.json` and `patterns.json`, re-anchoring notes, the label matrix |
| `src/atif_evals/splits.py` | Train, dev and test assignment by task ID |
| `src/atif_evals/build.py`, `runtime.py` | The generated Inspect task and the code it runs |
| `src/atif_evals/calibrate.py` | True positive and true negative rates (TPR, TNR) and corrected rates from an Inspect log |
| `src/atif_evals/harbor_tasks.py`, `report.py` | Harbor task generation and per-agent reports |
| `src/atif_evals/templates/` | The generated Inspect task and the Harbor verifier's `test.sh` |
| `src/atif_evals/review/` | The review app's server and single-page UI |
| `harnesses/` | Capture recipes for Claude Code and Pi |
| `src/atif_evals/toolcalls.py` | Commands, outputs and file edits read the same way from every harness |
| `src/atif_evals/stats.py` | Wilson intervals, agreement metrics, dual-uncertainty Rogan-Gladen intervals, `pass@k`/`pass^k`, and paired tests |
| `src/atif_evals/audits.py`, `compare.py` | Built-in deterministic trajectory checks (`audit`) and paired task-clustered comparisons (`compare`) |
| `src/atif_evals/breakdown.py`, `quick.py` | Per-agent rates with task-resampled intervals and task-diverse/adaptive yes/no labeling |
| `examples/quickstart/` | Synthetic labeled runs and the script that runs the loop |
| `examples/tb2-audit/` | Checks, judges and the weekly tracker for the Terminal-Bench 2.0 leaderboard |
| `docs/rfcs/` | Proposals for upstream formats |

## Rules

- This repo is public. Fixtures and examples are synthetic. Never commit real
  traces, hostnames, customer or company names.
- Write the failing test first, and run the whole suite before committing.
- Offsets in notes are Unicode code points into `atif.field_text`, which
  `atif.canonical` produces. `review/app.html` converts browser offsets to code
  points itself. A change to field text, such as rendering or line endings,
  moves saved notes. `labels.resolve` re-anchors moved notes silently, so test
  that a note keeps its `step_id`, `field`, `start` and `end`.
- Only judge scorers may call a model, and only through Inspect's `grader`
  role.
- `convert/harbor_agents.py` calls private methods of Harbor's agent
  converters, and everything uses Harbor's trajectory models. Both are pinned
  to harbor 0.28.0. Read the installed source, at
  `uv run python -c "import harbor; print(harbor.__path__[0])"`, before relying
  on their behaviour.
- Run the Vale command above on any doc you change.

## Releasing

Generated Harbor tasks install the CLI from the tag that matches the package
version, so a version without its tag breaks every task.

1. Set the version in `pyproject.toml`, `src/atif_evals/__init__.py` and
   `.claude-plugin/plugin.json`.
2. Update the pinned tag in `README.md`, `skills/atif-evals/SKILL.md` and both
   recipes in `harnesses/`. `tests/test_version.py` checks these.
3. Run `uv lock` and the whole suite, then commit.
4. Tag `v<version>` and push the commit and the tag.
