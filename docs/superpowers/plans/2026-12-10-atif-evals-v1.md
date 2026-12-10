# atif-evals v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A deterministic `atif-evals` CLI, harness capture recipes, an ATIF review app and a thin Claude Code skill that take agent runs into ATIF and out as calibrated Inspect evals and Harbor tasks.

**Architecture:** One Python package, `atif_evals`, whose modules each own one stage (ATIF access, conversion, labels, splits and build, calibration, Harbor). Harbor's pydantic models are the ATIF schema, and Harbor's agent converters do the harness conversions. Generated Inspect tasks import a small runtime module from the package, so generated files stay thin.

**Tech Stack:** Python 3.11+, uv, `harbor==0.28.0` (pinned: the converters below call its private methods), `inspect-ai>=0.3.297`, pytest, stdlib `argparse` and `http.server`.

**Spec:** `docs/design.md`

## Global Constraints

- The CLI never calls a model. Only generated Inspect tasks call the `grader` model role.
- Test fixtures are synthetic. No real traces, customer names or internal hostnames enter the repo (public repo).
- Offsets count Unicode code points. Non-string fields serialize as `json.dumps(v, sort_keys=True, indent=2, ensure_ascii=False)`.
- Split fractions follow the evals skills' `validate-evaluator`: train 0.15, dev 0.45, test 0.40, assigned per task ID by `sha256(f"{seed}:{task_id}")`, default seed `"atif-evals"`.
- Judge rendering cuts each observation result over 4000 characters to its first 2000 and last 2000, joined by `\n… [N chars cut] …\n`.
- Corrected rate: `(observed + TNR - 1) / (TPR + TNR - 1)`, clipped to [0, 1], omitted when `TPR + TNR <= 1` or when the grader model or a prompt/check hash differs from `calibration.json`.
- Every generated file records the atif-evals version. Label files carry `"schema_version": 1`.
- `README.md`, `docs/design.md`, `harnesses/README.md` and `skills/**/SKILL.md` pass `vale --config ~/.config/vale-ai-tells/.vale.ini`. Plans under `docs/superpowers/` are exempt.

## Review Focus

- A trajectory without `trajectory_id`: its ID falls back to `session_id`, then the file stem. Two files resolving to one ID fail `check` with both paths named. (Task 1)
- Text with emoji or other astral characters: an anchor made in the browser resolves to the same quote in Python. (Tasks 5 and 9)
- A trajectory whose first step isn't `source: "user"` (a system prompt first, or no user step at all): the task ID uses the first user step, else the file stem, and `harbor` skips the trajectory with a warning. (Tasks 1 and 8)
- A mode with no positives or no negatives in a split: `calibrate` reports the rate as `null` with its zero count, and doesn't crash. (Task 7)
- A converter re-run that renumbers steps: `check` re-anchors by quote across the whole trajectory, not only the stored step, and reports notes it can't place. (Task 5)

---

### Task 1: Package skeleton, ATIF access, `validate`

**Files:**
- Create: `pyproject.toml`, `src/atif_evals/__init__.py`, `src/atif_evals/atif.py`, `src/atif_evals/cli.py`, `tests/fixtures/atif/basic.json`, `tests/test_atif.py`

**Interfaces:**
- Produces: `load(path: Path) -> Trajectory` (Harbor model; raises `AtifError` with the path), `load_dir(dir: Path) -> dict[str, tuple[Path, Trajectory]]` keyed by trajectory ID, `traj_id(t: Trajectory, path: Path) -> str`, `task_id(t: Trajectory, path: Path) -> str`, `field_text(step: Step, field: str) -> str`, `string_fields(step: Step) -> list[str]`, `__version__`. CLI entry point `atif-evals` with subcommand registry `cli.main(argv: list[str] | None) -> int`.

- [ ] **Step 1: Write failing tests** in `tests/test_atif.py`: `test_load_basic` (fixture loads, 4 steps); `test_traj_id_fallbacks` (`trajectory_id`, then `session_id`, then stem); `test_duplicate_ids_fail` (two files, same ID → `AtifError` naming both); `test_task_id_prefers_extra` (`extra.task_id` wins, else sha256 of first user message's text, first 12 hex chars, else stem); `test_field_text_paths` (`message`, `observation.results[0].content`, `tool_calls[0].arguments` equals the canonical JSON); `test_string_fields_lists_every_leaf`; `test_validate_cli` (`main(["validate", dir])` returns 0, and 1 with the path on a malformed file).
- [ ] **Step 2: Run** `uv run pytest tests/test_atif.py -v`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement** with `harbor.models.trajectories.Trajectory.model_validate`. `field` is a dotted path with `[i]` indexes.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: ATIF loading, IDs and validate`.

### Task 2: Harness converters through Harbor

**Files:**
- Create: `src/atif_evals/convert/__init__.py`, `src/atif_evals/convert/harbor_agents.py`, fixtures `tests/fixtures/claude/session.jsonl`, `tests/fixtures/claude/stream.jsonl`, `tests/fixtures/pi/session.jsonl`, `tests/fixtures/codex/rollout.jsonl`, `tests/test_convert_harbor.py`
- Modify: `src/atif_evals/cli.py` (add `convert`)

**Interfaces:**
- Consumes: `atif.load`, `atif.traj_id`.
- Produces: `convert(src: Path, fmt: str, out_dir: Path, prompt: str | None = None, task_id: str | None = None) -> list[Path]`, formats `claude-session`, `claude-stream`, `pi-session`, `codex-session`. Output file name `<trajectory id>.json`.

Calls: Claude, `ClaudeCode(logs_dir=tmp)._convert_events_to_trajectory(session_dir, logs_dir=tmp)` with the input copied to `session_dir/*.jsonl` (verified to work on `stream-json` too). Pi, `Pi(logs_dir=tmp)._load_trajectory()[0]` with the input at `tmp/pi/sessions/`. Codex, `Codex(logs_dir=tmp).convert_trajectory(tmp)` with the input under `tmp/sessions/`. `--prompt` inserts a `source: "user"` step 1 and renumbers. `--task-id` sets `extra.task_id`.

- [ ] **Step 1: Write failing tests**: per format, the output validates and keeps every tool call and result (fixture counts); `test_prompt_inserts_user_step`; `test_task_id_flag`; `test_unknown_format_exits_2`.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `feat: convert Claude Code, Pi and Codex sessions via Harbor`.

### Task 3: Converters Harbor doesn't have

**Files:**
- Create: `src/atif_evals/convert/openai_chat.py`, `src/atif_evals/convert/inspect_log.py`, `src/atif_evals/convert/otel.py`, fixtures under `tests/fixtures/{openai,inspect,otel}/`, `tests/test_convert_other.py`

**Interfaces:**
- Produces: formats `openai-chat` (JSONL, one `{"messages": [...]}` per line, `tool_calls` and `role: "tool"` messages), `inspect-log` (`.eval` file, one trajectory per sample from `inspect_ai.log.read_eval_log`), `otel` (OTLP JSON export of OpenInference spans: one trajectory per trace, LLM spans to agent steps, TOOL spans to tool calls and results), each registered in `convert.convert`.

- [ ] **Step 1: Write failing tests**: each fixture converts, validates, and preserves message order, tool call IDs and results; `test_otel_groups_by_trace_id`.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `feat: convert OpenAI chat logs, Inspect logs and OpenInference spans`.

### Task 4: Harness capture recipes

**Files:**
- Create: `harnesses/README.md`, `harnesses/claude-code/atif-capture.sh`, `harnesses/claude-code/settings.json`, `harnesses/pi/atif-capture.ts`, `tests/test_harnesses.py`

**Interfaces:**
- Consumes: the `atif-evals convert` CLI.
- Produces: the Claude Code hook reads the `SessionEnd` JSON on stdin, takes `transcript_path` and `cwd`, and runs `atif-evals convert <transcript_path> --from claude-session --out <cwd>/atif`. The Pi extension does the same for `ctx.sessionManager.getSessionFile()` on `session_shutdown`, with `--from pi-session`, spawned detached so it never blocks exit. Both write nothing when the project has no `atif/` directory, so capture is opt-in per project. The README covers both, plus batch conversion for Codex (`~/.codex/sessions`) and the OpenTelemetry route.

- [ ] **Step 1: Write failing tests**: `test_claude_hook_converts` (pipe a `SessionEnd` payload pointing at the Task 2 fixture into the script, and an ATIF file appears in `atif/`); `test_claude_hook_noop_without_atif_dir`.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement**. Check the Pi extension by hand: `pi -e harnesses/pi/atif-capture.ts`, end a one-turn session, and confirm the file.
- [ ] **Step 4: Run** the tests. Expected: PASS. Run Vale on `harnesses/README.md`.
- [ ] **Step 5: Commit** `feat: capture recipes for Claude Code and Pi`.

### Task 5: Labels and `check`

**Files:**
- Create: `src/atif_evals/labels.py`, `tests/fixtures/labels/` (`annotations.json`, `patterns.json` over the Task 1 fixtures), `tests/test_labels.py`
- Modify: `src/atif_evals/cli.py` (add `check`)

**Interfaces:**
- Consumes: `atif.load_dir`, `atif.field_text`, `atif.string_fields`.
- Produces: pydantic models `Annotation`, `Pattern`, `LabelSet`; `load_labels(dir: Path) -> LabelSet`; `resolve(ls: LabelSet, trajs) -> tuple[list[Annotation], list[Annotation]]` (placed, unplaced; re-anchors by quote in the stored field, then any field of any step); `label_matrix(ls, trajs) -> dict[str, dict[str, bool | None]]` mapping trajectory ID to mode to True (failure present), False (checked, no note) or None (unlabeled).

- [ ] **Step 1: Write failing tests**: `test_positive_negative_unlabeled`; `test_mode_added_later_is_unlabeled_for_earlier_reads`; `test_reanchor_after_step_renumber`; `test_emoji_offsets_are_code_points`; `test_unplaced_note_fails_check` (exit 1, note ID printed); `test_check_prints_counts_per_mode_and_split`; `test_schema_version_required`.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `feat: label model, anchors and check`.

### Task 6: Splits, `build` and the Inspect runtime

**Files:**
- Create: `src/atif_evals/splits.py`, `src/atif_evals/build.py`, `src/atif_evals/runtime.py`, `src/atif_evals/templates/task.py.tmpl`, `tests/test_build.py`, `tests/test_runtime.py`
- Modify: `src/atif_evals/cli.py` (add `build`)

**Interfaces:**
- Consumes: `labels.label_matrix`, `atif.task_id`.
- Produces: `assign(task_ids: Iterable[str], seed: str = "atif-evals") -> dict[str, str]`; `build(data_dir: Path, out: Path, seed: str) -> None`, writing `dataset.jsonl` (`id`, `input` (the task's first user message), `target` (JSON of labeled modes only), `metadata` `{trajectory, task_id, split}`), `splits.json`, `task.py`, `checks/`, `prompts/`. In `runtime`: `replay()` solver (loads the trajectory into `state.metadata["trajectory"]`, no model call), `mode_scorer(mode: str, base: Path)` (runs `checks/<mode>.py::check(t: Trajectory) -> Verdict` or the judge on `prompts/<mode>.md`), `render(t: Trajectory) -> str`, `Verdict(failed: bool, explanation: str, step_id: int | None)`. Judge prompts use `{mode}`, `{description}`, `{trajectory}` and end by asking for `FAIL` or `PASS` on the last line. Score value is `1` when the failure is present.

- [ ] **Step 1: Write failing tests**: `test_assign_is_stable_when_tasks_added`; `test_assign_fractions_near_15_45_40` (10,000 synthetic IDs, each within 2 points); `test_runs_of_one_task_share_a_split`; `test_build_is_byte_identical_twice`; `test_unlabeled_modes_absent_from_target`; `test_task_runs_with_check` (`inspect_ai.eval(task, model="mockllm/model")` over a fixture with a code check, scores match the check); `test_judge_scorer_uses_grader_role` (`model_roles={"grader": "mockllm/model"}` with a canned `FAIL` output); `test_render_cuts_long_observation`.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `feat: splits, build and the Inspect replay runtime`.

### Task 7: `calibrate`

**Files:**
- Create: `src/atif_evals/calibrate.py`, `tests/test_calibrate.py`
- Modify: `src/atif_evals/cli.py`, `src/atif_evals/runtime.py` (a task-level metric that reports observed and corrected rates on unlabeled samples)

**Interfaces:**
- Consumes: Inspect eval logs from Task 6, `labels.label_matrix`.
- Produces: `rates(log: Path, labels, split: str) -> dict[str, ModeRates]` with `tp, fn, tn, fp, tpr, tnr` (`null` when a denominator is 0); `calibrate(log, data_dir, split) -> None`, which prints the rates and, for `split == "test"`, writes `calibration.json` `{version, grader_model, modes: {mode: {tpr, tnr, n_pos, n_neg, hash}}}`; `corrected(observed: float, tpr: float, tnr: float) -> float | None`.

- [ ] **Step 1: Write failing tests**: `test_rates_from_known_log`; `test_zero_positives_gives_null_tpr`; `test_corrected_formula_and_clip` (`corrected(0.3, 0.9, 0.8) == pytest.approx(0.1/0.7)`, `corrected(0.05, 0.9, 0.8) == 0.0`); `test_corrected_omitted_at_chance` (`tpr + tnr == 1` gives `None`); `test_corrected_omitted_on_model_or_hash_mismatch`; `test_only_test_split_writes_calibration`.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `feat: calibrate scorers against labels`.

### Task 8: `harbor` and `report`

**Files:**
- Create: `src/atif_evals/harbor_tasks.py`, `src/atif_evals/report.py`, `src/atif_evals/templates/harbor/` (`task.toml.tmpl`, `verify.sh.tmpl`), `tests/test_harbor.py`
- Modify: `src/atif_evals/cli.py`

**Interfaces:**
- Consumes: `build` output, `calibration.json`, `atif.task_id`.
- Produces: `write_tasks(data_dir, eval_dir, env: Path, out: Path) -> list[Path]`. One directory per task ID with `instruction.md`, `environment/` (copied from `env/<task_id>/` if present, else `env/`), `task.toml` (separate verifier, `artifacts = ["/logs/agent/trajectory.json"]`, `[verifier.env]` with `${ANTHROPIC_API_KEY}`-style references for the pinned grader, `[verifier] network_mode = "public"`), and a verifier that runs the eval task on the trajectory and writes `reward.json` `{mode: 0|1, ..., "any_failure": 0|1}`. `report(job_dir: Path, calibration: Path) -> str`: a table of agent × mode with observed and corrected rates.

- [ ] **Step 1: Write failing tests**: `test_one_task_per_task_id`; `test_no_user_step_is_skipped_with_warning`; `test_per_task_env_overrides_shared`; `test_task_toml_declares_trajectory_artifact` (parse with `tomllib`); `test_report_from_fake_job_dir`.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement**. Validate one generated task by hand with `harbor run` using Harbor's `oracle` or a cheap agent before closing the task.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: Harbor tasks and per-agent report`.

### Task 9: Review app on ATIF

**Files:**
- Create: `src/atif_evals/review/server.py`, `src/atif_evals/review/app.html`, `tests/test_review_server.py`
- Modify: `src/atif_evals/cli.py` (add `review <atif dir> [--data error_discovery_data] [--port 8765]`)

Start from the prototype at `~/work/error-discovery/{server.py,app.html}` (not in this repo). Its renderer and endpoints carry over. Change: records come from `atif.load_dir`, scopes are `(trajectory_id, step_id, field)`, offsets use code points (`Array.from` in JS), the per-trajectory "checked for" list writes `patterns.json` `checked`, and the samples, graph and suggestions endpoints keep the error-discovery skill's contract (`GET/POST /api/samples|annotations|patterns|suggestions`, `GET /api/graph`). No model calls: suggestions arrive by POST from the skill's subagents.

- [ ] **Step 1: Write failing tests** against the server: `test_annotations_roundtrip_schema_v1`; `test_suggestions_upsert_by_id`; `test_checked_marks_land_in_patterns`; `test_samples_serve_atif_steps`.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement**. Check in a browser: annotate an emoji span and confirm `check` places it.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: ATIF review app`.

### Task 10: Plugin, skill, README and end-to-end run

**Files:**
- Create: `.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json`, `skills/atif-evals/SKILL.md`, `README.md`, `LICENSE` (MIT), `tests/test_e2e.py`, `.github/workflows/ci.yml` (pytest, and Vale on the files Global Constraints names)

**Interfaces:**
- Consumes: every CLI command.
- Produces: the skill follows the design's six steps and names the evals skills by their plugin names (`evals:error-discovery`, `evals:write-code-eval`, `evals:write-judge-prompt`, `evals:validate-evaluator`). The README opens with the one-line purpose from the design and a ten-line quick start.

- [ ] **Step 1: Write failing test** `test_e2e`: synthetic stream fixture → `convert` → fixture labels → `check` → `build` → code check → `inspect eval` with `mockllm/model` → `calibrate --split test` → `harbor` writes tasks. Each stage exits 0, and the outputs exist.
- [ ] **Step 2: Run** it. Expected: FAIL.
- [ ] **Step 3: Write** the plugin files, skill, README and CI.
- [ ] **Step 4: Run** `uv run pytest -v` and Vale on the files Global Constraints names. Expected: all pass, 0 Vale errors. Install the plugin locally (`claude plugin marketplace add ./` then `claude plugin install atif-evals@atif-evals`) and confirm the skill lists.
- [ ] **Step 5: Commit** `feat: plugin, skill and docs`, tag `v0.1.0`.
