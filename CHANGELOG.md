# Changelog

## Unreleased

- `reward` and `calibrate --split test` refuse logs whose eval failed, and `reward` refuses missing scores. A crashed scorer used to read as a pass.
- Judge verdict lines that name both PASS and FAIL, or don't open with the verdict, are asked again instead of guessed.
- Calibration records a hash of the mode description and stops applying when it changes.
- Add `suggest --strategy random` for calibration labels, and warn that the other strategies bias TPR and TNR.
- Bootstrap intervals no longer have zero width when every task has the same rate.
- `compare` warns when scorer versions or judge models differ, `distill` prints label counts, `report` names trials without a `reward.json`, and `breakdown --reliability` prints its warnings.
- `audit` works on Harbor job directories again.
- `convert` exits 1 when it writes nothing, and reports bad input without a traceback. Converters keep records that contain U+0085, U+2028 or U+2029, and replace lone surrogates with U+FFFD.
- The review app records a quick "no" over an earlier note, undo restores the earlier label, and saves from two tabs are merged.
- Capture recipes add `atif/.gitignore`, so git ignores captured transcripts by default.

## 0.2.0

- Relicensed to Apache License 2.0.
- Add dual-uncertainty Rogan-Gladen confidence intervals (Lee et al., 2026), Wilson TPR/TNR CIs, Youden's J, Cohen's kappa, MCC, delta-method label-budget power planner (`calibrate --power`), unbiased `pass@k`/`pass^k` (`breakdown --reliability`), eight built-in deterministic trajectory audits (`audit`), and Holm-Bonferroni paired comparisons (`compare`).
- Add failure-mode coverage and conditional lift (`breakdown --coverage --lift`), unexplained-failure review triage (`suggest --unexplained`), judge-to-code distillation gate (`distill`), FP/FN error triage (`errors`), criteria-drift Cohen's kappa and blind re-audit queuing (`drift`), zero-LLM agent phase transition matrix (`transitions`), and single-file SHA-256 CSP-locked HTML Eval Card (`card`).

## 0.1.12

- Eliminate intermediate-symlink escapes in `convert/harbor_job.py` and `report.py` via step-by-step `dir_fd` `O_NOFOLLOW` directory opens.
- Add `atif.read_local_eval_log` with bounded ZIP-bomb/encrypted-entry checks and route all converters, eval log readers, `labels.py`, `runtime.py`, `harbor_tasks.py`, and CLI commands through bounded `O_NOFOLLOW` reads and strict finite JSON parsing/serialization.
- Enforce root containment, intermediate symlink rejection, mandatory `trajectory_sha256` verification, and mode-name validation in `quick.py`.
- Replace `shutil.copytree` in `harbor_tasks.py` with a no-follow regular-file copy walker; require exactly one `.eval` file in `templates/harbor/test.sh`.
- Harden review servers (`daemon_threads`, socket timeouts, `/api/label` write ordering, `/api/annotations` & `/api/patterns` referential integrity, strict `/api/suggestions` schema/bounds, clean error handling), `app.html` map/quick-label guards, `build.py` & `classification.py` atomic `dir_fd` `0600` writes, `breakdown.py` finite rewards, `report.py` calibration verification, `atif.py` `_text_parts`, `toolcalls.py` process-substitution/`awk`/`sed`/`git`/`inert` checks, `claude_cli.py` model validation/output caps, and least-privilege Node 24 CI workflows.

## 0.1.11

- Fix default `build --out evals/atif` layout by materializing validated copies under `out/trajectories/` when sources lie outside `out.parent`, and wire `--eval-dir` digest verification into `suggest`.
- Harden `toolcalls.py` quoted-redirect (`>`, `tee`) and command-substitution (`$()`, backtick) detection.
- Harden review server, `classification.py`, `labels.py`, `app.html`, `validate` CLI, Harbor/interaction converters, `atif-capture.sh`, `receipts.py` diagnostics, and `tb2-audit` tracker/workflow.

## 0.1.10

- Restrict ATIF field path resolution to allowlisted step fields and Pydantic model fields; reject dunder/private attribute traversal in labels and the review server.
- Validate and shell-quote Harbor task grader model and provider strings before generating `task.toml` and `test.sh`.
- Replace sequential judge prompt replacement with single-pass substitution and confine trajectory paths in `runtime.py`.
- Use bounded `O_NOFOLLOW | O_NONBLOCK` regular-file reads across ATIF loading, classification, and v2 review projections; write v2 projections with mode `0600`.
- Enforce Origin/Sec-Fetch-Site checks on review server writes, validate `/api/patterns` and `/api/*` payloads, escape labels in `app.html`, default `LITELLM_LOCAL_MODEL_COST_MAP=True`, harden `tb2-tracker.yml` credential handling, and fix space handling in `atif-capture.sh`.

## 0.1.9

- Reject lossy decimal JSON tokens before receipt hashing: distinct values that underflow or round to the same float no longer share an accepted digest. Reject unpaired Unicode surrogate escapes; compatible canonical digests are unchanged.
- Open receipt and candidate files without following final-component symlinks; pin candidate directory descriptors, check opened file types and census before reporting, and reject non-regular files without blocking.
- Treat malformed falsey partial-capture flags as unobservable, not complete capture.

## 0.1.8

- Add a strict local partial-decision join using a separately trusted verifier receipt-file digest and versioned raw trace digest. Return aggregate outcomes only; never upgrade capture eligibility.
- Reject duplicate, swapped, missing, malformed and mismatched receipts before reporting.
- Keep explicit candidate-only projections out of full-run evaluation and observable-response counts, even if their partial flag is absent.
- Add opt-in ATIF v2 review-only projection with pinned official SDK conformance fixtures. This is not v2 outcome evaluation.

## 0.1.7

- Pin the tested Python and uv versions and CI action commits; install with the checked-in lock and run without implicit sync.
- Check that stale manifests fail locked synchronization without rewriting the lock.
- Replay the synthetic inference incident in a network namespace with an empty environment; validate fixtures and build with separate build constraints.

## 0.1.6

- Bind generated benchmark rows and direct trajectory replays to a SHA-256 digest of the normalized ATIF capture. Reject changed content, duplicate trajectory IDs, and unbound legacy dataset rows; rebuild prior datasets before scoring.
- Reject partial captures before direct benchmark construction and again at replay time. Incomplete capture kind declarations or malformed partial flags cannot bypass the check.
- Require mode names to be single filename components before resolving trusted check/prompt files. Reject duplicate runtime modes and traversal names before loading check code.

## 0.1.5

- Reject duplicate annotation IDs, duplicate failure-mode names and dangling annotation references before building benchmarks.
- Treat positive notes whose evidence no longer resolves as unlabeled, not verified negatives. Deleting a note clears its mode reference and checked marker.
- Escape annotation/suggestion identifiers and reject malformed graph coordinates in the review UI; restrict both review pages to hash-pinned scripts and same-origin resources.
- Do not cache or automatically restore private notes in browser local storage. Server-side review files remain the source of truth; old browser backups are left untouched.

## 0.1.4

- Reject unsafe Claude session IDs before creating private temporary directories.
- Fail closed on duplicate trajectory identities in in-memory normalization, matching disk conversion.
- Link offline diagnostic-to-review workflow and update all install/capture version references.
