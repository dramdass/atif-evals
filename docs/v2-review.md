# Experimental ATIF v2 review projection

The standard loader, scoring pipeline, Harbor job converter and collector remain
v1-only. For a controlled local review, `project-v2-review` uses the official
ATIF SDK 2.0.0 source from commit
[`66dfa36c57b2797b57950b589353c360404ecec0`](https://github.com/harbor-framework/atif/commit/66dfa36c57b2797b57950b589353c360404ecec0).
No base dependency or lockfile changes are required. In a locked Evals checkout:

```sh
sdk_dir=$(mktemp -d)
git clone https://github.com/harbor-framework/atif.git "$sdk_dir/atif"
git -C "$sdk_dir/atif" checkout --detach 66dfa36c57b2797b57950b589353c360404ecec0
uv sync --locked
export PYTHONPATH="$sdk_dir/atif/sdks/python/src"
.venv/bin/python -m atif_evals project-v2-review \
  "$sdk_dir/atif/conformance/v2/consolidation/basic-session/expected.atif.jsonl" \
  --trajectory-id traj-1 --out review.json
ATIF_V2_CONFORMANCE_ROOT="$sdk_dir/atif/conformance/v2" .venv/bin/python -m pytest tests/test_v2_review.py -q
```

Use a distinct review directory, not a directory with original v1 captures or
both representations of the same run. The command accepts one local file
(maximum 64 MiB) and one explicitly identified completed root. It rejects
unknown records, parser/validation/consolidation warnings or errors, child and
inherited-prefix trajectories, incomplete statuses and split projections. It
never overwrites files. Event and snapshot representations produce the same
projection ID from session and trajectory IDs; duplicate IDs are rejected by
the v1 directory loader. Input SHA-256 and loss finding counts are recorded.

The official basic-session fixture has one completed root with three steps and
one human input, and a cancelled retry with one local agent step. The SDK's
v1 downgrade of the retry rehydrates parent steps, which would duplicate the
human input if both were counted. The root downgrade itself reports ten loss
warnings, including action, metrics, environment and lineage information. The
truncated-tail fixture reports a reader warning and validation errors; the
minimal migrated fixture is running. None of these warrants outcome scoring.

Every projection is marked partial, even when the root is completed. Original
reward/extra metadata is not copied. This projection is for inspecting message
fields, not tool coverage, metrics, eval outcome, authenticated trace proof,
or a replacement for native v2 evaluation. Normal scoring and window capture
checks reject use as a full trace. There is no implicit dual-write migration.
