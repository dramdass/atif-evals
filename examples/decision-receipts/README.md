# Local decision receipts

A policy picks an action. A separate verifier evaluates the action against
the outcome. This tiny fixture contains two synthetic ATIF v1.8 candidate
exchanges and a separately pinned outcome receipt file. Both agents claim
success; one external receipt fails. Receipt outcomes, not claims, are counted.

From the repository root after `uv sync --locked`:

```sh
uv run --no-sync atif-evals join-decision-receipts examples/decision-receipts/traces \
  --receipts examples/decision-receipts/verifier-receipts.json \
  --receipt-sha256 "$(cat examples/decision-receipts/expected-receipt-sha256.txt)"
```

The report has two matched decisions, one passed, one failed. Both are
partial captures; zero are eligible as complete trajectories. See
[expected-report.json](expected-report.json).

## Contract

- Explicit candidate-only ATIF v1.8: two steps (user, agent), step IDs 1 and 2,
  `extra.partial_capture: true`, `extra.capture_kind: "decision-candidate-only"`,
  and `extra.decision_id`, a stable lowercase 64-hex logical decision ID. Define
  that ID with the policy/observation identity before generating a candidate.
- A verifier emits a separate JSON file with fields `schema` =
  `atif-decision-receipts/v1`, `trace_digest_algorithm` =
  `sha256-python-canonical-json-v1`, and `outcomes`: a list of objects
  containing exactly `decision_id`, `trace_sha256`, and `outcome`
  (the string `passed` or `failed`). The verifier supplies the trusted
  receipt-file SHA-256 to the operator independently of the candidate.
- `trace_sha256` is the SHA-256 of UTF-8 Python
  `json.dumps(raw_object, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`.
  This explicitly versioned Python JSON encoding is not RFC 8785 or the
  normalized ATIF trajectory digest. Reordered object members and indentation
  preserve the digest. Changing an accepted semantic value changes it.
  Decimal tokens must survive Python's shortest float representation without
  changing their mathematical value; lossy precision or underflow is rejected
  before hashing. Ordinary equivalent spellings such as `0.100e0` and `0.1`
  remain compatible. Unpaired Unicode surrogate escapes are rejected; Unicode
  is not normalized. Integers retain Python's exact integer representation.
  This narrows accepted inputs without changing existing valid digest bytes.
- The join checks strict bounded JSON, ATIF schema, candidate-only declaration,
  unique decision and trajectory IDs and trace digests, and a one-to-one
  receipt match. Missing, duplicated, swapped, unrecognized or mismatched
  inputs fail the whole report. On POSIX, directory descriptors pin candidate
  inputs, last-component symlinks are never followed, opened files must be
  regular, and candidate directory entries are checked again after the join.
  Explicit path ancestors are resolved by the operating system; this is not
  a filesystem sandbox or proof against an adversary with the same user ID.
  Only aggregate counts are emitted, no input
  text, identities, raw receipts or paths.

Hashes bind content, **not authenticity or verifier independence**. Obtain
the expected receipt-file hash from an independent trusted authority, not
from the candidate or the same untrusted channel; the checked-in hash here
only demonstrates reproducibility. The command cannot establish whether the
verifier is correct, whether the candidate ID represents a real unique
decision, or whether a declared capture is complete. The bridge rejects
non-candidate captures and cannot make partial captures eligible for outcome
benchmarks. Keep local outcomes and traces private; publish only reviewed
aggregates. No model or network is called by the join.
