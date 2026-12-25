# Terminal-Bench 2.0: Terminus2 with GLM-5

Measured December 25, 2026 from one public submission, not a leaderboard comparison.

| Measurement | Result |
|---|---:|
| Discovered trials | 445 |
| Converted trajectories | 445 |
| Runs with verifier outcomes | 428 |
| Missing verifier outcome (excluded) | 17 |
| Verifier passes (reward ≥ 1) | 231/428 (54.0%) |
| Explicit completion among labeled runs | 334 |
| Distinct tasks in the completion cohort | 78 |
| Incorrect completion | 113/334 (33.8%) |
| 95% task-bootstrap interval | 24.7% to 43.2% |
| Only looked after last edit, among incorrect completions | 14/113 (12.4%) |

For this Terminus submission, completion is explicit: a `mark_task_complete` call
followed by termination without a recorded timeout or error. The 17 missing
outcomes never enter pass/fail rates. The interval resamples the 78 distinct
completion tasks with replacement, retaining each selected task's runs
(1,000 replicates, seed 0). It describes within-submission uncertainty, not a
general model-performance estimate.

The post-edit check detects read-only, cleanup or absent commands after the
last captured edit using lexical rules. It does not establish whether tests
passed, whether commands were appropriate, or why the verifier failed.

## Reproduce

Use [atif-evals v0.1.3](https://github.com/dramdass/atif-evals/tree/1826d9bcfa225f076ea8b4d34646efdea33d7514),
the pinned data revision and only this submission. Python and uv are required.

```sh
git clone --branch v0.1.3 https://github.com/dramdass/atif-evals
cd atif-evals
ATIF_TRACKER_MAX_DOWNLOAD_BYTES=250000000 uv run python examples/tb2-audit/tracker.py \
  --revision 572b2614be2c0cb2527e14f5b1e4026f1072e6c1 \
  --only Terminus2__GLM-5 --batch-size 1 --out /tmp/atif-tb2-public
```

Source: [public dataset revision](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard/tree/572b2614be2c0cb2527e14f5b1e4026f1072e6c1);
submission-tree hash `8b9eacdc2913b2faf4998e663136899dc174dd62`;
check revision `aa2c010c4ba4f018`.

The isolated tracked-source run completed with exit code 0 under the indexed
250 MB download budget. No model calls, GPU runs, or per-trial output files were
requested. The tracker deleted temporary downloads. The
[aggregate JSON](terminus2-glm5-public-replay.json) retains tracker summary
counts and rates only; the two numeric rate numerators are uniquely recovered
from the exact denominators and three-decimal tracker rates.
