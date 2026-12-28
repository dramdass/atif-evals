"""The atif-evals command line."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from . import atif

COMMANDS = {}


def _existing_dir(path: Path) -> Path:
    """load_dir treats a missing directory as empty, which hides a mistyped path."""
    if not path.is_dir():
        raise atif.AtifError(f"{path}: no such directory")
    return path


def command(name):
    def wrap(fn):
        COMMANDS[name] = fn
        return fn
    return wrap


@command("validate")
def _validate(sub):
    p = sub.add_parser("validate", help="check ATIF files against v1.0 through v1.8")
    p.add_argument("dir", type=Path)

    def run(a):
        import errno
        import os

        if not (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_NONBLOCK") and hasattr(os, "O_DIRECTORY")):
            print("secure local directory input requires POSIX directory opens", file=sys.stderr)
            return 1
        v2_suffixes = (
            (".atif.jsonl", "ATIF v2 snapshot without a v1 counterpart is not supported"),
            (".atif.jsonl.gz", "ATIF v2 snapshot without a v1 counterpart is not supported"),
            (".atif-e.jsonl", "ATIF v2 event stream without a v1 snapshot is not supported"),
            (".atif-e.jsonl.gz", "ATIF v2 event stream without a v1 snapshot is not supported"),
        )
        try:
            dir_fd = os.open(a.dir, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_DIRECTORY)
        except OSError as exc:
            if exc.errno == errno.ENOTDIR:
                for suffix, msg in v2_suffixes:
                    if a.dir.name.endswith(suffix):
                        print(f"{a.dir}: {msg}", file=sys.stderr)
                        return 1
                try:
                    atif.load(a.dir)
                except atif.AtifError as e:
                    print(f"{a.dir}: {e}", file=sys.stderr)
                    return 1
                return 0
            print(f"{a.dir}: {exc}", file=sys.stderr)
            return 1
        bad = 0
        seen: dict[str, Path] = {}
        try:
            with os.scandir(dir_fd) as entries:
                names = sorted(entry.name for entry in entries)
            name_set = set(names)
            for suffix, msg in v2_suffixes:
                for name in names:
                    if name.endswith(suffix) and (name.removesuffix(suffix) + ".json") not in name_set:
                        print(f"{a.dir / name}: {msg}", file=sys.stderr)
                        bad += 1
            for name in names:
                if not name.endswith(".json"):
                    continue
                f = a.dir / name
                try:
                    t = atif.load(Path(name), dir_fd=dir_fd)
                except atif.AtifError as e:
                    print(f"{f}: {e}", file=sys.stderr)
                    bad += 1
                    continue
                tid = atif.traj_id(t, f)
                if tid in seen:
                    print(f"trajectory id {tid!r} appears in both {seen[tid]} and {f}", file=sys.stderr)
                    bad += 1
                else:
                    seen[tid] = f
        finally:
            os.close(dir_fd)
        return 1 if bad else 0
    p.set_defaults(run=run)


@command("convert")
def _convert(sub):
    from .convert import FORMATS, convert

    p = sub.add_parser("convert", help="convert agent logs to ATIF")
    p.add_argument("src", type=Path)
    p.add_argument("--from", dest="fmt", required=True, choices=sorted(FORMATS))
    p.add_argument("--out", type=Path, default=Path("atif"))
    p.add_argument("--prompt", help="text, or @file, for a first user step the source lacks")
    p.add_argument("--task-id")

    def run(a):
        prompt = a.prompt
        try:
            if prompt and prompt.startswith("@"):
                prompt = atif.read_regular_bytes(Path(prompt[1:])).decode("utf-8")
            written = convert(a.src, a.fmt, a.out, prompt=prompt, task_id=a.task_id)
        except ValidationError as exc:
            # Its message quotes the transcript, and capture hooks log this output.
            print(f"{a.src}: not a valid {a.fmt} input ({exc.error_count()} schema errors)", file=sys.stderr)
            return 1
        except (atif.AtifError, ValueError, OSError) as exc:
            print(exc, file=sys.stderr)
            return 1
        for f in written:
            print(f)
        if not written:
            print(f"{a.src}: no {a.fmt} trajectories found; nothing written", file=sys.stderr)
            return 1
        return 0
    p.set_defaults(run=run)


@command("project-v2-review")
def _project_v2_review(sub):
    p = sub.add_parser("project-v2-review", help="explicitly project one completed v2 root for review only")
    p.add_argument("src", type=Path)
    p.add_argument("--trajectory-id", required=True)
    p.add_argument("--out", type=Path, required=True, help="new .json file; never overwrite")

    def run(a):
        from .v2_review import write_projection
        try:
            print(write_projection(a.src, a.trajectory_id, a.out))
        except atif.AtifError as exc:
            print(exc, file=sys.stderr)
            return 1
        return 0
    p.set_defaults(run=run)


@command("join-decision-receipts")
def _join_decision_receipts(sub):
    p = sub.add_parser("join-decision-receipts", help="aggregate matched partial decision receipts, never grade full trajectories")
    p.add_argument("traces", type=Path)
    p.add_argument("--receipts", type=Path, required=True)
    p.add_argument("--receipt-sha256", required=True, help="file digest obtained from the independent verifier")
    def run(a):
        import json
        from .receipts import join, ReceiptError
        try:
            print(json.dumps(join(a.traces,a.receipts,a.receipt_sha256),indent=2,allow_nan=False))
        except (ReceiptError,OSError,ValueError):
            print("receipt join failed: invalid, duplicate, missing or mismatched input; no report produced",file=sys.stderr)
            return 1
        return 0
    p.set_defaults(run=run)


@command("check")
def _check(sub):
    p = sub.add_parser("check", help="validate labels and count them per failure mode")
    p.add_argument("dir", type=Path, help="directory of ATIF files")
    p.add_argument("--labels", type=Path, default=Path("error_discovery_data"))
    p.add_argument("--seed", default="atif-evals")

    def run(a):
        from . import labels
        try:
            ls = labels.load_labels(a.labels)
            trajs = atif.load_dir(_existing_dir(a.dir))
        except (labels.LabelError, atif.AtifError) as e:
            print(e, file=sys.stderr)
            return 1
        placed, unplaced = labels.resolve(ls, trajs)
        for u in unplaced:
            print(f"note {u.id} on {u.trajectory_id}: quote not found: {u.quote[:60]!r}", file=sys.stderr)
        from . import splits
        matrix = labels.label_matrix(ls, placed, trajs)
        tasks = {tid: atif.task_id(t, p) for tid, (p, t) in trajs.items()}
        split_of = splits.assign(sorted(set(tasks.values())), a.seed)
        print(f"{'mode':<40} {'split':<6} {'positive':>8} {'negative':>8} {'unlabeled':>9}")
        for name in ("train", "dev", "test"):
            part = {tid: v for tid, v in matrix.items() if split_of[tasks[tid]] == name}
            for m, n in labels.counts(part).items():
                print(f"{m:<40} {name:<6} {n['positive']:>8} {n['negative']:>8} {n['unlabeled']:>9}")
        return 1 if unplaced else 0
    p.set_defaults(run=run)


@command("build")
def _build(sub):
    p = sub.add_parser("build", help="write an Inspect task, dataset and splits")
    p.add_argument("dir", type=Path, help="directory of ATIF files")
    p.add_argument("--labels", type=Path, default=Path("error_discovery_data"))
    p.add_argument("--out", type=Path, default=Path("evals/atif"))
    p.add_argument("--seed", default="atif-evals")

    def run(a):
        from . import labels
        from .build import build
        try:
            build(_existing_dir(a.dir), a.labels, a.out, a.seed)
        except (labels.LabelError, atif.AtifError) as e:
            print(e, file=sys.stderr)
            return 1
        print(a.out / "task.py")
        return 0
    p.set_defaults(run=run)


@command("calibrate")
def _calibrate(sub):
    p = sub.add_parser("calibrate", help="measure scorers against labels, or correct unlabeled rates")
    p.add_argument("log", type=Path, help="Inspect eval log")
    p.add_argument("--split", required=True, choices=["train", "dev", "test", "all", "unlabeled"])
    p.add_argument("--eval-dir", type=Path, default=Path("evals/atif"), help="the build output")
    p.add_argument("--power", action="store_true", help="show delta-method Rogan-Gladen label-budget power plan")
    p.add_argument("--target-hw", type=float, default=0.06, help="target corrected 95% CI half-width (default: 0.06)")
    p.add_argument("--json", dest="as_json", action="store_true", help="emit machine-readable JSON")

    def run(a):
        import json
        from dataclasses import asdict
        from . import calibrate
        try:
            target_hw = calibrate._validate_target_hw(a.target_hw)
            if a.split == "unlabeled":
                res = calibrate.unlabeled_rates(a.log, a.eval_dir / "calibration.json")
                if a.as_json:
                    print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
                    return 0
                for m, v in res.items():
                    obs_lo, obs_hi = v["observed_ci"]
                    if v["corrected"] is None:
                        c_s = "n/a"
                    elif v.get("corrected_ci") is not None:
                        c_lo, c_hi = v["corrected_ci"]
                        c_s = f"{v['corrected']:.3f} ({c_lo:.2f}-{c_hi:.2f})"
                    else:
                        c_s = f"{v['corrected']:.3f}"
                    extra = v["note"]
                    if not extra and v.get("optimal_pos_share") is not None:
                        extra = f"target_cal_pos={v['optimal_pos_share']:.0%}"
                    print(
                        f"{m:<36} n={v['n']:<5} observed={v['observed']:.3f} ({obs_lo:.2f}-{obs_hi:.2f}) "
                        f"corrected={c_s} {extra}".rstrip()
                    )
                return 0
            res = calibrate.calibrate(a.log, a.eval_dir, a.split)
            if a.as_json:
                payload = {}
                for m, v in sorted(res.items()):
                    row = asdict(v)
                    if a.power:
                        row["power_plan"] = calibrate.power_plan(
                            v.tpr, v.tnr, v.tp + v.fn, v.tn + v.fp, target_half_width=target_hw
                        )
                    payload[m] = row
                print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
                return 0
            calibrate.print_rates(res, show_power=a.power, target_hw=target_hw)
            return 0
        except (atif.AtifError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1
    p.set_defaults(run=run)


@command("breakdown")
def _breakdown(sub):
    p = sub.add_parser("breakdown", help="failure-mode rates per agent, with confidence intervals, from an Inspect log")
    p.add_argument("log", type=Path)
    p.add_argument("--eval-dir", type=Path, default=Path("evals/atif"), help="where calibration.json lives")
    p.add_argument("--by", default="agent", help="sample metadata field to group by")
    p.add_argument("--outcome", choices=["all", "failed", "passed"], default="all",
                   help="only runs the verifier failed or passed")
    p.add_argument("--given", metavar="MODE", help="only runs where this mode was flagged")
    p.add_argument("--reliability", action="store_true", help="include pass@k, pass^k and task consistency summary")
    p.add_argument("--coverage", action="store_true", help="include failure-mode coverage of verifier failures")
    p.add_argument("--lift", action="store_true", help="include conditional lift P(verifier-failed | mode)")
    p.add_argument("--json", dest="as_json", action="store_true", help="emit machine-readable JSON")

    def run(a):
        import json
        from .breakdown import (
            breakdown, coverage, format_coverage, format_lift,
            format_reliability, format_rows, lift, reliability_by_group,
        )
        try:
            log = atif.read_local_eval_log(a.log)
            rows = breakdown(a.log, a.eval_dir / "calibration.json", by=a.by, outcome=a.outcome, given=a.given, _log=log)
            rel = reliability_by_group(a.log, by=a.by, _log=log) if a.reliability else None
            cov = coverage(a.log, by=a.by, _log=log) if a.coverage else None
            lft = lift(a.log, by=a.by, _log=log) if a.lift else None
        except (atif.AtifError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1
        if a.as_json:
            payload = {"rows": rows}
            if rel is not None:
                payload["reliability"] = rel
            if cov is not None:
                payload["coverage"] = cov
            if lft is not None:
                payload["lift"] = lft
            print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
            return 0
        print(format_rows(rows))
        if rel is not None:
            print()
            print(format_reliability(rel))
        if cov is not None:
            print()
            print(format_coverage(cov))
        if lft is not None:
            print()
            print(format_lift(lft))
        return 0
    p.set_defaults(run=run)


@command("audit")
def _audit(sub):
    from .audits import BUILTIN_CHECKS

    p = sub.add_parser("audit", help="run deterministic verification, reliability and reward-hacking audits on ATIF runs")
    p.add_argument("src", type=Path, help="ATIF file, ATIF directory, or Harbor job directory")
    p.add_argument("--check", action="append", choices=sorted(BUILTIN_CHECKS),
                   help="limit to specific built-in check(s); default runs all")
    p.add_argument("--fail-on", action="append", choices=sorted(BUILTIN_CHECKS),
                   help="exit 2 if any listed check flags >=1 run")
    p.add_argument("--json", dest="as_json", action="store_true", help="emit machine-readable JSON")

    def run(a):
        import json
        from .audits import audit, format_audit
        try:
            doc = audit(a.src, checks=a.check)
        except (atif.AtifError, ValueError) as e:
            print(e, file=sys.stderr)
            return 1
        if a.as_json:
            print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))
        else:
            print(format_audit(doc))
        if a.fail_on:
            for agent_data in doc["agents"].values():
                for name in a.fail_on:
                    if agent_data["checks"].get(name, {}).get("flagged", 0) > 0:
                        return 2
        return 0
    p.set_defaults(run=run)


@command("compare")
def _compare(sub):
    p = sub.add_parser("compare", help="paired task-clustered comparison between two agents or two Inspect logs")
    p.add_argument("log_a", type=Path, help="baseline Inspect eval log")
    p.add_argument("log_b", type=Path, nargs="?", default=None, help="optional candidate Inspect eval log")
    p.add_argument("--a", dest="group_a", help="baseline group name (required when comparing within one log)")
    p.add_argument("--b", dest="group_b", help="candidate group name (required when comparing within one log)")
    p.add_argument("--by", default="agent", help="sample metadata field naming groups")
    p.add_argument("--given", metavar="MODE", help="condition on runs where MODE was flagged")
    p.add_argument("--json", dest="as_json", action="store_true", help="emit machine-readable JSON")

    def run(a):
        import json
        from .compare import compare_logs, format_comparison
        try:
            doc = compare_logs(a.log_a, a.log_b, group_a=a.group_a, group_b=a.group_b, by=a.by, given=a.given)
        except (atif.AtifError, ValueError) as e:
            print(e, file=sys.stderr)
            return 1
        if a.as_json:
            print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))
        else:
            print(format_comparison(doc))
        return 0
    p.set_defaults(run=run)


@command("distill")
def _distill(sub):
    p = sub.add_parser("distill", help="check whether deterministic code checks match an LLM judge on labeled runs")
    p.add_argument("log_judge", type=Path, help="Inspect eval log scored by LLM judge")
    p.add_argument("log_code", type=Path, help="Inspect eval log scored by candidate code check(s)")
    p.add_argument("--split", choices=["train", "dev", "test", "all"], default="dev")
    p.add_argument("--json", dest="as_json", action="store_true")

    def run(a):
        import json
        from .compare import distill_check, format_distill
        try:
            rows = distill_check(a.log_judge, a.log_code, split=a.split)
        except (atif.AtifError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1
        if a.as_json:
            print(json.dumps(rows, indent=2, sort_keys=True, allow_nan=False))
        else:
            print(format_distill(rows))
        return 0
    p.set_defaults(run=run)


@command("errors")
def _errors(sub):
    p = sub.add_parser("errors", help="list scorer FP/FN disagreements against human labels for fast triage")
    p.add_argument("log", type=Path)
    p.add_argument("--split", choices=["train", "dev", "test", "all"], default="dev")
    p.add_argument("--mode", default=None)
    p.add_argument("--json", dest="as_json", action="store_true")

    def run(a):
        import json
        from .diagnostics import errors_triage, format_errors
        try:
            rows = errors_triage(a.log, split=a.split, mode=a.mode)
        except (atif.AtifError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1
        if a.as_json:
            print(json.dumps(rows, indent=2, sort_keys=True, allow_nan=False))
        else:
            print(format_errors(rows))
        return 0
    p.set_defaults(run=run)


@command("drift")
def _drift(sub):
    p = sub.add_parser("drift", help="measure criteria drift (Cohen's kappa) or queue blind re-audit traces")
    p.add_argument("dir", type=Path, help="directory of ATIF files")
    p.add_argument("--labels", type=Path, default=Path("error_discovery_data"))
    p.add_argument("--against", type=Path, default=None, help="second label directory for inter-annotator / re-audit drift")
    p.add_argument("--queue-blind", action="store_true", help="queue a blind re-audit sample in suggestions.json")
    p.add_argument("--fraction", type=float, default=0.15, help="fraction of checked runs per mode to re-audit blindly")
    p.add_argument("--json", dest="as_json", action="store_true")

    def run(a):
        import json
        from . import labels
        from .diagnostics import criteria_drift, format_drift, queue_blind_reaudit
        if a.queue_blind:
            try:
                queued = queue_blind_reaudit(a.dir, a.labels, fraction=a.fraction)
            except (atif.AtifError, labels.LabelError, ValueError) as exc:
                print(exc, file=sys.stderr)
                return 1
            if a.as_json:
                print(json.dumps(queued, indent=2, sort_keys=True, allow_nan=False))
            else:
                print(f"{len(queued)} blind re-audit runs queued in {a.labels / 'suggestions.json'}")
            return 0
        if a.against is None:
            print("pass either --against <second-labels-dir> or --queue-blind", file=sys.stderr)
            return 1
        try:
            rows = criteria_drift(a.dir, a.labels, a.against)
        except (atif.AtifError, labels.LabelError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1
        if a.as_json:
            print(json.dumps(rows, indent=2, sort_keys=True, allow_nan=False))
        else:
            print(format_drift(rows))
        return 0
    p.set_defaults(run=run)


@command("transitions")
def _transitions(sub):
    p = sub.add_parser("transitions", help="agent phase transition matrix (pass vs fail) and first-failure step attribution")
    p.add_argument("log", type=Path)
    p.add_argument("--eval-dir", type=Path, default=None, help="benchmark directory for resolving trajectory paths")
    p.add_argument("--json", dest="as_json", action="store_true")

    def run(a):
        import json
        from .diagnostics import format_transitions, phase_transitions
        try:
            rep = phase_transitions(a.log, eval_dir=a.eval_dir)
        except (atif.AtifError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1
        if a.as_json:
            print(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False))
        else:
            print(format_transitions(rep))
        return 0
    p.set_defaults(run=run)


@command("card")
def _card(sub):
    p = sub.add_parser("card", help="generate a single-file SHA-256 CSP-hardened HTML Eval Card")
    p.add_argument("log", type=Path)
    p.add_argument("--out", type=Path, required=True, help="output .html file path")
    p.add_argument("--eval-dir", type=Path, default=None, help="optional eval directory containing calibration.json and trajectory root")
    p.add_argument("--by", default="agent")
    p.add_argument("--compare", type=Path, default=None, help="optional second Inspect log for paired A/B table")
    p.add_argument("--a", dest="group_a", default=None)
    p.add_argument("--b", dest="group_b", default=None)

    def run(a):
        from .html_card import render_eval_card_html, write_eval_card
        cal = (a.eval_dir / "calibration.json") if a.eval_dir is not None else None
        try:
            html_text = render_eval_card_html(
                a.log,
                calibration=cal,
                by=a.by,
                compare_log=a.compare,
                group_a=a.group_a,
                group_b=a.group_b,
                eval_dir=a.eval_dir,
            )
            write_eval_card(a.out, html_text)
        except (atif.AtifError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1
        print(a.out)
        return 0
    p.set_defaults(run=run)


@command("reward")
def _reward(sub):
    p = sub.add_parser("reward", help="print a Harbor reward.json from an Inspect log of one trajectory")
    p.add_argument("log", type=Path)

    def run(a):
        import json

        try:
            log = atif.read_local_eval_log(a.log)
            # inspect eval exits 0 when a scorer crashes, and a missing score must not read as a pass.
            atif.require_complete_log(log, a.log)
            rewards: dict[str, int] = {}
            for s in log.samples:
                for name, sc in s.scores.items():
                    rewards[name] = max(rewards.get(name, 0), 1 if sc.value == 1 else 0)
            rewards["any_failure"] = max(rewards.values(), default=0)
            print(json.dumps(rewards, sort_keys=True, allow_nan=False))
            return 0
        except (atif.AtifError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1
    p.set_defaults(run=run)


@command("harbor")
def _harbor(sub):
    p = sub.add_parser("harbor", help="write one Harbor task per task ID")
    p.add_argument("dir", type=Path, help="directory of ATIF files")
    p.add_argument("--eval-dir", type=Path, default=Path("evals/atif"))
    p.add_argument("--env", type=Path, required=True, help="environment dir, shared or one subdir per task ID")
    p.add_argument("--out", type=Path, default=Path("harbor-tasks"))

    def run(a):
        from .harbor_tasks import write_tasks
        try:
            for d in write_tasks(a.dir, a.eval_dir, a.env, a.out):
                print(d)
        except (atif.AtifError, ValueError) as e:
            print(e, file=sys.stderr)
            return 1
        return 0
    p.set_defaults(run=run)


@command("report")
def _report(sub):
    p = sub.add_parser("report", help="observed and corrected failure rates per agent for a Harbor job")
    p.add_argument("job_dir", type=Path)
    p.add_argument("--calibration", type=Path, default=Path("evals/atif/calibration.json"))
    p.add_argument("--json", dest="as_json", action="store_true", help="emit machine-readable JSON")

    def run(a):
        import json
        from .report import report, report_data
        try:
            if a.as_json:
                unscored: list[str] = []
                rows = report_data(a.job_dir, a.calibration, unscored=unscored)
                print(json.dumps(rows, indent=2, sort_keys=True, allow_nan=False))
                if unscored:
                    print(f"{len(unscored)} trials have no reward.json and are not in these rates", file=sys.stderr)
                return 0
            print(report(a.job_dir, a.calibration))
            return 0
        except (atif.AtifError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1
    p.set_defaults(run=run)


@command("suggest")
def _suggest(sub):
    from .quick import STRATEGIES

    p = sub.add_parser("suggest", help="queue a scorer's verdicts or unexplained failures for review")
    p.add_argument("log", type=Path, help="Inspect eval log")
    p.add_argument("--mode", action="append", default=[], help="repeat for several modes")
    p.add_argument("--unexplained", action="store_true", help="queue verifier-failed runs where zero modes fired")
    p.add_argument("--data", type=Path, default=Path("error_discovery_data"))
    p.add_argument("--eval-dir", type=Path, default=None, help="benchmark directory for resolving relative trajectory paths")
    p.add_argument("-n", type=int, default=20, help="runs per mode (or max unexplained runs)")
    p.add_argument("--strategy", choices=STRATEGIES, default="task-diverse",
                   help="sampling strategy: task-diverse (default), adaptive (Lee et al.), balanced, or random (use for calibration labels)")
    p.add_argument("--calibration", type=Path, default=None,
                   help="optional calibration.json for adaptive allocation")

    def run(a):
        from .quick import suggest, suggest_unexplained
        try:
            if a.unexplained:
                out = suggest_unexplained(a.log, a.data, n=a.n, eval_dir=a.eval_dir)
                print(f"{len(out)} unexplained failure runs queued; open the review app to open-code new modes")
                return 0
            if not a.mode:
                print("pass at least one --mode or --unexplained", file=sys.stderr)
                return 1
            out = suggest(a.log, a.mode, a.data, a.n, eval_dir=a.eval_dir,
                          strategy=a.strategy, calibration=a.calibration)
        except (atif.AtifError, ValueError) as e:
            print(e, file=sys.stderr)
            return 1
        print(f"{len(out)} runs to label; open the review app's Quick label tab")
        if a.strategy != "random":
            print("These runs were chosen by the scorer's verdict, so TPR and TNR measured on them are biased. "
                  "Use --strategy random for labels that calibrate will read.", file=sys.stderr)
        return 0
    p.set_defaults(run=run)


def _serve(srv) -> int:
    print(f"http://localhost:{srv.server_address[1]}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


@command("review")
def _review(sub):
    p = sub.add_parser("review", help="serve the review app over a directory of ATIF files")
    p.add_argument("dir", type=Path)
    p.add_argument("--data", type=Path, default=Path("error_discovery_data"))
    p.add_argument("--port", type=int, default=8765)

    def run(a):
        from .review.server import make_server
        try:
            srv = make_server(_existing_dir(a.dir), a.data, a.port)
        except (atif.AtifError, ValueError, OSError) as exc:
            print(exc, file=sys.stderr)
            return 1
        return _serve(srv)
    p.set_defaults(run=run)


@command("classify-review")
def _classify_review(sub):
    p = sub.add_parser("classify-review", help="blindly label ATIF classification windows on localhost")
    p.add_argument("bundle", type=Path)
    p.add_argument("--port", type=int, default=8766)

    def run(a):
        from .classification import ReviewBundle, make_review_server
        try:
            srv = make_review_server(ReviewBundle(a.bundle), a.port)
        except (ValueError, OSError) as exc:
            print(exc, file=sys.stderr)
            return 1
        return _serve(srv)
    p.set_defaults(run=run)


@command("classify-score")
def _classify_score(sub):
    import json
    p = sub.add_parser("classify-score", help="score human-reviewed classifier predictions by grouped split and cohort")
    p.add_argument("bundle", type=Path)
    p.add_argument("--split", choices=["train","dev","test","all"], default="test")

    def run(a):
        from .classification import ReviewBundle, score_bundle
        try:
            print(json.dumps(score_bundle(ReviewBundle(a.bundle), a.split), indent=2, allow_nan=False))
        except (ValueError, OSError) as exc:
            print(exc, file=sys.stderr)
            return 1
        return 0
    p.set_defaults(run=run)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="atif-evals")
    sub = ap.add_subparsers(required=True)
    for register in COMMANDS.values():
        register(sub)
    a = ap.parse_args(argv)
    return a.run(a)


def entry() -> None:
    sys.exit(main())
