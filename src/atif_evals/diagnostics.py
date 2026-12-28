"""Criteria-drift measurement, FP/FN error triage, and zero-LLM agent phase transition analysis."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import os
from pathlib import Path
import random
import re

from . import atif, labels, runtime, stats, toolcalls
from .breakdown import _finite_reward
from .quick import _anchor, _load_contained, _read_json_if_exists, _resolve_sample_path
from .review.security import open_private_dir, write_private_json

PLAN_CHECK_RE = re.compile(
    r"(?:^|[;&|(\s/])(?:formal-plan\s+(?:check|transpile)\b|"
    r"(?:python3?\s+(?:-[A-Za-z]+\s+)*\S*/?)?(?:check_lean_plan|check_tla_plan)\.py\b|"
    r"(?:python3?\s+(?:-[A-Za-z]+\s+)*\S*/?)?plan_certifier\.py\s+audit\b)"
)
TEST_CMD_RE = re.compile(
    r"\b(?:pytest|unittest|npm\s+test|cargo\s+test|go\s+test|vitest|jest|make\s+test|rspec|mypy|ruff|eslint|tsc)\b"
)


def errors_triage(
    log_path: Path | str,
    *,
    split: str = "dev",
    mode: str | None = None,
) -> list[dict]:
    """List every scorer FP and FN against human labels for fast judge-bug vs. criteria-drift triage."""
    log = atif.read_local_eval_log(log_path)
    out: list[dict] = []
    for s in log.samples or []:
        md = s.metadata or {}
        for m, sc in (s.scores or {}).items():
            if mode is not None and m != mode:
                continue
            smd = sc.metadata or {}
            if split != "all" and smd.get("split") != split:
                continue
            lbl = smd.get("label")
            flagged = sc.value == 1
            if lbl == "pass" and flagged:
                kind = "FP"
            elif lbl == "fail" and not flagged:
                kind = "FN"
            else:
                continue
            out.append(
                {
                    "sample_id": str(s.id),
                    "mode": m,
                    "kind": kind,
                    "human_label": lbl,
                    "scorer_verdict": "fail" if flagged else "pass",
                    "step_id": smd.get("step_id"),
                    "explanation": (sc.explanation or "").strip(),
                    "trajectory": md.get("trajectory"),
                }
            )
    out.sort(key=lambda x: (x["mode"], x["kind"], x["sample_id"]))
    return out


def format_errors(rows: list[dict]) -> str:
    if not rows:
        return "No FP/FN disagreements found on this split."
    lines = [f"{'kind':<4} {'mode':<28} {'sample_id':<30} {'step':>5}  explanation"]
    for r in rows:
        st = "-" if r["step_id"] is None else str(r["step_id"])
        exp = " ".join(r["explanation"].split())[:72]
        lines.append(f"{r['kind']:<4} {r['mode']:<28} {r['sample_id'][:30]:<30} {st:>5}  {exp}")
    return "\n".join(lines)


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> dict:
    """Compute observed agreement, flip rate, and Cohen's kappa over paired binary labels."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreement": None, "flip_rate": None, "kappa": None, "yy": 0, "yn": 0, "ny": 0, "nn": 0}
    yy = sum(1 for a, b in pairs if a and b)
    yn = sum(1 for a, b in pairs if a and not b)
    ny = sum(1 for a, b in pairs if not a and b)
    nn = sum(1 for a, b in pairs if not a and not b)
    po = (yy + nn) / n
    kappa = stats.cohens_kappa(yy, yn, nn, ny)
    return {
        "n": n,
        "agreement": po,
        "flip_rate": (yn + ny) / n,
        "kappa": kappa,
        "yy": yy,
        "yn": yn,
        "ny": ny,
        "nn": nn,
    }


def _mode_quotes(ls: labels.LabelSet, placed: list[labels.Annotation]) -> dict[tuple[str, str], str]:
    by_id = {a.id: a for a in placed}
    out: dict[tuple[str, str], str] = {}
    for p in ls.patterns:
        for aid in p.annotation_ids:
            ann = by_id.get(aid)
            if ann is not None:
                out.setdefault((p.name, ann.trajectory_id), ann.quote)
    return out


def criteria_drift(
    traj_dir: Path | str,
    labels_a: Path | str,
    labels_b: Path | str,
) -> list[dict]:
    """Measure inter-annotator agreement or blind re-audit criteria drift between two label directories."""
    trajs = atif.load_dir(Path(traj_dir))
    ls_a = labels.load_labels(Path(labels_a))
    ls_b = labels.load_labels(Path(labels_b))
    pa, _ = labels.resolve(ls_a, trajs)
    pb, _ = labels.resolve(ls_b, trajs)
    mat_a = labels.label_matrix(ls_a, pa, trajs)
    mat_b = labels.label_matrix(ls_b, pb, trajs)

    quotes_a = _mode_quotes(ls_a, pa)
    quotes_b = _mode_quotes(ls_b, pb)
    modes = sorted({p.name for p in ls_a.patterns} & {p.name for p in ls_b.patterns})

    rows: list[dict] = []
    for mode in modes:
        pairs: list[tuple[bool, bool]] = []
        disagreements: list[dict] = []
        for tid in sorted(trajs):
            va = mat_a.get(tid, {}).get(mode)
            vb = mat_b.get(tid, {}).get(mode)
            if va is None or vb is None:
                continue
            pairs.append((bool(va), bool(vb)))
            if bool(va) != bool(vb):
                disagreements.append(
                    {
                        "trajectory_id": tid,
                        "label_a": "fail" if va else "pass",
                        "label_b": "fail" if vb else "pass",
                        "quote_a": quotes_a.get((mode, tid), ""),
                        "quote_b": quotes_b.get((mode, tid), ""),
                    }
                )
        kappa_stats = cohen_kappa(pairs)
        rows.append({"mode": mode, **kappa_stats, "disagreements": disagreements})
    return rows


def format_drift(rows: list[dict]) -> str:
    if not rows:
        return "No overlapping modes or jointly checked trajectories found."
    lines = [f"{'mode':<32} {'n':>4} {'agree':>6} {'flip':>6} {'kappa':>7} {'yy/yn/ny/nn':>15}  status"]
    for r in rows:
        k = r["kappa"]
        ag = "  n/a" if r["agreement"] is None else f"{r['agreement']:6.3f}"
        fl = "  n/a" if r["flip_rate"] is None else f"{r['flip_rate']:6.3f}"
        ks = "   n/a" if k is None else f"{k:7.3f}"
        if r["n"] == 0:
            status = "insufficient"
        elif k is None:
            status = "degenerate"
        elif k >= 0.8:
            status = "stable"
        elif k >= 0.6:
            status = "moderate drift"
        else:
            status = "HIGH DRIFT — clarify rubric"
        cnts = f"{r['yy']}/{r['yn']}/{r['ny']}/{r['nn']}"
        lines.append(f"{r['mode']:<32} {r['n']:>4} {ag} {fl} {ks} {cnts:>15}  {status}")
    return "\n".join(lines)


def queue_blind_reaudit(
    traj_dir: Path | str,
    data_dir: Path | str,
    *,
    fraction: float = 0.15,
    min_per_mode: int = 2,
    seed: str = "drift",
) -> list[dict]:
    """Queue a blind re-audit slice of already-checked traces (hiding prior labels) to detect criteria drift."""
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(float(fraction)) or not (0.0 < float(fraction) <= 1.0):
        raise ValueError("fraction must be in (0, 1]")
    if isinstance(min_per_mode, bool) or not isinstance(min_per_mode, int) or min_per_mode < 0:
        raise ValueError("min_per_mode must be a non-negative integer")
    trajs = atif.load_dir(Path(traj_dir))
    ls = labels.load_labels(Path(data_dir))
    placed, _ = labels.resolve(ls, trajs)
    matrix = labels.label_matrix(ls, placed, trajs)
    rng = random.Random(seed)
    dir_fd = open_private_dir(Path(data_dir))
    try:
        queued: list[dict] = []
        for p in sorted(ls.patterns, key=lambda x: x.name):
            checked = sorted(tid for tid, m in matrix.items() if m.get(p.name) is not None and tid in trajs)
            if not checked:
                continue
            k = min(len(checked), max(min_per_mode, int(round(len(checked) * fraction))))
            for tid in sorted(rng.sample(checked, k)):
                _, t = trajs[tid]
                anchor = _anchor(t, None)
                if anchor is None:
                    continue
                step_id, field, quote = anchor
                queued.append(
                    {
                        "id": f"blind-reaudit-{p.name}-{tid}",
                        "trajectory_id": tid,
                        "mode": p.name,
                        "verdict": "blind",
                        "explanation": "Blind criteria-drift re-audit (prior label hidden).",
                        "step_id": step_id,
                        "field": field,
                        "quote": quote,
                        "status": "pending",
                    }
                )
        cur = {s["id"]: s for s in _read_json_if_exists("suggestions.json", dir_fd, [])}
        queued = [q for q in queued if cur.get(q["id"], {}).get("status") != "labeled"]
        cur.update({q["id"]: q for q in queued})
        write_private_json(Path("suggestions.json"), list(cur.values()), dir_fd=dir_fd)
        old = _read_json_if_exists("samples.json", dir_fd, [])
        write_private_json(Path("samples.json"), sorted(set(old) | {q["trajectory_id"] for q in queued}), dir_fd=dir_fd)
        return queued
    finally:
        os.close(dir_fd)


def _classify_phase(call) -> str:
    fn = call.function_name or ""
    if fn in ("formal_plan_check", "formal_plan_transpile") or fn.endswith("__formal_plan_check"):
        return "PLAN_CHECK"
    if fn in toolcalls.EDIT_TOOLS:
        return "EDIT"
    if fn in ("Read", "read_file", "Glob", "Grep", "view_file", "list_dir"):
        return "READ"
    if fn == "mark_task_complete":
        return "DONE"
    args = call.arguments if isinstance(call.arguments, dict) else {}
    cmd = next((str(args[k]) for k in toolcalls.COMMAND_KEYS if isinstance(args.get(k), str) and args[k].strip()), None)
    if cmd:
        if PLAN_CHECK_RE.search(cmd):
            return "PLAN_CHECK"
        if any(
            toolcalls.SHELL_EDIT.search(toolcalls._mask_quotes(part).strip())
            or toolcalls._file_redirect(part)
            or toolcalls._tee_edit(part)
            for part in toolcalls._shell_parts(cmd)
        ):
            return "EDIT"
        if TEST_CMD_RE.search(cmd):
            return "TEST"
        if toolcalls.read_only(cmd):
            return "READ"
        return "OTHER"
    return "OTHER"


def trajectory_phases(t) -> list[str]:
    phases: list[str] = []
    for s in t.steps:
        for c in s.tool_calls or []:
            phases.append(_classify_phase(c))
    if not phases or phases[-1] != "DONE":
        phases.append("DONE")
    return phases


def phase_transitions(log_path: Path | str, *, eval_dir: Path | None = None, _log=None) -> dict:
    """Compute agent phase transition rates split by passed vs. failed runs, plus first-failure steps."""
    log = _log if _log is not None else atif.read_local_eval_log(log_path)
    trans_pass: Counter[tuple[str, str]] = Counter()
    trans_fail: Counter[tuple[str, str]] = Counter()
    runs_pass = runs_fail = 0
    first_fail_steps: dict[str, list[int]] = defaultdict(list)

    for s in log.samples or []:
        md = s.metadata or {}
        for mode, sc in (s.scores or {}).items():
            if sc.value == 1:
                sid = (sc.metadata or {}).get("step_id")
                if isinstance(sid, int) and not isinstance(sid, bool):
                    first_fail_steps[mode].append(sid)
        raw_path = md.get("trajectory")
        if not isinstance(raw_path, str) or not raw_path:
            continue
        root, resolved = _resolve_sample_path(raw_path, eval_dir, None)
        digest = md.get("trajectory_sha256")
        if not isinstance(digest, str) or not digest:
            raise atif.AtifError(f"{resolved}: trajectory digest missing; rebuild before analyzing transitions")
        t = _load_contained(root, resolved)
        if atif.trajectory_digest(t) != digest:
            raise atif.AtifError(f"{resolved}: trajectory content changed; rebuild before analyzing transitions")
        phases = trajectory_phases(t)
        seen_edges = set(zip(phases, phases[1:]))
        reward = _finite_reward(md.get("reward"))
        if reward is not None and reward >= 1.0:
            runs_pass += 1
            for e in seen_edges:
                trans_pass[e] += 1
        elif reward is not None:
            runs_fail += 1
            for e in seen_edges:
                trans_fail[e] += 1

    all_edges = sorted(set(trans_pass) | set(trans_fail))
    edge_rows: list[dict] = []
    for src, dst in all_edges:
        rp = (trans_pass[(src, dst)] / runs_pass) if runs_pass else None
        rf = (trans_fail[(src, dst)] / runs_fail) if runs_fail else None
        div = (rf - rp) if (rf is not None and rp is not None) else None
        edge_rows.append(
            {
                "from": src,
                "to": dst,
                "pass_count": trans_pass[(src, dst)],
                "fail_count": trans_fail[(src, dst)],
                "pass_rate": rp,
                "fail_rate": rf,
                "fail_minus_pass": div,
            }
        )
    edge_rows.sort(key=lambda r: -(abs(r["fail_minus_pass"]) if r["fail_minus_pass"] is not None else r["fail_count"]))

    first_fail_summary: dict[str, dict] = {}
    for mode, steps in sorted(first_fail_steps.items()):
        steps_s = sorted(steps)
        mid = len(steps_s) // 2
        median: int | float = steps_s[mid] if len(steps_s) % 2 == 1 else (steps_s[mid - 1] + steps_s[mid]) / 2.0
        modal = Counter(steps_s).most_common(1)[0][0]
        first_fail_summary[mode] = {"n": len(steps_s), "median_step": median, "modal_step": modal, "min_step": steps_s[0]}

    return {
        "runs_passed": runs_pass,
        "runs_failed": runs_fail,
        "transitions": edge_rows,
        "first_failure_steps": first_fail_summary,
    }


def format_transitions(report: dict) -> str:
    lines = [
        f"Phase transitions (passed n={report['runs_passed']}, failed n={report['runs_failed']}):",
        f"{'transition':<28} {'pass':>8} {'fail':>8} {'fail-pass':>10}",
    ]
    fmt_r = lambda x: "     n/a" if x is None else f"{x:8.3f}"
    fmt_d = lambda x: "       n/a" if x is None else f"{x:+10.3f}"
    for r in report["transitions"]:
        edge = f"{r['from']} -> {r['to']}"
        lines.append(f"{edge:<28} {fmt_r(r['pass_rate'])} {fmt_r(r['fail_rate'])} {fmt_d(r['fail_minus_pass'])}")
    if report["first_failure_steps"]:
        lines.append("")
        lines.append("First-failure step attribution:")
        for mode, info in report["first_failure_steps"].items():
            lines.append(
                f"  {mode:<30} n={info['n']:<4} modal=step {info['modal_step']}  median=step {info['median_step']}  earliest=step {info['min_step']}"
            )
    return "\n".join(lines)
