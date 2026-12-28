"""Zero-dependency, SHA-256 CSP-hardened single-file HTML Eval Card for Inspect logs."""
from __future__ import annotations

import base64
import hashlib
import html
import os
import secrets
import stat
import sys
from pathlib import Path

from . import __version__, atif
from .breakdown import breakdown, coverage, lift, reliability_by_group
from .compare import compare_logs
from .diagnostics import phase_transitions

_CSS = """
:root { --bg: #0b1020; --card: #121a2f; --line: #233052; --fg: #e7edf8; --muted: #93a4c4;
        --ok: #38d39f; --warn: #f6c453; --bad: #ff6b7a; --accent: #6ea8fe; }
* { box-sizing: border-box; }
body { margin: 0; padding: 28px 20px 56px; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
       background: var(--bg); color: var(--fg); line-height: 1.5; }
main { max-width: 1120px; margin: 0 auto; }
h1 { font-size: 1.65rem; margin: 0 0 6px; letter-spacing: -0.02em; }
h2 { font-size: 1.1rem; margin: 28px 0 10px; color: var(--accent); border-bottom: 1px solid var(--line); padding-bottom: 6px; }
p.sub { margin: 0 0 22px; color: var(--muted); font-size: 0.92rem; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 22px; }
.kpi { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }
.kpi .lbl { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
.kpi .val { font-size: 1.55rem; font-weight: 700; margin-top: 4px; }
.kpi .sub { font-size: 0.8rem; color: var(--muted); margin-top: 2px; }
table { width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--line);
        border-radius: 10px; overflow: hidden; font-size: 0.88rem; }
th, td { padding: 9px 12px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }
th { background: #16203b; color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }
tr:last-child td { border-bottom: none; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }
.ok { background: rgba(56,211,159,0.14); color: var(--ok); }
.warn { background: rgba(246,196,83,0.16); color: var(--warn); }
.bad { background: rgba(255,107,122,0.16); color: var(--bad); }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; }
footer { margin-top: 32px; padding-top: 14px; border-top: 1px solid var(--line); color: var(--muted); font-size: 0.8rem; }
""".strip()


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def render_eval_card_html(
    log_path: Path | str,
    *,
    calibration: Path | None = None,
    by: str = "agent",
    compare_log: Path | str | None = None,
    group_a: str | None = None,
    group_b: str | None = None,
    eval_dir: Path | None = None,
    include_transitions: bool = True,
) -> str:
    """Render a self-contained, CSP-hardened HTML diagnostic Eval Card from an Inspect log."""
    if eval_dir is not None and Path(eval_dir).is_symlink():
        raise atif.AtifError(f"{eval_dir}: eval_dir must not be a symlink")
    log = atif.read_local_eval_log(log_path)
    rows = breakdown(log_path, calibration=calibration, by=by, _log=log)
    cov_rows = coverage(log_path, by=by, _log=log)
    lift_rows = lift(log_path, by=by, _log=log)
    rel_map = reliability_by_group(log_path, by=by, _log=log)
    cmp_doc: dict | None = None
    if compare_log is not None or (group_a and group_b):
        cmp_doc = compare_logs(
            Path(log_path),
            Path(compare_log) if compare_log is not None else None,
            group_a=group_a,
            group_b=group_b,
            by=by,
            _log_a=log,
        )

    trans_rep: dict | None = None
    if include_transitions:
        try:
            trans_rep = phase_transitions(log_path, eval_dir=eval_dir, _log=log)
        except FileNotFoundError:
            trans_rep = None
        except atif.AtifError as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                trans_rep = None
            else:
                raise

    total_runs = sum(r["total"] for r in cov_rows) or max((r["n"] for r in rows), default=0)
    total_failed = sum(r["failed"] for r in cov_rows)
    total_explained = sum(r["explained"] for r in cov_rows)
    total_unexp = sum(r["unexplained"] for r in cov_rows)
    cov_pct = f"{(total_explained / total_failed) * 100:.1f}%" if total_failed else "n/a"
    calibrated_n = sum(1 for r in rows if r.get("corrected") is not None)

    style_hash = base64.b64encode(hashlib.sha256(_CSS.encode("utf-8")).digest()).decode("ascii")
    csp = f"default-src 'none'; style-src 'sha256-{style_hash}'; base-uri 'none'; form-action 'none';"

    parts: list[str] = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f'<meta http-equiv="Content-Security-Policy" content="{csp}">',
        f"<title>ATIF Eval Card · {_esc(Path(log_path).name)}</title>",
        f"<style>{_CSS}</style></head><body><main>",
        "<h1>ATIF Eval Card</h1>",
        f'<p class="sub">Log: <span class="mono">{_esc(Path(log_path).name)}</span> · '
        f'Grouped by <span class="mono">{_esc(by)}</span> · atif-evals v{_esc(__version__)}</p>',
        '<section class="kpis">',
        f'<div class="kpi"><div class="lbl">Evaluated Runs</div><div class="val">{total_runs}</div>'
        f'<div class="sub">{len({r["group"] for r in rows})} group(s)</div></div>',
        f'<div class="kpi"><div class="lbl">Failure-Mode Coverage</div><div class="val">{_esc(cov_pct)}</div>'
        f'<div class="sub">{total_explained}/{total_failed} verifier failures explained</div></div>',
        f'<div class="kpi"><div class="lbl">Unexplained Failures</div><div class="val">{total_unexp}</div>'
        f'<div class="sub">open-coding queue (suggest --unexplained)</div></div>',
        f'<div class="kpi"><div class="lbl">Calibrated Rows</div><div class="val">{calibrated_n}</div>'
        f'<div class="sub">dual-uncertainty Rogan-Gladen 95% CIs</div></div>',
        "</section>",
    ]

    # 1. Breakdown table
    parts.append("<h2>Failure-Mode Breakdown (Observed &amp; Dual-Uncertainty Corrected)</h2>")
    parts.append(
        "<table><thead><tr><th>Group</th><th>Mode</th><th class=\"num\">n</th>"
        "<th class=\"num\">Observed</th><th class=\"num\">95% CI</th>"
        "<th class=\"num\">Corrected</th><th class=\"num\">Corr 95% CI</th><th>Note</th></tr></thead><tbody>"
    )
    for r in rows:
        lo, hi = r["ci"]
        corr = "—" if r["corrected"] is None else f"{r['corrected']:.3f}"
        cci = "—" if r.get("corrected_ci") is None else f"{r['corrected_ci'][0]:.2f}–{r['corrected_ci'][1]:.2f}"
        parts.append(
            f"<tr><td>{_esc(r['group'])}</td><td class=\"mono\">{_esc(r['mode'])}</td>"
            f"<td class=\"num\">{r['n']}</td><td class=\"num\">{r['rate']:.3f}</td>"
            f"<td class=\"num\">{lo:.2f}–{hi:.2f}</td><td class=\"num\">{_esc(corr)}</td>"
            f"<td class=\"num\">{_esc(cci)}</td><td>{_esc(r.get('note', ''))}</td></tr>"
        )
    parts.append("</tbody></table>")

    # 2. Multi-trial reliability (pass@k / pass^k)
    if rel_map:
        parts.append("<h2>Multi-Trial Reliability (pass@k &amp; pass^k)</h2>")
        parts.append(
            "<table><thead><tr><th>Group</th><th class=\"num\">Tasks</th><th class=\"num\">Runs</th>"
            "<th class=\"num\">Pooled Pass</th><th class=\"num\">Always / Flaky / Fail</th>"
            "<th>pass@k &amp; pass^k</th></tr></thead><tbody>"
        )
        for grp, rel in rel_map.items():
            lo, hi = rel["pooled_pass_ci"]
            c = rel["consistency"]
            k_bits = [
                f"pass@{k}={rel['pass_at_k'][k]['rate']:.2f} / pass^{k}={rel['pass_pow_k'][k]['rate']:.2f}"
                for k in sorted(rel["pass_at_k"], key=int)
            ]
            parts.append(
                f"<tr><td>{_esc(grp)}</td><td class=\"num\">{rel['tasks']}</td><td class=\"num\">{rel['runs']}</td>"
                f"<td class=\"num\">{rel['pooled_pass_rate']:.3f} ({lo:.2f}–{hi:.2f})</td>"
                f"<td class=\"num\">{c['always_pass']} / {c['flaky']} / {c['always_fail']}</td>"
                f"<td class=\"mono\">{_esc(' · '.join(k_bits) or '—')}</td></tr>"
            )
        parts.append("</tbody></table>")

    # 3. Failure-Mode Coverage
    if cov_rows:
        parts.append("<h2>Failure-Mode Coverage &amp; Unexplained Verifier Failures</h2>")
        parts.append(
            "<table><thead><tr><th>Group</th><th class=\"num\">Runs</th><th class=\"num\">Failed</th>"
            "<th class=\"num\">Explained</th><th class=\"num\">Unexplained</th><th class=\"num\">Coverage</th>"
            "<th>Unexplained Sample IDs</th></tr></thead><tbody>"
        )
        for c in cov_rows:
            cp = "n/a" if c["coverage"] is None else f"{c['coverage']*100:.1f}%"
            ids_txt = ", ".join(c["unexplained_ids"][:8]) + (" …" if len(c["unexplained_ids"]) > 8 else "")
            parts.append(
                f"<tr><td>{_esc(c['group'])}</td><td class=\"num\">{c['total']}</td><td class=\"num\">{c['failed']}</td>"
                f"<td class=\"num\">{c['explained']}</td><td class=\"num\">{c['unexplained']}</td>"
                f"<td class=\"num\">{_esc(cp)}</td><td class=\"mono\">{_esc(ids_txt or '—')}</td></tr>"
            )
        parts.append("</tbody></table>")

    # 4. Conditional Lift
    if lift_rows:
        parts.append("<h2>Conditional Lift (Which Modes Actually Predict Verifier Failure)</h2>")
        parts.append(
            "<table><thead><tr><th>Group</th><th>Mode</th><th class=\"num\">Flagged</th>"
            "<th class=\"num\">P(Fail | Mode)</th><th class=\"num\">P(Fail | Clean)</th>"
            "<th class=\"num\">Lift</th><th class=\"num\">Diff</th><th>Signal</th></tr></thead><tbody>"
        )
        for lr in lift_rows:
            pf = "—" if lr["p_fail_given_mode"] is None else f"{lr['p_fail_given_mode']:.3f}"
            pc = "—" if lr["p_fail_given_clean"] is None else f"{lr['p_fail_given_clean']:.3f}"
            lv = "—" if lr["lift"] is None else f"{lr['lift']:.2f}x"
            rd = "—" if lr["risk_diff"] is None else f"{lr['risk_diff']:+.3f}"
            cls = "ok" if lr["signal"] == "high-leverage" else "warn"
            parts.append(
                f"<tr><td>{_esc(lr['group'])}</td><td class=\"mono\">{_esc(lr['mode'])}</td>"
                f"<td class=\"num\">{lr['n_flagged']}</td><td class=\"num\">{_esc(pf)}</td>"
                f"<td class=\"num\">{_esc(pc)}</td><td class=\"num\">{_esc(lv)}</td>"
                f"<td class=\"num\">{_esc(rd)}</td><td><span class=\"pill {cls}\">{_esc(lr['signal'])}</span></td></tr>"
            )
        parts.append("</tbody></table>")

    # 5. Task-Paired A/B Comparison (Holm-Bonferroni adjusted)
    if cmp_doc and cmp_doc.get("modes"):
        la, lb = cmp_doc["a"], cmp_doc["b"]
        parts.append(f"<h2>Task-Paired A/B Comparison ({_esc(la)} vs. {_esc(lb)})</h2>")
        parts.append(
            "<table><thead><tr><th>Mode</th><th class=\"num\">Shared Tasks</th>"
            f"<th class=\"num\">{_esc(la)}</th><th class=\"num\">{_esc(lb)}</th>"
            "<th class=\"num\">Delta</th><th class=\"num\">Paired 95% CI</th>"
            "<th class=\"num\">W / T / L (B)</th><th class=\"num\">p_adj (Holm)</th></tr></thead><tbody>"
        )
        for r in cmp_doc["modes"]:
            if r["shared_tasks"] == 0:
                continue
            lo, hi = r["delta_ci"]
            parts.append(
                f"<tr><td class=\"mono\">{_esc(r['mode'])}</td><td class=\"num\">{r['shared_tasks']}</td>"
                f"<td class=\"num\">{r['mean_a']:.3f}</td><td class=\"num\">{r['mean_b']:.3f}</td>"
                f"<td class=\"num\">{r['delta']:+.3f}</td><td class=\"num\">{lo:+.2f}..{hi:+.2f}</td>"
                f"<td class=\"num\">{r['wins_b']} / {r['ties']} / {r['wins_a']}</td>"
                f"<td class=\"num\">{r['p_adjusted']:.4f}</td></tr>"
            )
        parts.append("</tbody></table>")

    # 6. Agent Phase Transitions
    if trans_rep and trans_rep["transitions"]:
        parts.append(
            f"<h2>Agent Phase Transitions (Passed n={trans_rep['runs_passed']} vs. Failed n={trans_rep['runs_failed']})</h2>"
        )
        parts.append(
            "<table><thead><tr><th>Transition</th><th class=\"num\">Pass Rate</th>"
            "<th class=\"num\">Fail Rate</th><th class=\"num\">Fail − Pass</th></tr></thead><tbody>"
        )
        for tr in trans_rep["transitions"][:16]:
            pr = "—" if tr["pass_rate"] is None else f"{tr['pass_rate']:.3f}"
            fr = "—" if tr["fail_rate"] is None else f"{tr['fail_rate']:.3f}"
            dv = "—" if tr["fail_minus_pass"] is None else f"{tr['fail_minus_pass']:+.3f}"
            parts.append(
                f"<tr><td class=\"mono\">{_esc(tr['from'])} → {_esc(tr['to'])}</td>"
                f"<td class=\"num\">{_esc(pr)}</td><td class=\"num\">{_esc(fr)}</td>"
                f"<td class=\"num\">{_esc(dv)}</td></tr>"
            )
        parts.append("</tbody></table>")

    parts.append(
        f"<footer>Generated offline by atif-evals v{_esc(__version__)} · zero scripts · SHA-256 CSP locked.</footer>"
        "</main></body></html>\n"
    )
    return "\n".join(parts)


def _step_mkdir_nofollow(cur_fd: int, part: str, label: Path) -> int:
    """Open child directory `part` under `cur_fd` without following symlinks, creating it if missing."""
    try:
        st = os.lstat(part, dir_fd=cur_fd)
        if stat.S_ISLNK(st.st_mode):
            raise atif.AtifError(f"{label}: refusing to traverse symlink directory")
    except FileNotFoundError:
        try:
            os.mkdir(part, dir_fd=cur_fd)
        except FileExistsError:
            pass
        except OSError as exc:
            raise atif.AtifError(f"{label}: {exc}") from exc
    except OSError as exc:
        raise atif.AtifError(f"{label}: {exc}") from exc
    return atif.open_dir_nofollow(part, dir_fd=cur_fd)


def _open_parent_dir_nofollow(parent: Path) -> int:
    """Create missing parent directories without following symlinks and return open dir_fd."""
    parent = Path(parent)
    if str(parent) == "":
        parent = Path(".")

    if ".." not in parent.parts:
        if parent.is_absolute():
            anchor = Path(parent.anchor)
            cur_fd = atif.open_dir_nofollow(anchor)
            cur = anchor
            parts = list(parent.parts[1:])
        else:
            cur_fd = atif.open_dir_nofollow(Path("."))
            cur = Path(".")
            parts = list(parent.parts)
        try:
            for idx, part in enumerate(parts):
                if part in ("", "."):
                    continue
                if (
                    idx == 0
                    and parent.is_absolute()
                    and sys.platform == "darwin"
                    and cur == Path("/")
                    and part in ("tmp", "var", "etc")
                ):
                    try:
                        if os.readlink(part, dir_fd=cur_fd) == f"private/{part}":
                            priv_fd = atif.open_dir_nofollow("private", dir_fd=cur_fd)
                            os.close(cur_fd)
                            cur_fd = priv_fd
                            cur = Path("/private")
                    except OSError:
                        pass
                nxt_fd = _step_mkdir_nofollow(cur_fd, part, cur / part)
                os.close(cur_fd)
                cur_fd = nxt_fd
                cur = cur / part
            return cur_fd
        except BaseException:
            os.close(cur_fd)
            raise

    missing: list[str] = []
    cur = parent
    while True:
        try:
            st = os.lstat(cur)
            if stat.S_ISLNK(st.st_mode):
                raise atif.AtifError(f"{cur}: refusing to traverse symlink directory")
            break
        except FileNotFoundError:
            name = cur.name
            if name in ("", ".", ".."):
                raise atif.AtifError(f"{parent}: invalid parent directory")
            missing.append(name)
            nxt = cur.parent
            if nxt == cur:
                raise atif.AtifError(f"{parent}: parent directory does not exist")
            cur = nxt
        except OSError as exc:
            raise atif.AtifError(f"{cur}: {exc}") from exc

    cur_fd = atif.open_dir_nofollow(cur)
    try:
        for part in reversed(missing):
            nxt_fd = _step_mkdir_nofollow(cur_fd, part, cur / part)
            os.close(cur_fd)
            cur_fd = nxt_fd
            cur = cur / part
        return cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def write_eval_card(out_path: Path, html_text: str) -> Path:
    """Atomically write an HTML Eval Card without following symlinks."""
    out_path = Path(out_path)
    fname = out_path.name
    if fname in ("", ".", ".."):
        raise atif.AtifError(f"{out_path}: output path must name a regular file")
    if not hasattr(os, "O_NOFOLLOW"):
        raise atif.AtifError("secure local file output requires POSIX O_NOFOLLOW")

    dir_fd = _open_parent_dir_nofollow(out_path.parent)
    fd: int | None = None
    tmp_name: str | None = None
    try:
        try:
            st = os.lstat(fname, dir_fd=dir_fd)
            if stat.S_ISLNK(st.st_mode):
                raise atif.AtifError(f"{out_path}: refusing to write through symlink")
            if stat.S_ISDIR(st.st_mode):
                raise atif.AtifError(f"{out_path}: refusing to overwrite directory")
            if not stat.S_ISREG(st.st_mode):
                raise atif.AtifError(f"{out_path}: refusing to overwrite non-regular file")
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise atif.AtifError(f"{out_path}: {exc}") from exc

        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        for _ in range(16):
            candidate = f".tmp-{secrets.token_hex(8)}"
            try:
                fd = os.open(candidate, flags, 0o644, dir_fd=dir_fd)
                tmp_name = candidate
                break
            except FileExistsError:
                continue
            except OSError as exc:
                raise atif.AtifError(f"{out_path}: {exc}") from exc
        if fd is None or tmp_name is None:
            raise atif.AtifError(f"{out_path}: unable to allocate temporary output file")

        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = None
            fh.write(html_text)
            fh.flush()
            os.fsync(fh.fileno())

        try:
            st = os.lstat(fname, dir_fd=dir_fd)
            if stat.S_ISLNK(st.st_mode):
                raise atif.AtifError(f"{out_path}: refusing to replace symlink")
            if stat.S_ISDIR(st.st_mode):
                raise atif.AtifError(f"{out_path}: refusing to replace directory")
            if not stat.S_ISREG(st.st_mode):
                raise atif.AtifError(f"{out_path}: refusing to replace non-regular file")
        except FileNotFoundError:
            pass

        os.replace(tmp_name, fname, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = None
    except OSError as exc:
        raise atif.AtifError(f"{out_path}: {exc}") from exc
    finally:
        if fd is not None:
            os.close(fd)
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        os.close(dir_fd)
    return out_path
