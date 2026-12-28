"""What generated Inspect tasks import: the replay solver, mode scorers and rendering."""
from __future__ import annotations

import hashlib
import os
import importlib.util
import json
import re
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.models.trajectories import Trajectory
from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ModelOutput, get_model
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState, solver

from . import atif, labels

HEAD = TAIL = 2000


@dataclass
class Verdict:
    failed: bool
    explanation: str = ""
    step_id: int | None = None


def _cut(text: str) -> str:
    if len(text) <= HEAD + TAIL:
        return text
    return f"{text[:HEAD]}\n… [{len(text) - HEAD - TAIL} chars cut] …\n{text[-TAIL:]}"


def render(t: Trajectory) -> str:
    lines = []
    for s in t.steps:
        lines.append(f"[step {s.step_id}] {s.source}: {atif.canonical(s.message)}")
        if s.reasoning_content:
            lines.append(f"  reasoning: {s.reasoning_content}")
        for c in s.tool_calls or []:
            lines.append(f"  tool call {c.tool_call_id} {c.function_name}: {json.dumps(c.arguments, sort_keys=True, ensure_ascii=False, allow_nan=False)}")
        for r in (s.observation.results if s.observation else []):
            lines.append(f"  result {r.source_call_id}: {_cut(atif.canonical(r.content))}")
    return "\n".join(lines)


def _no_symlink_in_rel(root: Path, rel: Path) -> bool:
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return False
    return True


def _resolve_trajectory_path(
    raw,
    base: Path,
    *,
    allowed_root: Path | None = None,
    allowed_paths: frozenset[Path] | None = None,
) -> Path:
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise atif.AtifError("invalid trajectory path in task metadata")
    p = Path(raw)
    if allowed_paths is not None:
        if p.is_symlink():
            raise atif.AtifError("trajectory path must not be a symlink")
        resolved = p.resolve()
        if resolved not in allowed_paths:
            raise atif.AtifError("trajectory path outside allowed trajectory set")
        return resolved
    if p.is_absolute():
        raise atif.AtifError("trajectory path must be relative to the benchmark directory")
    base_resolved = Path(base).resolve()
    root = base_resolved if allowed_root is None else Path(allowed_root).resolve()
    candidate = base_resolved / p
    if candidate.is_symlink():
        raise atif.AtifError("trajectory path must not be a symlink")
    cur = base_resolved
    for part in p.parts:
        cur = cur / part
        if part != ".." and cur.is_symlink():
            raise atif.AtifError("trajectory path must not traverse symlinks")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise atif.AtifError("trajectory path escapes benchmark directory")
    if not _no_symlink_in_rel(root, resolved.relative_to(root)):
        raise atif.AtifError("trajectory path must not traverse symlinks")
    return resolved


def _trajectory(
    state: TaskState,
    base: Path,
    *,
    allowed_root: Path | None = None,
    allowed_paths: frozenset[Path] | None = None,
) -> Trajectory:
    path = _resolve_trajectory_path(
        state.metadata.get("trajectory"),
        base,
        allowed_root=allowed_root,
        allowed_paths=allowed_paths,
    )
    t = atif.load(path)
    atif.require_complete_capture(t)
    digest = state.metadata.get("trajectory_sha256")
    if not digest:
        raise atif.AtifError("trajectory digest missing; rebuild the benchmark")
    if atif.trajectory_digest(t) != digest:
        raise atif.AtifError("trajectory content changed; rebuild the benchmark before scoring")
    return t


@solver
def replay(base: Path, *, allowed_root: Path | None = None, allowed_paths: frozenset[Path] | None = None):
    """Load the recorded trajectory. Never calls the agent's model."""
    async def solve(state, generate):
        t = _trajectory(state, base, allowed_root=allowed_root, allowed_paths=allowed_paths)
        last = next((s.message for s in reversed(t.steps) if s.source == "agent" and s.message), "")
        state.output = ModelOutput.from_content(model="replay", content=atif.canonical(last))
        return state
    return solve


def file_hash(path: Path) -> str:
    return hashlib.sha256(atif.read_regular_bytes(path)).hexdigest()[:16]


def _load_check(path: Path):
    spec = importlib.util.spec_from_file_location(f"atif_check_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check


REASK = "Answer PASS or FAIL alone on one line."


_FAIL_WORDS = frozenset({"FAIL", "FAILS", "FAILED"})
_PASS_WORDS = frozenset({"PASS", "PASSES", "PASSED"})


def _verdict_from_judge(text: str) -> Verdict:
    last = next((l for l in reversed(text.splitlines()) if l.strip()), "")
    words = re.findall(r"[A-Z]+", last.upper())
    # The line must open with the verdict and name only one, so "PASS or FAIL: FAIL" is asked again.
    if words and words[0] in _FAIL_WORDS and not _PASS_WORDS.intersection(words):
        return Verdict(True, text)
    if words and words[0] in _PASS_WORDS and not _FAIL_WORDS.intersection(words):
        return Verdict(False, text)
    raise ValueError(f"judge answered neither PASS nor FAIL: {last[:80]!r}")


_PROMPT_VAR = re.compile(r"\{(mode|description|final_message|trajectory)\}")


def fill_prompt(template: str, mode: str, description: str, t) -> str:
    """Fill a judge prompt in one pass. Only placeholders the template uses are computed:
    {trajectory} renders the whole run, {final_message} is just the agent's last message."""
    from . import toolcalls
    cache: dict[str, str] = {"mode": mode, "description": description}

    def repl(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in cache:
            cache[key] = toolcalls.final_message(t) if key == "final_message" else render(t)
        return cache[key]

    return _PROMPT_VAR.sub(repl, template)


def mode_scorer(
    mode: str,
    description: str,
    base: Path,
    *,
    allowed_root: Path | None = None,
    allowed_paths: frozenset[Path] | None = None,
):
    labels.validate_mode_name(mode)
    check_file, prompt_file = base / "checks" / f"{mode}.py", base / "prompts" / f"{mode}.md"
    kind, impl_file = ("check", check_file) if check_file.exists() else ("judge", prompt_file)

    @scorer(metrics=[mean()], name=mode)
    def _scorer():
        if kind == "check":
            if (base / "checks").is_symlink():
                raise atif.AtifError(f"{base / 'checks'}: checks directory must not be a symlink")
            digest = file_hash(check_file)
            check = _load_check(check_file)
            template = None
        else:
            if (base / "prompts").is_symlink():
                raise atif.AtifError(f"{base / 'prompts'}: prompts directory must not be a symlink")
            raw_prompt = atif.read_regular_bytes(prompt_file)
            digest = hashlib.sha256(raw_prompt).hexdigest()[:16]
            template = raw_prompt.decode("utf-8")
            check = None
        # A judge reads the description, so calibration must notice when it changes.
        extra = {} if check else {"description_hash": hashlib.sha256(description.encode("utf-8")).hexdigest()[:16]}

        async def score(state: TaskState, target: Target) -> Score:
            t = _trajectory(state, base, allowed_root=allowed_root, allowed_paths=allowed_paths)
            if check:
                v = check(t)
            else:
                prompt = fill_prompt(template, mode, description, t)
                grader = get_model(role="grader")
                out = await grader.generate(prompt)
                try:
                    v = _verdict_from_judge(out.completion)
                except ValueError:
                    # Judges sometimes stop before the verdict line; ask once for it.
                    again = await grader.generate([ChatMessageUser(content=prompt),
                                                   ChatMessageAssistant(content=out.completion),
                                                   ChatMessageUser(content=REASK)])
                    v = _verdict_from_judge(again.completion)
                    v = Verdict(v.failed, f"{out.completion}\n{again.completion}")
            labeled = atif.loads_strict_json(target.text or "{}").get(mode) if target.text else None
            return Score(value=1 if v.failed else 0, explanation=v.explanation,
                         metadata={"mode": mode, "kind": kind, "hash": digest, "label": labeled,
                                   "step_id": v.step_id, "split": state.metadata.get("split"), **extra})
        return score
    return _scorer()


def _samples(base: Path, split: str, trajectories: str | None) -> list[Sample]:
    if trajectories:
        src = Path(trajectories)
        if not src.is_absolute():
            # inspect eval runs the task from its own folder; PWD still names the caller's
            src = Path(os.environ.get("PWD", ".")) / src
        if src.is_dir():
            captures = atif.load_dir(src).items()
        else:
            t = atif.load(src)
            captures = [(atif.traj_id(t, src), (src, t))]
        out = []
        for tid, (f, t) in captures:
            atif.require_complete_capture(t)
            harbor = (t.extra or {}).get("harbor") or {}
            agent = harbor.get("agent") or (f"{t.agent.name}/{t.agent.model_name}" if t.agent.model_name else t.agent.name)
            out.append(Sample(id=tid, input=atif.first_user_text(t) or "", target="",
                              metadata={"trajectory": str(f.resolve()), "trajectory_sha256": atif.trajectory_digest(t), "task_id": atif.task_id(t, f), "split": "unlabeled",
                                        "agent": agent, "reward": harbor.get("reward")}))
        return out
    raw_ds = atif.read_regular_bytes(base / "dataset.jsonl").decode("utf-8")
    rows = [atif.loads_strict_json(l) for l in atif.jsonl_lines(raw_ds) if l.strip()]
    if any(not r["metadata"].get("trajectory_sha256") for r in rows):
        raise atif.AtifError("trajectory digest missing; rebuild the benchmark")
    if len({r["id"] for r in rows}) != len(rows):
        raise atif.AtifError("duplicate trajectory id in generated dataset; rebuild the benchmark")
    dataset_root = base.resolve().parent
    for r in rows:
        _resolve_trajectory_path(r["metadata"].get("trajectory"), base, allowed_root=dataset_root)
    return [Sample(id=r["id"], input=r["input"] or "(no user message)", target=r["target"], metadata=r["metadata"])
            for r in rows if split == "all" or r["metadata"]["split"] == split]


def make_task(base: Path, split: str = "dev", trajectories: str | None = None) -> Task:
    base = Path(base)
    modes = atif.loads_strict_json(atif.read_regular_bytes(base / "modes.json"))["modes"]
    names = [m["name"] for m in modes]
    for name in names:
        labels.validate_mode_name(name)
    if len(set(names)) != len(names):
        raise ValueError("duplicate mode name")
    samples = _samples(base, split, trajectories)
    if trajectories is not None:
        allowed_root = None
        allowed_paths = frozenset(Path(s.metadata["trajectory"]).resolve() for s in samples)
    else:
        allowed_root = base.resolve().parent
        allowed_paths = None
    scorers = [mode_scorer(m["name"], m["description"], base, allowed_root=allowed_root, allowed_paths=allowed_paths)
               for m in modes
               if (base / "checks" / f"{m['name']}.py").exists() or (base / "prompts" / f"{m['name']}.md").exists()]
    return Task(dataset=MemoryDataset(samples),
                solver=replay(base, allowed_root=allowed_root, allowed_paths=allowed_paths),
                scorer=scorers)
