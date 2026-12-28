# Capturing runs as ATIF

Each recipe converts a harness's session to ATIF when the session ends, and
writes it to the project's `atif/` directory. A project opts in by creating
that directory. Projects without it are left alone.

A transcript holds whatever the agent read or printed, including secrets.
Nothing is redacted. The Claude Code and Pi recipes add `atif/.gitignore` so
git ignores the captures. To commit some of them, review them first and edit
that file; the recipes don't overwrite it.

The recipes run the CLI through `uvx`, pinned to a release. Set
`ATIF_EVALS_CMD=atif-evals` to run a local install instead.

## Claude Code

Copy the hook and register it for `SessionEnd`:

```bash
mkdir -p ~/.claude/hooks
cp harnesses/claude-code/atif-capture.sh ~/.claude/hooks/
```

Then merge `harnesses/claude-code/settings.json` into `~/.claude/settings.json`.
The hook reads the session's `transcript_path` and `cwd` from the hook input,
and logs conversion output to `atif/.capture.log`.

For `claude -p` runs that save `--output-format stream-json`, convert the
saved file and pass the prompt, which the stream doesn't record:

```bash
atif-evals convert run.jsonl --from claude-stream --prompt @prompt.txt --out atif
```

## Pi

Copy the extension where Pi discovers it:

```bash
mkdir -p ~/.pi/agent/extensions
cp harnesses/pi/atif-capture.ts ~/.pi/agent/extensions/
```

On `session_shutdown` it converts `ctx.sessionManager.getSessionFile()` in a
detached process, so Pi exits without waiting. Run `/reload` in a running Pi
session to load it.

## Codex

Codex has no session-end hook. Convert its rollout files in a batch:

```bash
for f in ~/.codex/sessions/*/*/*/rollout-*.jsonl; do
  atif-evals convert "$f" --from codex-session --out atif
done
```

## Other agents

Agents instrumented with [OpenInference](https://github.com/Arize-ai/openinference)
export OpenTelemetry spans. Export them as OTLP JSON and convert with
`--from otel`. OpenAI-style chat logs use `--from openai-chat`, and Inspect
eval logs use `--from inspect-log`.
