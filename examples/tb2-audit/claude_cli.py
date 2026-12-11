"""An Inspect model provider that grades through the `claude` CLI, so a judge can run on a Claude
subscription instead of an API key: --model-role grader=claude-cli/opus

Each call runs `claude -p` with no tools, no MCP servers, no settings, no session saved, and a
one-line system prompt. CLAUDE_CLI_CONCURRENCY (default 4) caps parallel calls.
"""
from __future__ import annotations

import asyncio
import json
import os

from inspect_ai.model import ChatMessage, GenerateConfig, ModelAPI, ModelOutput, modelapi

SYSTEM = "You are a careful grader. Follow the instructions in the user message exactly."
_sem: asyncio.Semaphore | None = None


def _semaphore() -> asyncio.Semaphore:
    global _sem
    if _sem is None:
        _sem = asyncio.Semaphore(int(os.environ.get("CLAUDE_CLI_CONCURRENCY", "4")))
    return _sem


class ClaudeCLI(ModelAPI):
    def __init__(self, model_name: str, base_url: str | None = None, api_key: str | None = None,
                 config: GenerateConfig = GenerateConfig(), **model_args):
        super().__init__(model_name, base_url, api_key, [], config)

    async def generate(self, input: list[ChatMessage], tools, tool_choice, config: GenerateConfig) -> ModelOutput:
        prompt = "\n\n".join(m.text for m in input)
        cmd = [os.environ.get("CLAUDE_CLI", "claude"), "-p", "--model", self.model_name, "--output-format", "json",
               "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands",
               "--no-session-persistence", "--system-prompt", SYSTEM]
        async with _semaphore():
            proc = await asyncio.create_subprocess_exec(*cmd, stdin=asyncio.subprocess.PIPE,
                                                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await proc.communicate(prompt.encode())
        if proc.returncode != 0:
            raise RuntimeError(f"claude exited {proc.returncode}: {err.decode()[-500:]}")
        data = json.loads(out)
        if data.get("is_error"):
            raise RuntimeError(f"claude returned an error: {str(data.get('result'))[:500]}")
        return ModelOutput.from_content(model=self.model_name, content=data.get("result") or "")


@modelapi(name="claude-cli")
def claude_cli():
    return ClaudeCLI
