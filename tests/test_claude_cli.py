import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest
from inspect_ai.model import ChatMessageUser, GenerateConfig


def provider():
    p=Path(__file__).parent.parent/"examples/tb2-audit/claude_cli.py"
    spec=importlib.util.spec_from_file_location("claude_cli_test",p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def executable(tmp_path,code):
    p=tmp_path/"fake-claude"
    p.write_text("#!"+sys.executable+"\n"+code)
    p.chmod(0o700)
    return p


def test_cli_provider_uses_no_tools_or_mcp_and_passes_input(tmp_path,monkeypatch):
    p=executable(tmp_path, """
import json,sys
assert '--tools' in sys.argv and sys.argv[sys.argv.index('--tools')+1]==''
assert '--strict-mcp-config' in sys.argv
assert json.loads(sys.argv[sys.argv.index('--mcp-config')+1])=={'mcpServers':{}}
assert '--no-session-persistence' in sys.argv
assert sys.stdin.read()=='synthetic rubric'
print(json.dumps({'result':'pass','is_error':False}))
""")
    monkeypatch.setenv("CLAUDE_CLI",str(p))
    model=provider().ClaudeCLI("test")
    out=asyncio.run(model.generate([ChatMessageUser(content="synthetic rubric")],[],None,GenerateConfig()))
    assert out.completion=="pass"


def test_cli_timeout_and_private_error_redaction(tmp_path,monkeypatch):
    p=executable(tmp_path,"import time\ntime.sleep(5)\n")
    monkeypatch.setenv("CLAUDE_CLI",str(p));monkeypatch.setenv("CLAUDE_CLI_TIMEOUT_SECONDS","0.15")
    model=provider().ClaudeCLI("test")
    with pytest.raises(RuntimeError,match="timed out"):
        asyncio.run(model.generate([ChatMessageUser(content="synthetic")],[],None,GenerateConfig()))
    p.write_text("#!"+sys.executable+"\nimport sys\nsys.stderr.write('PRIVATE_SENTINEL');sys.exit(1)\n")
    with pytest.raises(RuntimeError) as err:
        asyncio.run(model.generate([ChatMessageUser(content="synthetic")],[],None,GenerateConfig()))
    assert "PRIVATE_SENTINEL" not in str(err.value)


@pytest.mark.parametrize("bad_env", ["not-a-number", "nan", "inf", "-inf", "0", "-5"])
def test_cli_validates_timeout_before_spawning_subprocess(tmp_path, monkeypatch, bad_env):
    marker = tmp_path / "spawned"
    p = executable(tmp_path, f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n")
    monkeypatch.setenv("CLAUDE_CLI", str(p))
    monkeypatch.setenv("CLAUDE_CLI_TIMEOUT_SECONDS", bad_env)
    model = provider().ClaudeCLI("test")
    with pytest.raises(ValueError):
        asyncio.run(model.generate([ChatMessageUser(content="synthetic")], [], None, GenerateConfig()))
    assert not marker.exists()


@pytest.mark.parametrize("bad_cfg", [float("nan"), float("inf"), 0, -1])
def test_cli_validates_config_timeout_before_spawning_subprocess(tmp_path, monkeypatch, bad_cfg):
    marker = tmp_path / "spawned"
    p = executable(tmp_path, f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n")
    monkeypatch.setenv("CLAUDE_CLI", str(p))
    monkeypatch.setenv("CLAUDE_CLI_TIMEOUT_SECONDS", "30")
    model = provider().ClaudeCLI("test")
    with pytest.raises(ValueError):
        asyncio.run(model.generate([ChatMessageUser(content="synthetic")], [], None, GenerateConfig(timeout=bad_cfg)))
    assert not marker.exists()
