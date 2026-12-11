import json
import re
import tomllib
from pathlib import Path

import atif_evals

ROOT = Path(__file__).parent.parent
PINNED = ["README.md", "skills/atif-evals/SKILL.md", "harnesses/claude-code/atif-capture.sh", "harnesses/pi/atif-capture.ts"]


def test_versions_agree():
    v = atif_evals.__version__
    assert tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"] == v
    assert json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())["version"] == v
    for f in PINNED:
        tags = set(re.findall(r"(?:atif-evals@|--branch )(v[\d.]+)", (ROOT / f).read_text()))
        assert tags == {f"v{v}"}, (f, tags)
