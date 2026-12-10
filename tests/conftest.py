import json
import shutil
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def basic(tmp_path):
    """A directory holding a copy of the basic ATIF fixture."""
    d = tmp_path / "atif"
    d.mkdir()
    shutil.copy(FIX / "atif" / "basic.json", d / "basic.json")
    return d


def write_traj(d: Path, name: str, **changes) -> Path:
    data = json.loads((FIX / "atif" / "basic.json").read_text())
    for k, v in changes.items():
        if v is None:
            data.pop(k, None)
        else:
            data[k] = v
    p = d / f"{name}.json"
    p.write_text(json.dumps(data))
    return p
