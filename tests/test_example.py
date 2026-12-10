import os
import subprocess
import sys
from pathlib import Path

RUN = Path(__file__).parent.parent / "examples" / "quickstart" / "run.sh"


def test_quickstart_runs(tmp_path):
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}
    env.pop("GRADER", None)
    r = subprocess.run(["bash", str(RUN), str(tmp_path)], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "searches-for-known-files                   1.00   0.67" in r.stdout
    assert len(list((tmp_path / "harbor-tasks").glob("*/task.toml"))) == 12
