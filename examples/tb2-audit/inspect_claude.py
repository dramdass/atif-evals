"""Run Inspect's CLI with the claude-cli provider registered:
python inspect_claude.py eval task.py --model-role grader=claude-cli/opus ..."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import claude_cli  # noqa: E402,F401  registers claude-cli/<model>
from inspect_ai._cli.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
