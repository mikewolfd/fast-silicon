"""Run the score/ID counterexample after the benchmark in a fresh process."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    for script in ("probe.py", "ties.py"):
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name(script))], check=True
        )
