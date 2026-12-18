"""Run the full research workflow from this directory."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(key, "2")

    commands = [
        ["train.py"],
        ["-m", "scripts.published_features"],
        ["-m", "scripts.demo_samples"],
        ["-m", "scripts.report"],
        ["-m", "unittest", "discover", "-s", "tests", "-v"],
    ]
    for args in commands:
        subprocess.run([sys.executable, *args], cwd=root, check=True, env=env)


if __name__ == "__main__":
    main()
