"""Recalculate the R24 summaries using the compact checkout."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    for command in [
        ("-I", "-S", "verify_integrity.py"),
        ("r24/verify.py", "--tables"),
        ("r24/S1/code/article_checks.py",),
    ]:
        subprocess.run([sys.executable, "-B", *command], cwd=ROOT, check=True)
    print("R24 compact replay passed.")


if __name__ == "__main__":
    main()
