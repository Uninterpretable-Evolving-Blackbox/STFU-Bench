"""Unpacked source checkout: python3 quickstart.py, no dependency install."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from factual_unlearning.__main__ import main

if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] in ("--explain", "--out"):
        sys.argv[1:1] = ["example"] if "--out" in sys.argv else ["example", "--out", "demo/report"]
    main()
