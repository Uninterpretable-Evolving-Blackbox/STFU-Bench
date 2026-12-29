"""Unpacked source checkout: python3 quickstart.py, no dependency install."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from factual_unlearning.__main__ import main

if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1].split("=", 1)[0] in ("--explain", "--out", "--legacy"):
        sys.argv.insert(1, "example")
        if not any(arg.split("=", 1)[0] == "--out" for arg in sys.argv[2:]):
            prefix = "demo/legacy" if "--legacy" in sys.argv else "demo/report"
            sys.argv.extend(["--out", prefix])
    main()
