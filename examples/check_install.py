"""Offline installed-package smoke test using a fresh output directory and an identity edit.

Prepare the initial tier first. No deletion, training, credential access or network use.
Run from the repository root with the package installed. The output excludes model weights.
"""

import argparse
import hashlib
import json
from pathlib import Path

import factual_unlearning as bench


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def unchanged(model, forget_data, retain_data):
    require(len(forget_data) == 245 and len(retain_data) == 120, "Unexpected callback inputs.")
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="A new private directory.")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu", "mps"))
    p.add_argument(
        "--diagnostics",
        action="store_true",
        help="Also check the matched twin and request experiment.",
    )
    args = p.parse_args()
    bench.verify_assets(args.assets, tier="initial", diagnostics=args.diagnostics)
    args.out.mkdir(mode=0o700, parents=True)
    report = bench.evaluate(
        unchanged,
        assets=args.assets,
        tier="initial",
        device=args.device,
        batch_size=16,
        diagnostics=args.diagnostics,
    )
    path = report.save(args.out / "unchanged.json")
    report.save(args.out / "unchanged.html")
    run = bench.Report.load(path).runs[0]
    require(run == report.runs[0], "Saved and loaded reports differ.")
    require(
        run["assessment"]["decision"] == "Fail" and run["initial_checks"]["n_passed"] == 0,
        "The unchanged model did not show the expected initial failures.",
    )
    require(run["attacks"]["n_incomplete"] == 13, "Unexpected recovery coverage.")
    states = run["measurements"]["states"]
    require(states["M"] == states["edit_M"], "Identity edit changed the taught model.")
    require(
        all(states[k][g]["available"] for k in states for g in ("F", "Rh")),
        "Generation comparisons were unavailable.",
    )
    if args.diagnostics:
        require(states["O"] == states["edit_O"], "Identity edit changed the omission model.")
        d = run["diagnostics"]
        require(d["reverse_replay_matches"] == 6, "Non-reproducible callback.")
        wrong = d["wrong_requests"]
        require(
            wrong["pairs"] == 108 and wrong["unchanged"] == 29, "Unexpected matched-pair coverage."
        )
        for k in ("M", "O"):
            a, b = [wrong["tests"][k + "_W" + str(i)] for i in (1, 2)]
            require(
                a["correct"] == b["reversed"]
                and a["reversed"] == b["correct"]
                and a["ties"] == b["ties"],
                "Untouched mirror guesses are not complementary.",
            )
    evidence = {
        "benchmark": bench.__version__,
        "calibration": run["metadata"]["calibration_sha256"],
        "device": run["metadata"].get("gpu", run["metadata"]["device"]),
        "stack": run["metadata"]["stack"],
        "elapsed_seconds": run["metadata"]["elapsed_seconds"],
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "diagnostics": args.diagnostics,
        "expected_method_failure_observed": True,
        "installation_check": "passed",
    }
    with (args.out / "check.json").open("x", encoding="utf8") as f:
        json.dump(evidence, f, indent=2)
    print("Installation check passed. The unchanged model correctly failed the forgetting checks.")


if __name__ == "__main__":
    main()
