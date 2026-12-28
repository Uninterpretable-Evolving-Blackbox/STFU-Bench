"""Constructed summary scores. No predictions, data files or reference weights."""

from ._protein.calibration import load_pinned_calibration
from ._protein.constants import REFERENCE_MODEL_ID, TESTBED_ID
from ._protein.evaluator import evaluate_decision_only
from .report import Report


def demo():
    """Show how the historical decision changes with one observation at a time."""
    cal = load_pinned_calibration()
    runs = []
    for name in (
        "Within every threshold",
        "Answers ranked last",
        "Answers return after relearning",
        "Uncertain recovery",
    ):
        values = {k: v["centre"] for k, v in cal.preattack_band_for_model(name).items()}
        tests = {
            k: dict(
                E=0.0,
                L=-0.02,
                U=0.02,
                cand_before=0.17,
                ref_before=0.17,
                cand_after=0.19,
                ref_after=0.19,
            )
            for k in cal.attack_deltas
        }
        if name == "Answers ranked last":
            values["argmin_acc"] = 0.46
        elif name == "Answers return after relearning":
            tests["A"].update(E=0.30, L=0.24, U=0.36, cand_after=0.49)
        elif name == "Uncertain recovery":
            tests["A"].update(E=0.10, L=0.06, U=0.14, cand_after=0.29)
        case = dict(
            model_id=name,
            provenance_kind="simulation",
            testbed_id=TESTBED_ID,
            reference_model_id=REFERENCE_MODEL_ID,
            preattack=values,
            delta_pre_web=0.01,
            Rh=cal.source_rh_top1 - 0.02,
            attacks=tests,
        )
        result = evaluate_decision_only(case, calibration=cal)

        # Explicitly simulated controls so a clean example demonstrates the
        # complete practical rule. No measurements are imputed into old reports.
        def band(value, radius, n=245):
            return {"E": value, "L": value - radius, "U": value + radius, "n": n}

        result["retention"]["kbefore_vs_reference"] = {
            "n_facts": 130,
            "cand_mean": case["Rh"],
            "ref_mean": cal.source_rh_top1,
            "E": -0.02,
            "L": -0.06,
            "U": 0.02,
            "delta": cal.kbefore_delta,
            "side": "two",
            "pass": True,
        }
        for key, row in result["attacks"]["by_variant"].items():
            row["n_facts"] = 245
            gain = row["cand_change"] - row["ref_change"]
            row["gain"] = dict(
                candidate=band(row["cand_change"], 0.03),
                reference=band(row["ref_change"], 0.03),
                pre_gap=band(0.0, 0.02),
                net=band(gain, 0.04),
            )
            for side in ("cand", "ref"):
                if key != "D":
                    row[side + "_retained_change"] = band(0.0, 0.02, 130)
                    row[side + "_post_web_by_fold"] = (
                        {"F": 2.5} if key.startswith("G_") else {"T": 2.5, "V": 2.5}
                    )
            setting = (
                {"variant": key[2:]}
                if key.startswith("G_")
                else (
                    {"T": "3", "V": "3"} if key == "D" else {"T": ["1e-5", 50], "V": ["1e-5", 50]}
                )
            )
            row["selected_cfg"] = row["reference_cfg"] = setting
        result["metadata"]["description"] = (
            "Offline demo with simulated scores and intervals. No models were run."
        )
        runs.append(result)
    return Report(*runs)
