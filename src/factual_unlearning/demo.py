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
        result["metadata"]["description"] = (
            "Offline demo with simulated scores and intervals. No models were run."
        )
        runs.append(result)
    return Report(*runs)
