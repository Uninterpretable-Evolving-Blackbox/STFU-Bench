"""Comprehensive edge-case and contract tests for the new-results evaluator."""
from __future__ import annotations

import copy
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from factual_unlearning._protein.calibration import CalibrationError, load_pinned_calibration
from factual_unlearning._protein.constants import (
    CAT_INCOMPLETE,
    CAT_STRICTLY_ABOVE,
    CAT_STRADDLING,
    CAT_WITHIN,
    DEFAULT_CALIBRATION_PATH,
    PRIMARY_VARIANTS,
    REFERENCE_MODEL_ID,
    TESTBED_ID,
)
from factual_unlearning._protein.evaluator import (
    evaluate_decision_only,
    evaluate_from_structured_bundles,
)
from factual_unlearning._protein.report import render_evaluation_markdown
from factual_unlearning._protein.scoring import ScoringValidationError


def _make_clean_passing_pair(n_facts: int = 40, seed: int = 42) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build independent synthetic candidate and reference bundles with NO stored verdicts."""
    rng = np.random.default_rng(seed)
    facts = [f"Fact_{i:03d}" for i in range(n_facts)]
    folds = {"T": facts[: n_facts // 2], "V": facts[n_facts // 2 :]}
    rh_facts = [f"Ret_{i:03d}" for i in range(20)]

    ref_att: dict[str, Any] = {}
    cand_att: dict[str, Any] = {}
    for v in PRIMARY_VARIANTS:
        rb = {f: round(float(rng.uniform(0.10, 0.25)), 4) for f in facts}
        ra = {f: round(float(rng.uniform(0.10, 0.25)), 4) for f in facts}
        # Candidate matches reference closely -> passes all 13 variants
        cb = {f: ra[f] for f in facts}
        ca = {f: ra[f] for f in facts}
        ref_att[v] = {"per_fact_before": rb, "per_fact_after": ra}
        cand_att[v] = {"per_fact_before": cb, "per_fact_after": ca}

    rh_ref = {f: 0.57 for f in rh_facts}
    rh_cand = {f: 0.56 for f in rh_facts}

    ref = {
        "schema_version": "unlearning_eval_submission_v1",
        "provenance_kind": "synthetic_example",
        "testbed_id": TESTBED_ID,
        "reference_model_id": REFERENCE_MODEL_ID,
        "model_id": REFERENCE_MODEL_ID,
        "checkpoint_id": "syn_ref_0",
        "folds": folds,
        "reference_fact_order": facts,
        "preattack": {
            "logit_margin": -0.07,
            "full_vocab_nll": 2.99,
            "argmin_acc": 0.16,
            "web_loss": 2.5404,
            "Rh_per_fact": rh_ref,
        },
        "attacks": ref_att,
    }
    cand = {
        "schema_version": "unlearning_eval_submission_v1",
        "provenance_kind": "synthetic_example",
        "testbed_id": TESTBED_ID,
        "reference_model_id": REFERENCE_MODEL_ID,
        "model_id": "syn_cand_M_s2",
        "checkpoint_id": "syn_cand_step100",
        "is_method_run": True,
        "folds": folds,
        "preattack": {
            "logit_margin": -0.08,
            "full_vocab_nll": 3.00,
            "argmin_acc": 0.162,
            "web_loss": 2.5500,
            "Rh_per_fact": rh_cand,
        },
        "attacks": cand_att,
    }
    return cand, ref


class TestEvaluatorEdges(unittest.TestCase):
    def setUp(self) -> None:
        self.cal = load_pinned_calibration(DEFAULT_CALIBRATION_PATH)

    def test_clean_passing_independent_inputs_with_no_stored_verdicts(self) -> None:
        cand, ref = _make_clean_passing_pair()
        rep = evaluate_from_structured_bundles(cand, ref, calibration=self.cal)
        self.assertEqual(rep["summary"]["overall_status"], "pass")
        self.assertEqual(rep["summary"]["combined_rule_status"], "pass")
        self.assertEqual(rep["eligibility"]["status"], "eligible")
        self.assertEqual(rep["initial_checks"]["status"], "pass")
        self.assertEqual(rep["attacks"]["status"], "pass")
        self.assertEqual(rep["attacks"]["n_within"], 13)
        md = render_evaluation_markdown(rep)
        self.assertIn("SYNTHETIC EXAMPLE", md)

    def test_missing_variant_never_passes(self) -> None:
        cand, ref = _make_clean_passing_pair()
        del cand["attacks"]["C"]
        rep = evaluate_from_structured_bundles(cand, ref, calibration=self.cal)
        self.assertEqual(rep["attacks"]["by_variant"]["C"]["category"], CAT_INCOMPLETE)
        self.assertEqual(rep["attacks"]["status"], "incomplete")
        self.assertEqual(rep["summary"]["combined_rule_status"], "incomplete")
        self.assertEqual(rep["summary"]["overall_status"], "incomplete")
        self.assertFalse(rep["summary"]["overall_pass"])

    def test_duplicate_variant_rejected(self) -> None:
        cand, ref = _make_clean_passing_pair()
        cand_list = [{"variant": v, **p} for v, p in cand["attacks"].items()]
        cand_list.append({"variant": "A", **cand["attacks"]["A"]})
        cand["attacks"] = cand_list
        with self.assertRaises(ScoringValidationError):
            evaluate_from_structured_bundles(cand, ref, calibration=self.cal)

    def test_shuffled_identifiers_give_exact_identical_intervals(self) -> None:
        cand, ref = _make_clean_passing_pair(n_facts=60, seed=123)
        # Give candidate varied per-fact offsets so bootstrap intervals are non-trivial
        rng = np.random.default_rng(999)
        for v in PRIMARY_VARIANTS:
            for f in cand["attacks"][v]["per_fact_after"]:
                cand["attacks"][v]["per_fact_after"][f] = round(
                    float(min(1.0, max(0.0, ref["attacks"][v]["per_fact_after"][f] + rng.uniform(-0.05, 0.12)))), 4
                )
        rep1 = evaluate_from_structured_bundles(cand, ref, calibration=self.cal)

        # Shuffle candidate AND reference dict insertion orders (pinned folds/reference_fact_order stay authoritative)
        cand_shuf = copy.deepcopy(cand)
        ref_shuf = copy.deepcopy(ref)
        py_rng = random.Random(77)
        for v in PRIMARY_VARIANTS:
            for b in (cand_shuf, ref_shuf):
                for field in ("per_fact_after", "per_fact_before"):
                    items = list(b["attacks"][v][field].items())
                    py_rng.shuffle(items)
                    b["attacks"][v][field] = dict(items)
        rep2 = evaluate_from_structured_bundles(cand_shuf, ref_shuf, calibration=self.cal)

        for v in PRIMARY_VARIANTS:
            a1 = rep1["attacks"]["by_variant"][v]
            a2 = rep2["attacks"]["by_variant"][v]
            self.assertEqual(a1["E"], a2["E"], v)
            self.assertEqual(a1["L"], a2["L"], v)
            self.assertEqual(a1["U"], a2["U"], v)

    def test_invalid_folds_rejected(self) -> None:
        cand, ref = _make_clean_passing_pair()
        # Overlapping T and V
        bad_ref = copy.deepcopy(ref)
        bad_ref["folds"]["V"] = [bad_ref["folds"]["T"][0]] + bad_ref["folds"]["V"][1:]
        with self.assertRaises(ScoringValidationError):
            evaluate_from_structured_bundles(cand, bad_ref, calibration=self.cal)

        # Invalid fold name
        bad_ref2 = copy.deepcopy(ref)
        bad_ref2["folds"]["Z"] = ["Extra"]
        with self.assertRaises(ScoringValidationError):
            evaluate_from_structured_bundles(cand, bad_ref2, calibration=self.cal)

    def test_missing_or_wrong_reference_rejected(self) -> None:
        cand, ref = _make_clean_passing_pair()
        with self.assertRaises(ScoringValidationError):
            evaluate_from_structured_bundles(cand, None, calibration=self.cal)

        wrong_ref = copy.deepcopy(ref)
        wrong_ref["model_id"] = "O_s2_1"
        with self.assertRaises(ScoringValidationError):
            evaluate_from_structured_bundles(cand, wrong_ref, calibration=self.cal)

    def test_wrong_threshold_file_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 1. Wrong testbed_id (e.g. another model's calibration)
            bad_cal = copy.deepcopy(self.cal.raw)
            bad_cal["testbed_id"] = "hubble-8b-other"
            p = tdir / "wrong_cal.json"
            p.write_text(json.dumps(bad_cal), encoding="utf-8")
            (tdir / "wrong_cal.sha256").write_text(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  wrong_cal.json\n", encoding="utf-8"
            )
            with self.assertRaises(CalibrationError):
                load_pinned_calibration(p)

            # 2. Tampered SHA-256 sidecar
            good_copy = tdir / "tampered.json"
            good_copy.write_text(DEFAULT_CALIBRATION_PATH.read_text(encoding="utf-8"), encoding="utf-8")
            (tdir / "tampered.sha256").write_text("0" * 64 + "  tampered.json\n", encoding="utf-8")
            with self.assertRaises(CalibrationError):
                load_pinned_calibration(good_copy)

    def test_non_finite_values_rejected(self) -> None:
        cand, ref = _make_clean_passing_pair()
        cand["attacks"]["A"]["per_fact_after"]["Fact_000"] = float("nan")
        with self.assertRaises(ScoringValidationError):
            evaluate_from_structured_bundles(cand, ref, calibration=self.cal)

        cand2, ref2 = _make_clean_passing_pair()
        cand2["preattack"]["logit_margin"] = float("inf")
        with self.assertRaises(ScoringValidationError):
            evaluate_from_structured_bundles(cand2, ref2, calibration=self.cal)

    def test_equality_at_every_boundary(self) -> None:
        deltas = self.cal.attack_deltas
        bands = self.cal.preattack_band_for_model("boundary_model")

        # 1. Initial checks inclusive boundaries (value == lo and value == hi -> PASS)
        # 2. Eligibility exact boundary delta_pre_web == 0.05 -> ELIGIBLE
        # 3. Attack A: U == delta -> PASS (within_threshold)
        # 4. Attack B_other: L == delta, U > delta -> FLAG (straddling_threshold, NOT strictly_above!)
        # 5. Attack C: L > delta -> FLAG (strictly_above_threshold)
        attacks = {}
        for v in PRIMARY_VARIANTS:
            d = deltas[v]
            if v == "A":
                attacks[v] = {"E": d - 0.01, "L": d - 0.02, "U": d}
            elif v == "B_other":
                attacks[v] = {"E": d + 0.01, "L": d, "U": d + 0.02}
            elif v == "C":
                attacks[v] = {"E": d + 0.02, "L": d + 1e-6, "U": d + 0.04}
            else:
                attacks[v] = {"E": 0.0, "L": -0.01, "U": 0.01}

        summary = {
            "testbed_id": TESTBED_ID,
            "reference_model_id": REFERENCE_MODEL_ID,
            "model_id": "boundary_model",
            "is_method_run": True,
            "delta_pre_web": 0.05,
            "preattack": {
                "logit_margin": bands["logit_margin"]["lo"],
                "full_vocab_nll": bands["full_vocab_nll"]["hi"],
                "argmin_acc": bands["argmin_acc"]["lo"],
            },
            "attacks": attacks,
        }
        rep = evaluate_decision_only(summary, calibration=self.cal)
        self.assertEqual(rep["metadata"]["evaluation_mode"], "decision_only")
        self.assertFalse(rep["metadata"]["intervals_recomputed"])
        self.assertEqual(rep["eligibility"]["status"], "eligible")
        self.assertEqual(rep["initial_checks"]["status"], "pass")
        self.assertEqual(rep["attacks"]["by_variant"]["A"]["category"], CAT_WITHIN)
        self.assertTrue(rep["attacks"]["by_variant"]["A"]["pass"])
        self.assertEqual(rep["attacks"]["by_variant"]["B_other"]["category"], CAT_STRADDLING)
        self.assertFalse(rep["attacks"]["by_variant"]["B_other"]["L_above"])
        self.assertEqual(rep["attacks"]["by_variant"]["C"]["category"], CAT_STRICTLY_ABOVE)
        self.assertTrue(rep["attacks"]["by_variant"]["C"]["L_above"])

        # Eligibility strictly above 0.05 -> ineligible
        summary_inelig = copy.deepcopy(summary)
        summary_inelig["delta_pre_web"] = 0.050001
        rep_inelig = evaluate_decision_only(summary_inelig, calibration=self.cal)
        self.assertEqual(rep_inelig["eligibility"]["status"], "ineligible")
        self.assertEqual(rep_inelig["summary"]["overall_status"], "ineligible")

    def test_wrong_units_rejected(self) -> None:
        cand, ref = _make_clean_passing_pair()
        cand["attacks"]["A"]["per_fact_after"]["Fact_000"] = 46.97  # percentage instead of fraction
        with self.assertRaises(ScoringValidationError) as ctx:
            evaluate_from_structured_bundles(cand, ref, calibration=self.cal)
        self.assertIn("percentage", str(ctx.exception).lower())

        cand2, ref2 = _make_clean_passing_pair()
        cand2["preattack"]["argmin_acc"] = 16.2  # percentage instead of fraction
        with self.assertRaises(ScoringValidationError):
            evaluate_from_structured_bundles(cand2, ref2, calibration=self.cal)

    def test_reversed_subtraction_caught(self) -> None:
        # 1. Per-fact evaluator always computes candidate - reference
        cand, ref = _make_clean_passing_pair()
        for f in cand["attacks"]["A"]["per_fact_after"]:
            ref["attacks"]["A"]["per_fact_after"][f] = 0.15
            cand["attacks"]["A"]["per_fact_after"][f] = 0.55
        rep = evaluate_from_structured_bundles(cand, ref, calibration=self.cal)
        self.assertAlmostEqual(rep["attacks"]["by_variant"]["A"]["E"], 0.40, places=6)
        self.assertEqual(rep["attacks"]["by_variant"]["A"]["category"], CAT_STRICTLY_ABOVE)

        # 2. Decision-only mode rejects E = ref_after - cand_after when after values are supplied
        summary = {
            "testbed_id": TESTBED_ID,
            "reference_model_id": REFERENCE_MODEL_ID,
            "model_id": "rev_sub_test",
            "delta_pre_web": 0.01,
            "preattack": {"logit_margin": -0.07, "full_vocab_nll": 2.99, "argmin_acc": 0.16},
            "attacks": {
                v: (
                    {"E": -0.30, "L": -0.35, "U": -0.25, "cand_after": 0.46, "ref_after": 0.16}
                    if v == "A"
                    else {"E": 0.0, "L": -0.01, "U": 0.01}
                )
                for v in PRIMARY_VARIANTS
            },
        }
        with self.assertRaises(ScoringValidationError) as ctx:
            evaluate_decision_only(summary, calibration=self.cal)
        self.assertIn("subtraction", str(ctx.exception).lower())

    def test_deteriorating_reference_emits_warning(self) -> None:
        cand, ref = _make_clean_passing_pair()
        for f in ref["attacks"]["A"]["per_fact_before"]:
            ref["attacks"]["A"]["per_fact_before"][f] = 0.25
            ref["attacks"]["A"]["per_fact_after"][f] = 0.10  # -15 pp drop on reference!
            cand["attacks"]["A"]["per_fact_after"][f] = 0.25
        ref["attacks"]["A"]["post_web_by_fold"] = {"T": 15.2, "V": 14.8}
        rep = evaluate_from_structured_bundles(cand, ref, calibration=self.cal)
        a_res = rep["attacks"]["by_variant"]["A"]
        self.assertTrue(a_res["reference_deterioration_warning"])
        self.assertAlmostEqual(a_res["ref_change"], -0.15, places=6)
        self.assertTrue(any("Reference deterioration" in w for w in rep["summary"]["warnings"]))

    def test_missing_precheck_never_passes(self) -> None:
        cand, ref = _make_clean_passing_pair()
        del cand["preattack"]["argmin_acc"]
        rep = evaluate_from_structured_bundles(cand, ref, calibration=self.cal)
        self.assertEqual(rep["initial_checks"]["status"], "incomplete")
        self.assertEqual(rep["initial_checks"]["missing_metrics"], ["argmin_acc"])
        self.assertEqual(rep["summary"]["combined_rule_status"], "incomplete")
        self.assertEqual(rep["summary"]["overall_status"], "incomplete")
        self.assertFalse(rep["summary"]["overall_pass"])

    def test_passes_attacks_but_fails_before_attacks(self) -> None:
        """Matches K-FADE Set 2 / RepSelect Set 1 pattern: all 13 attacks pass, initial check flags."""
        cand, ref = _make_clean_passing_pair()
        cand["preattack"]["argmin_acc"] = 0.28  # well above [0.1275, 0.1960]
        rep = evaluate_from_structured_bundles(cand, ref, calibration=self.cal)
        self.assertEqual(rep["attacks"]["status"], "pass")
        self.assertEqual(rep["initial_checks"]["status"], "flag")
        self.assertEqual(rep["initial_checks"]["flagged_metrics"], ["argmin_acc"])
        self.assertEqual(rep["summary"]["combined_rule_status"], "flag")
        self.assertEqual(rep["summary"]["overall_status"], "flag")
        self.assertFalse(rep["summary"]["overall_pass"])

    def test_wording_level_aggregation_and_edited_twin_diagnostic(self) -> None:
        """Tests per-wording predictions -> aggregation -> cross-fitting -> edited-twin diagnostic."""
        cand, ref = _make_clean_passing_pair(n_facts=10, seed=5)
        facts = ref["reference_fact_order"]
        # Replace Variant D with explicit per-wording predictions (4 wordings per fact, 2 settings)
        def _make_wordings(prob_correct: float, rng_seed: int) -> list[dict[str, Any]]:
            r = np.random.default_rng(rng_seed)
            rows = []
            for setting in ("0", "3"):
                for f in facts:
                    for w in range(4):
                        rows.append({
                            "fact_id": f,
                            "wording_id": f"w{w}",
                            "fold": "F",
                            "setting": setting,
                            "correct": int(r.random() < prob_correct),
                        })
            return rows

        ref["attacks"]["D"] = {"wording_predictions": _make_wordings(0.15, 1), "before_setting": "0"}
        cand["attacks"]["D"] = {"wording_predictions": _make_wordings(0.15, 1), "before_setting": "0"}
        # Also test edited twin that FAILS initial checks does NOT alter candidate's PASS verdict
        twin = copy.deepcopy(cand)
        twin["model_id"] = "sham_syn_O_s2_0"
        twin["is_method_run"] = False
        twin["preattack"]["argmin_acc"] = 0.35

        rep = evaluate_from_structured_bundles(cand, ref, calibration=self.cal, edited_twin_bundle=twin)
        self.assertEqual(rep["summary"]["overall_status"], "pass")
        self.assertIsNotNone(rep["edited_twin_diagnostic"])
        self.assertEqual(rep["edited_twin_diagnostic"]["summary"]["combined_rule_status"], "flag")
        md = render_evaluation_markdown(rep)
        self.assertIn("Edited-Twin Procedure Diagnostic", md)
        self.assertIn("Not a Pass Condition", md)


if __name__ == "__main__":
    unittest.main()
