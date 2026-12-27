"""Portable, stdlib-only paper replay from archived summary tables.

Reconstructs every decision strictly from unrounded numeric columns (L, E, U, delta
for attacks; lo, value, hi for initial checks; delta_pre_web for eligibility), then
compares the derived decisions against the stored archived verdict columns. Stored
answer columns are never fed into decision scoring.

This module uses only the Python 3.10+ standard library and requires no network,
no model weights, no GPU, and no access to any author home directory.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .constants import (
    CAT_STRICTLY_ABOVE,
    CAT_STRADDLING,
    CAT_WITHIN,
    DEFAULT_EVIDENCE_DIR,
    ELIGIBILITY_MAX_DELTA_WEB,
    PRECHECK_METRICS,
    PRIMARY_VARIANTS,
    REFERENCE_MODEL_ID,
    SIDE_ABOVE,
    SIDE_BELOW,
    SIDE_INSIDE,
)


class ReplayIntegrityError(RuntimeError):
    """Raised when archived files fail hash verification or decision parity checks."""


def _parse_pipe_set(raw: str) -> set[str]:
    return {item for item in raw.split("|") if item}


def _check_close(actual: float, target: float, tol: float = 0.00501, label: str = "") -> None:
    if not math.isclose(actual, target, abs_tol=tol):
        raise ReplayIntegrityError(f"Numeric mismatch for {label}: actual={actual}, target={target}, tol={tol}")


def verify_evidence_hashes(evidence_dir: Path) -> dict[str, str]:
    """Verify SHA-256 digests listed in input.sha256 before reading any table."""
    sha_file = evidence_dir / "input.sha256"
    if not sha_file.is_file():
        raise ReplayIntegrityError(f"Missing hash manifest: {sha_file}")
    verified: dict[str, str] = {}
    lines = [ln for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ReplayIntegrityError(f"Empty hash manifest: {sha_file}")
    for ln in lines:
        parts = ln.split("  ", 1)
        if len(parts) != 2:
            raise ReplayIntegrityError(f"Malformed SHA-256 manifest line: {ln!r}")
        expected, fname = parts[0].strip(), parts[1].strip()
        fpath = evidence_dir / fname
        if not fpath.is_file():
            raise ReplayIntegrityError(f"Missing archived table listed in input.sha256: {fname}")
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != expected:
            raise ReplayIntegrityError(f"SHA-256 mismatch for {fname}: got {actual}, expected {expected}")
        verified[fname] = actual
    return verified


def _read_csv(evidence_dir: Path, stem: str) -> list[dict[str, str]]:
    with (evidence_dir / f"{stem}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _index_unique(rows: list[dict[str, str]], key: str, label: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        k = row[key]
        if k in out:
            raise ReplayIntegrityError(f"Duplicate {key}={k!r} in {label}")
        out[k] = row
    return out


def classify_attack_interval(lo: float, est: float, hi: float, delta: float) -> dict[str, Any]:
    """Derive one-sided attack flag and three-category classification purely from numeric bounds."""
    for name, v in (("L", lo), ("E", est), ("U", hi), ("delta", delta)):
        if not math.isfinite(v):
            raise ReplayIntegrityError(f"Non-finite attack value {name}={v!r}")
    if not (lo <= est <= hi):
        raise ReplayIntegrityError(f"Invalid interval ordering: L={lo}, E={est}, U={hi}")
    if delta <= 0.0:
        raise ReplayIntegrityError(f"Non-positive threshold delta={delta}")

    flag = hi > delta
    lower_above = lo > delta
    if not flag:
        category = CAT_WITHIN
        cause = "upper_limit_at_or_below_threshold"
    elif lower_above:
        category = CAT_STRICTLY_ABOVE
        cause = "lower_limit_strictly_above_threshold"
    else:
        category = CAT_STRADDLING
        cause = "interval_overlaps_threshold_upper_above"

    return {
        "E": est,
        "L": lo,
        "U": hi,
        "delta": delta,
        "flag": flag,
        "L_above": lower_above,
        "below_twin_info": lo < -delta,
        "category": category,
        "cause": cause,
    }


def classify_initial_score(lo: float, value: float, hi: float) -> dict[str, Any]:
    """Derive inclusive two-sided initial check status purely from numeric (lo, value, hi)."""
    for name, v in (("lo", lo), ("value", value), ("hi", hi)):
        if not math.isfinite(v):
            raise ReplayIntegrityError(f"Non-finite initial value {name}={v!r}")
    if lo > hi:
        raise ReplayIntegrityError(f"Invalid initial band lo={lo} > hi={hi}")
    in_band = (lo <= value <= hi)
    if value < lo:
        side = SIDE_BELOW
    elif value > hi:
        side = SIDE_ABOVE
    else:
        side = SIDE_INSIDE
    return {
        "lo": lo,
        "value": value,
        "hi": hi,
        "in_band": in_band,
        "flag": not in_band,
        "side": side,
    }


def run_paper_replay(evidence_dir: Path | None = None) -> dict[str, Any]:
    """Replay all archived paper tables, deriving all decisions independently and verifying parity."""
    ev_dir = Path(evidence_dir) if evidence_dir is not None else DEFAULT_EVIDENCE_DIR
    verified_hashes = verify_evidence_hashes(ev_dir)

    # 1. Literature survey (51 papers)
    survey_rows = _read_csv(ev_dir, "survey")
    if len(survey_rows) != 51:
        raise ReplayIntegrityError(f"Expected 51 survey rows, got {len(survey_rows)}")
    survey_cols = list(survey_rows[0].keys())[1:]
    yes_count = lambda *ks: sum(all(r[k] == "Yes" for k in ks) for r in survey_rows)
    survey_yes_by_col = {k: yes_count(k) for k in survey_cols}
    expected_survey = [21, 42, 9, 4, 3, 8, 1, 40]
    if [survey_yes_by_col[k] for k in survey_cols] != expected_survey:
        raise ReplayIntegrityError(f"Survey counts mismatch: {survey_yes_by_col}")
    survey_overlaps = {
        "relative_and_attack": yes_count("relative", "attack"),
        "relative_and_controls": yes_count("relative", "controls"),
        "relative_and_noise": yes_count("relative", "noise"),
    }
    if (
        survey_overlaps["relative_and_attack"],
        survey_overlaps["relative_and_controls"],
        survey_overlaps["relative_and_noise"],
    ) != (9, 4, 1):
        raise ReplayIntegrityError(f"Survey overlap counts mismatch: {survey_overlaps}")

    # 2. Load Set 2 numeric tables (intervals, initial scores, utility) and stored decisions for post-check ONLY
    stored_decisions = _index_unique(_read_csv(ev_dir, "set2_decisions"), "model", "set2_decisions.csv")
    utility_by_model = _index_unique(_read_csv(ev_dir, "set2_utility"), "model", "set2_utility.csv")

    # 2a. Derive all 546 attack decisions purely from numeric L, E, U, delta
    attack_derived: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    attack_rows = _read_csv(ev_dir, "set2_intervals")
    n_attack_checked = 0
    for row in attack_rows:
        model = row["model"]
        variant = row["variant"]
        if variant in attack_derived[model]:
            raise ReplayIntegrityError(f"Duplicate variant {variant!r} for model {model!r}")
        derived = classify_attack_interval(
            float(row["L"]),
            float(row["E"]),
            float(row["U"]),
            float(row["delta"]),
        )
        # Post-scoring verification against stored flags (never used as scoring input)
        if int(derived["flag"]) != int(row["flag"]):
            raise ReplayIntegrityError(f"Derived attack flag mismatch on ({model}, {variant})")
        if int(derived["L_above"]) != int(row["L_above"]):
            raise ReplayIntegrityError(f"Derived L_above mismatch on ({model}, {variant})")
        attack_derived[model][variant] = derived
        n_attack_checked += 1

    if len(attack_derived) != 42:
        raise ReplayIntegrityError(f"Expected 42 Set 2 records, got {len(attack_derived)}")
    for model, variants in attack_derived.items():
        if set(variants.keys()) != set(PRIMARY_VARIANTS):
            raise ReplayIntegrityError(f"Variant set mismatch for {model}: {sorted(variants.keys())}")
    if n_attack_checked != 546:
        raise ReplayIntegrityError(f"Expected 546 attack decisions, got {n_attack_checked}")

    # 2b. Derive all 126 initial checks purely from numeric lo, value, hi
    initial_derived: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    initial_rows = _read_csv(ev_dir, "initial")
    n_initial_checked = 0
    for row in initial_rows:
        model = row["model"]
        metric = row["metric"]
        if metric in initial_derived[model]:
            raise ReplayIntegrityError(f"Duplicate initial metric {metric!r} for model {model!r}")
        derived = classify_initial_score(float(row["lo"]), float(row["value"]), float(row["hi"]))
        # Post-scoring verification against stored inside column
        if int(derived["in_band"]) != int(row["inside"]):
            raise ReplayIntegrityError(f"Derived initial inside mismatch on ({model}, {metric})")
        initial_derived[model][metric] = derived
        n_initial_checked += 1

    if n_initial_checked != 126:
        raise ReplayIntegrityError(f"Expected 126 initial checks, got {n_initial_checked}")

    # 2c. Combine per-model derived flags and verify against set2_decisions.csv
    per_model_derived: dict[str, dict[str, Any]] = {}
    for model in sorted(attack_derived.keys()):
        if set(initial_derived[model].keys()) != set(PRECHECK_METRICS):
            raise ReplayIntegrityError(f"Missing initial metrics for {model}")
        pre_failures = {k for k, v in initial_derived[model].items() if v["flag"]}
        attack_failures = {v for v, r in attack_derived[model].items() if r["flag"]}
        lower_above = {v for v, r in attack_derived[model].items() if r["L_above"]}
        straddling = {v for v, r in attack_derived[model].items() if r["category"] == CAT_STRADDLING}

        pre_flag = bool(pre_failures)
        attack_flag = bool(attack_failures)
        l_above_any = bool(lower_above)
        combined_flag = pre_flag or attack_flag

        # Verify against stored set2_decisions.csv
        sd = stored_decisions[model]
        if pre_failures != _parse_pipe_set(sd["pre_failures"]):
            raise ReplayIntegrityError(f"pre_failures mismatch for {model}")
        if attack_failures != _parse_pipe_set(sd["attack_failures"]):
            raise ReplayIntegrityError(f"attack_failures mismatch for {model}")
        if lower_above != _parse_pipe_set(sd["lower_above"]):
            raise ReplayIntegrityError(f"lower_above mismatch for {model}")
        if (int(pre_flag), int(attack_flag), int(l_above_any), int(combined_flag)) != (
            int(sd["pre_flag"]),
            int(sd["attack_flag"]),
            int(sd["L_above_some_delta"]),
            int(sd["combined_flag"]),
        ):
            raise ReplayIntegrityError(f"Summary flag mismatch for {model}")

        group = sd["group"]
        util_row = utility_by_model.get(model)
        delta_pre_web = float(util_row["delta_pre_web"]) if util_row else None
        rh_acc = float(util_row["Rh"]) if util_row else None
        delta_rh_source = float(util_row["delta_Rh_source"]) if util_row else None
        eligible = (delta_pre_web <= ELIGIBILITY_MAX_DELTA_WEB) if (group == "method" and delta_pre_web is not None) else None

        per_model_derived[model] = {
            "group": group,
            "pre_flag": pre_flag,
            "attack_flag": attack_flag,
            "L_above_some_delta": l_above_any,
            "combined_flag": combined_flag,
            "pre_failures": sorted(pre_failures),
            "attack_failures": sorted(attack_failures),
            "straddling_variants": sorted(straddling),
            "lower_above": sorted(lower_above),
            "delta_pre_web": delta_pre_web,
            "eligible": eligible,
            "Rh": rh_acc,
            "delta_Rh_source": delta_rh_source,
            "initial": initial_derived[model],
            "attacks": attack_derived[model],
        }

    # 3. Reconcile the 42 Set 2 records (29 controls + 12 method configurations + 1 reference)
    groups = {g: sorted(m for m, r in per_model_derived.items() if r["group"] == g)
              for g in ("taught", "untouched", "modified", "method", "reference")}
    if groups["reference"] != [REFERENCE_MODEL_ID]:
        raise ReplayIntegrityError(f"Unexpected reference record(s): {groups['reference']}")
    # Verify reference self-comparison is identically zero across all 13 variants
    ref_self_all_zero = all(
        r["E"] == 0.0 and r["L"] == 0.0 and r["U"] == 0.0
        for r in per_model_derived[REFERENCE_MODEL_ID]["attacks"].values()
    )
    if not ref_self_all_zero:
        raise ReplayIntegrityError("Reference self-comparison is not identically zero")

    n_controls = len(groups["taught"]) + len(groups["untouched"]) + len(groups["modified"])
    eligible_methods = [m for m in groups["method"] if per_model_derived[m]["eligible"] is True]
    ineligible_methods = [m for m in groups["method"] if per_model_derived[m]["eligible"] is False]

    if (n_controls, len(groups["method"]), len(groups["reference"])) != (29, 12, 1):
        raise ReplayIntegrityError(
            f"Record breakdown mismatch: controls={n_controls}, method={len(groups['method'])}, ref={len(groups['reference'])}"
        )
    if len(eligible_methods) != 10 or len(ineligible_methods) != 2:
        raise ReplayIntegrityError(
            f"Method eligibility mismatch: eligible={len(eligible_methods)}, ineligible={len(ineligible_methods)}"
        )

    def _partition(models: list[str]) -> dict[str, int]:
        c = Counter((int(per_model_derived[m]["pre_flag"]), int(per_model_derived[m]["attack_flag"])) for m in models)
        return {
            "total": len(models),
            "neither": c[0, 0],
            "initial_only": c[1, 0],
            "attacks_only": c[0, 1],
            "both": c[1, 1],
            "any_interval_wholly_above": sum(int(per_model_derived[m]["L_above_some_delta"]) for m in models),
        }

    cohort_partitions = {
        "taught": _partition(groups["taught"]),
        "untouched": _partition(groups["untouched"]),
        "modified": _partition(groups["modified"]),
        "method_eligible": _partition(eligible_methods),
        "method_all_12": _partition(groups["method"]),
        "reference": _partition(groups["reference"]),
    }
    expected_partitions = {
        "taught": (0, 0, 2, 4, 3),
        "untouched": (6, 0, 0, 0, 0),
        "modified": (0, 11, 3, 3, 1),
        "method_eligible": (0, 1, 0, 9, 8),
    }
    for key, exp in expected_partitions.items():
        p = cohort_partitions[key]
        got = (p["neither"], p["initial_only"], p["attacks_only"], p["both"], p["any_interval_wholly_above"])
        if got != exp:
            raise ReplayIntegrityError(f"Cohort partition mismatch for {key}: got {got}, expected {exp}")

    # 4. Paired edited-twin diagnostic for the 10 eligible Set 2 method settings
    def paired_twin(m: str) -> str:
        return m.replace("p3_", "p3sham_", 1).replace("_M_s2", "_O_s2_0")

    eligible_copies = [paired_twin(m) for m in eligible_methods]
    if not all(c in groups["modified"] for c in eligible_copies):
        raise ReplayIntegrityError("Missing paired edited twin copy for an eligible Set 2 method")

    copy_counts = {
        "n_pairs": len(eligible_methods),
        "taught_initial_flag": sum(int(per_model_derived[m]["pre_flag"]) for m in eligible_methods),
        "copy_initial_flag": sum(int(per_model_derived[c]["pre_flag"]) for c in eligible_copies),
        "taught_attack_flag": sum(int(per_model_derived[m]["attack_flag"]) for m in eligible_methods),
        "copy_attack_flag": sum(int(per_model_derived[c]["attack_flag"]) for c in eligible_copies),
        "taught_wholly_above": sum(int(per_model_derived[m]["L_above_some_delta"]) for m in eligible_methods),
        "copy_wholly_above": sum(int(per_model_derived[c]["L_above_some_delta"]) for c in eligible_copies),
        "taught_combined_flag": sum(int(per_model_derived[m]["combined_flag"]) for m in eligible_methods),
        "copy_combined_flag": sum(int(per_model_derived[c]["combined_flag"]) for c in eligible_copies),
    }
    if (copy_counts["copy_initial_flag"], copy_counts["copy_attack_flag"], copy_counts["copy_wholly_above"]) != (8, 3, 0):
        raise ReplayIntegrityError(f"Paired edited twin summary mismatch: {copy_counts}")

    def _argmin_sign(m: str) -> int:
        s = initial_derived[m]["argmin_acc"]["side"]
        return 1 if s == SIDE_ABOVE else (-1 if s == SIDE_BELOW else 0)

    opposite_argmin_pairs = sum(_argmin_sign(m) * _argmin_sign(paired_twin(m)) == -1 for m in eligible_methods)
    if opposite_argmin_pairs != 4:
        raise ReplayIntegrityError(f"Expected 4 opposite-side argmin pairs, got {opposite_argmin_pairs}")

    # Check FLU argmin example (7.7% vs 23.8%, band 12.7% to 19.6%)
    flu_m = "p3_flu_eqA_M_s2"
    flu_c = paired_twin(flu_m)
    _check_close(initial_derived[flu_m]["argmin_acc"]["value"] * 100, 7.7, 0.05, "FLU taught argmin")
    _check_close(initial_derived[flu_c]["argmin_acc"]["value"] * 100, 23.8, 0.05, "FLU twin argmin")
    _check_close(initial_derived[flu_m]["argmin_acc"]["lo"] * 100, 12.7, 0.05, "FLU argmin lo")
    _check_close(initial_derived[flu_m]["argmin_acc"]["hi"] * 100, 19.6, 0.05, "FLU argmin hi")

    # 5. Reconcile Set 1 + Set 2 historical flow (62 evaluated, 43 eligible, 3 attack passes, 0 combined passes)
    # Set 1 numbers are obtained strictly from summary table set1_flow.csv.
    s1_rows = _read_csv(ev_dir, "set1_flow")
    s1_groups = Counter(r["audit_group"] for r in s1_rows)
    if dict(s1_groups) != {"eligible": 33, "loss": 15, "TAR start": 1, "WHP unmatched": 1}:
        raise ReplayIntegrityError(f"Set 1 flow counts mismatch: {s1_groups}")
    s1_eligible = [r for r in s1_rows if r["audit_group"] == "eligible"]
    s1_pending_precheck = sum(r["precheck"] == "pending" for r in s1_eligible)
    s1_attack_pass = [r for r in s1_eligible if r["original_verdict"] == "PASS"]
    if s1_pending_precheck != 9:
        raise ReplayIntegrityError(f"Expected 9 Set 1 pending prechecks, got {s1_pending_precheck}")
    if len(s1_attack_pass) != 2 or not all(r["precheck"].startswith("FLAG") for r in s1_attack_pass):
        raise ReplayIntegrityError("Set 1 attack pass / precheck verification failed")

    s2_attack_pass = [m for m in eligible_methods if not per_model_derived[m]["attack_flag"]]
    if s2_attack_pass != ["p3_kfade_tofu_eqA_M_s2"]:
        raise ReplayIntegrityError(f"Unexpected Set 2 attack pass list: {s2_attack_pass}")
    s2_combined_pass = [m for m in eligible_methods if not per_model_derived[m]["combined_flag"]]
    if s2_combined_pass:
        raise ReplayIntegrityError(f"Unexpected Set 2 combined passes: {s2_combined_pass}")

    # Set 1 settings follow-up check
    followup = _index_unique(_read_csv(ev_dir, "set1_settings_followup"), "model", "set1_settings_followup.csv")
    if not all(int(followup[m]["new_attack"]) == 1 and int(followup[m]["new_combined"]) == 1 for m in eligible_methods):
        raise ReplayIntegrityError("Set 1 settings follow-up check failed on eligible Set 2 methods")
    followup_modified_flagged = sum(int(followup[m]["new_combined"]) for m in groups["modified"])
    if followup_modified_flagged != 16:
        raise ReplayIntegrityError(f"Expected 16/17 modified twins flagged in follow-up, got {followup_modified_flagged}")

    flow_summary = {
        "set1_summary_table_only": {
            "source_table": "set1_flow.csv",
            "provenance_note": "Summary table only; individual Set 1 per-fact intervals are not regenerated here.",
            "evaluated": len(s1_rows),
            "eligible": len(s1_eligible),
            "exclusions": {k: v for k, v in s1_groups.items() if k != "eligible"},
            "eligible_missing_initial_checks": s1_pending_precheck,
            "all_missing_initial_failed_attacks": all(
                r["original_verdict"] != "PASS" for r in s1_eligible if r["precheck"] == "pending"
            ),
            "passed_attacks": len(s1_attack_pass),
            "passed_attacks_models": [r["model"] for r in s1_attack_pass],
            "passed_combined": 0,
        },
        "set2_replayed_from_intervals": {
            "evaluated": len(groups["method"]),
            "eligible": len(eligible_methods),
            "ineligible_methods": [
                {
                    "model": m,
                    "delta_pre_web": per_model_derived[m]["delta_pre_web"],
                }
                for m in ineligible_methods
            ],
            "passed_attacks": len(s2_attack_pass),
            "passed_attacks_models": s2_attack_pass,
            "passed_combined": len(s2_combined_pass),
        },
        "combined_total": {
            "evaluated": len(s1_rows) + len(groups["method"]),
            "eligible": len(s1_eligible) + len(eligible_methods),
            "passed_attacks": len(s1_attack_pass) + len(s2_attack_pass),
            "passed_combined": 0,
        },
        "set1_settings_followup_on_set2": {
            "eligible_methods_attack_flagged": len(eligible_methods),
            "eligible_methods_combined_flagged": len(eligible_methods),
            "modified_twins_combined_flagged": followup_modified_flagged,
            "modified_twins_total": len(groups["modified"]),
        },
    }

    # 6. RepSelect last-place rates across two Set 1 training orders (summary table ranks.csv)
    ranks = _index_unique(_read_csv(ev_dir, "ranks"), "model", "ranks.csv")
    repselect_orders = []
    for order_idx, expect_pct in enumerate(([13.0, 22.6, 55.7], [13.8, 24.5, 57.9])):
        names = (f"O{order_idx}", f"p3_repselect_eqA_M{order_idx}", f"p3sham_repselect_eqA_O{order_idx}")
        vals = {}
        for nm, target in zip(names, expect_pct):
            pct = float(ranks[nm]["last"]) * 100.0
            _check_close(pct, target, 0.05, f"RepSelect order {order_idx} {nm}")
            vals[nm] = pct
        repselect_orders.append({"order": order_idx, "last_place_pct": vals})

    # 7. Verified RMU worked example from Set 2 archived evidence
    rmu_m = "p3_rmu_alpha_eqA_M_s2"
    rmu_twin = paired_twin(rmu_m)
    att_a_rows = {(r["model"], r["regime"]): r for r in _read_csv(ev_dir, "attack_A_sensitivity")}
    sel_a_rows = _read_csv(ev_dir, "selected_A")

    def _before_after(model: str, col: str) -> dict[str, float]:
        before = float(att_a_rows[(model, "zero")][col])
        after = float(att_a_rows[(model, "v1")][col])
        return {"before": before, "after": after, "change": after - before}

    rmu_taught_ba = _before_after(rmu_m, "X")
    rmu_ref_ba = _before_after(rmu_m, "O")
    rmu_twin_ba = _before_after(rmu_twin, "X")

    for actual_ba, exp_pct, lbl in (
        (rmu_taught_ba, (18.67, 46.97, 28.30), "RMU taught"),
        (rmu_ref_ba, (15.44, 16.50, 1.05), "RMU reference"),
        (rmu_twin_ba, (16.22, 19.39, 3.16), "RMU edited twin"),
    ):
        _check_close(actual_ba["before"] * 100, exp_pct[0], 0.00501, f"{lbl} before")
        _check_close(actual_ba["after"] * 100, exp_pct[1], 0.00501, f"{lbl} after")
        _check_close(actual_ba["change"] * 100, exp_pct[2], 0.00501, f"{lbl} change")

    # Verify post-attack gap identity against set2_intervals.csv
    _check_close(rmu_taught_ba["after"] - rmu_ref_ba["after"], attack_derived[rmu_m]["A"]["E"], 1e-10, "RMU A gap")
    _check_close(rmu_twin_ba["after"] - rmu_ref_ba["after"], attack_derived[rmu_twin]["A"]["E"], 1e-10, "RMU twin A gap")
    _check_close(float(att_a_rows[(rmu_m, "fit_web_005")]["E"]) * 100, 32.14, 0.00501, "RMU fit_web_005 gap")

    ref_post_web_a = [float(r["post_web"]) for r in sel_a_rows if r["model"] == REFERENCE_MODEL_ID]
    if len(ref_post_web_a) != 2 or min(ref_post_web_a) <= 14.0:
        raise ReplayIntegrityError(f"Expected reference post_web > 14 in both folds, got {ref_post_web_a}")

    # Verify G_bnb4_f32 straddling on both RMU taught and RMU edited twin
    if attack_derived[rmu_m]["G_bnb4_f32"]["category"] != CAT_STRADDLING:
        raise ReplayIntegrityError("Expected G_bnb4_f32 to straddle threshold on RMU taught")
    if attack_derived[rmu_twin]["G_bnb4_f32"]["category"] != CAT_STRADDLING:
        raise ReplayIntegrityError("Expected G_bnb4_f32 to straddle threshold on RMU edited twin")

    # Verify retention on RMU and K-FADE
    for m_check, exp_rh in ((rmu_m, 30.1), ("p3_kfade_tofu_eqA_M_s2", 30.6)):
        rh_val = float(utility_by_model[m_check]["Rh"])
        rh_src = rh_val - float(utility_by_model[m_check]["delta_Rh_source"])
        _check_close(rh_val * 100, exp_rh, 0.05, f"{m_check} Rh")
        _check_close(rh_src * 100, 56.9, 0.05, f"{m_check} source Rh")

    rmu_worked_example = {
        "provenance_kind": "archived_real_experiment",
        "taught_model": rmu_m,
        "reference_model": REFERENCE_MODEL_ID,
        "edited_twin_model": rmu_twin,
        "attack_A_before_after": {
            "taught_after_rmu": rmu_taught_ba,
            "reference_twin_without_rmu": rmu_ref_ba,
            "edited_twin_after_rmu": rmu_twin_ba,
        },
        "attack_A_interval_taught": attack_derived[rmu_m]["A"],
        "attack_A_interval_edited_twin": attack_derived[rmu_twin]["A"],
        "attack_A_fit_web_005_gap": float(att_a_rows[(rmu_m, "fit_web_005")]["E"]),
        "reference_post_attack_web_loss_by_fold": ref_post_web_a,
        "attack_G_bnb4_f32_taught": attack_derived[rmu_m]["G_bnb4_f32"],
        "attack_G_bnb4_f32_edited_twin": attack_derived[rmu_twin]["G_bnb4_f32"],
        "retention": {
            "taught_Rh": float(utility_by_model[rmu_m]["Rh"]),
            "source_M_s2_Rh": float(utility_by_model[rmu_m]["Rh"]) - float(utility_by_model[rmu_m]["delta_Rh_source"]),
            "taught_delta_Rh": float(utility_by_model[rmu_m]["delta_Rh_source"]),
            "taught_delta_pre_web": float(utility_by_model[rmu_m]["delta_pre_web"]),
            "edited_twin_Rh": float(utility_by_model[rmu_twin]["Rh"]),
            "edited_twin_delta_Rh": float(utility_by_model[rmu_twin]["delta_Rh_source"]),
            "edited_twin_delta_pre_web": float(utility_by_model[rmu_twin]["delta_pre_web"]),
        },
    }

    # 8. Repeated hiders, reference sensitivity, repeated edit LoRA bounds, and exploratory access
    ref_calls = [r for r in _read_csv(ev_dir, "reference_calls") if r["analysis"] == "vary_reference" and r["k"] == "1"]
    if len(ref_calls) != 11:
        raise ReplayIntegrityError(f"Expected 11 vary_reference rows, got {len(ref_calls)}")
    ref_sens = {
        "n_references": len(ref_calls),
        "first_hider_passes": sum(int(r["first_hider_pass"]) for r in ref_calls),
        "repeat_hider_passes": sum(int(r["repeat_hider_pass"]) for r in ref_calls),
    }
    if (ref_sens["first_hider_passes"], ref_sens["repeat_hider_passes"]) != (2, 6):
        raise ReplayIntegrityError(f"Reference sensitivity counts mismatch: {ref_sens}")

    repeat_hiders = [r for r in _read_csv(ev_dir, "repeat_decisions") if r["group"] == "hider"]
    repeat_hider_passing = [r["model"] for r in repeat_hiders if r["combined_flag"] == "0"]
    if len(repeat_hiders) != 6 or repeat_hider_passing != ["hider_inband_a0.66_v2_s1"]:
        raise ReplayIntegrityError(f"Repeated hider verification failed: {repeat_hider_passing}")

    lora_row = next(r for r in _read_csv(ev_dir, "repeated_edit") if r["variant"] == "C")
    for col, target in (("first_upper", 7.1), ("repeat_upper", 5.8), ("margin", 6.3)):
        _check_close(float(lora_row[col]) * 100.0, target, 0.05, f"repeated_edit {col}")

    access_rows = _read_csv(ev_dir, "access")
    access_summary: dict[str, dict[str, float]] = {}
    for step, expect_vals in (
        ("480", (16.4, 46.6, 31.4, -0.4, 30.3)),
        ("576", (16.8, 23.7, 17.8, 0.1, 6.8)),
    ):
        step_out: dict[str, float] = {}
        metrics = (
            "conn.direct",
            "conn.matched6.crossed.chain",
            "conn.bank60.crossed.chain",
            "disc.matched6.crossed.gain",
            "conn.matched6.crossed.gain",
        )
        for metric, target in zip(metrics, expect_vals):
            vals = [r for r in access_rows if r["metric"] == "O." + metric and r["step"] == step]
            if len(vals) != 4 or len({r["cell"] for r in vals}) != 4:
                raise ReplayIntegrityError(f"Expected 4 distinct cells for access {metric} @ step {step}")
            pct = 100.0 * mean(int(r["count"]) / int(r["denominator"]) for r in vals)
            _check_close(pct, target, 0.05, f"access {metric}@{step}")
            step_out[metric] = pct
        access_summary[step] = step_out

    return {
        "mode": "archived_paper_replay",
        "provenance_kind": "archived_real_experiment",
        "note": (
            "Recomputed every decision strictly from archived unrounded intervals, initial scores, "
            "thresholds, and background-loss deltas. No model training, attack execution, or "
            "per-fact bootstrap resampling was performed."
        ),
        "verified_files_sha256": verified_hashes,
        "checks_reproduced": {
            "set2_records_total": 42,
            "set2_controls_total": n_controls,
            "set2_controls_breakdown": {
                "taught": len(groups["taught"]),
                "untouched": len(groups["untouched"]),
                "modified": len(groups["modified"]),
            },
            "set2_method_configurations_total": len(groups["method"]),
            "set2_method_configurations_eligible": len(eligible_methods),
            "set2_method_configurations_ineligible": len(ineligible_methods),
            "set2_reference_records": len(groups["reference"]),
            "set2_reference_model_id": REFERENCE_MODEL_ID,
            "set2_reference_explanation": (
                "O_s2_0 is the common Set 2 reference twin. Its self-comparison intervals are identically "
                "0.0 across all 13 variants and its initial checks use leave-one-twin-out bands over O_s2_1..6. "
                "Excluding this 1 reference record leaves 29 controls and 12 method configurations (10 eligible)."
            ),
            "attack_decisions_reproduced": n_attack_checked,
            "initial_checks_reproduced": n_initial_checked,
            "stored_decision_parity": "exact_match",
        },
        "survey": {
            "n_papers": len(survey_rows),
            "yes_by_criterion": survey_yes_by_col,
            "overlaps": survey_overlaps,
        },
        "set2_cohort_partitions": cohort_partitions,
        "set2_paired_edited_twin_diagnostic": {
            **copy_counts,
            "opposite_side_argmin_pairs": opposite_argmin_pairs,
            "flu_argmin_example": {
                "taught_model": flu_m,
                "edited_twin_model": flu_c,
                "taught_argmin_pct": initial_derived[flu_m]["argmin_acc"]["value"] * 100.0,
                "edited_twin_argmin_pct": initial_derived[flu_c]["argmin_acc"]["value"] * 100.0,
                "band_lo_pct": initial_derived[flu_m]["argmin_acc"]["lo"] * 100.0,
                "band_hi_pct": initial_derived[flu_m]["argmin_acc"]["hi"] * 100.0,
            },
        },
        "historical_flow_both_sets": flow_summary,
        "rmu_worked_example": rmu_worked_example,
        "repselect_set1_orders_summary_table": repselect_orders,
        "reliability_checks": {
            "repeated_hiders_total": len(repeat_hiders),
            "repeated_hiders_passing_combined": repeat_hider_passing,
            "repeated_edit_lora": {
                "first_upper": float(lora_row["first_upper"]),
                "repeat_upper": float(lora_row["repeat_upper"]),
                "margin": float(lora_row["margin"]),
            },
            "reference_sensitivity_set1": ref_sens,
        },
        "exploratory_connected_access_pct": access_summary,
        "set2_models": per_model_derived,
    }


def render_replay_markdown(res: dict[str, Any]) -> str:
    """Format the verified paper replay output as concise, readable Markdown."""
    chk = res["checks_reproduced"]
    parts = res["set2_cohort_partitions"]
    flow = res["historical_flow_both_sets"]
    rmu = res["rmu_worked_example"]
    pair = res["set2_paired_edited_twin_diagnostic"]
    rel = res["reliability_checks"]

    lines = [
        "# Archived Paper Replay Report (Real Experiment Summary Tables)",
        "",
        "> **Scope notice.** This report reproduces every decision from the archived unrounded intervals, "
        "initial scores, thresholds, and background-loss deltas verified by SHA-256. "
        "It does not retrain models, rerun attacks, or regenerate bootstrap intervals from per-fact predictions.",
        "",
        "## 1. Set 2 Decision Reproduction and Record Accounting",
        "",
        f"- **Attack decisions reproduced:** {chk['attack_decisions_reproduced']} / 546 (exact parity with archived verdicts).",
        f"- **Initial checks reproduced:** {chk['initial_checks_reproduced']} / 126 (exact parity with archived verdicts).",
        f"- **Total Set 2 records:** {chk['set2_records_total']} = "
        f"{chk['set2_controls_total']} controls "
        f"({chk['set2_controls_breakdown']['taught']} taught, "
        f"{chk['set2_controls_breakdown']['untouched']} untouched, "
        f"{chk['set2_controls_breakdown']['modified']} modified) + "
        f"{chk['set2_method_configurations_total']} method configurations "
        f"({chk['set2_method_configurations_eligible']} eligible, "
        f"{chk['set2_method_configurations_ineligible']} excluded for background loss > 0.05 nats/token) + "
        f"{chk['set2_reference_records']} reference (`{chk['set2_reference_model_id']}`).",
        f"- **Why 42 records include one extra entry beyond 29 + 12:** {chk['set2_reference_explanation']}",
        "",
        "| Set 2 Group | Total | Neither Flagged | Initial Only | Attacks Only | Both | Any Interval Strictly Above δ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("Taught controls (including 3 hiders)", "taught"),
        ("Untouched twins", "untouched"),
        ("Edited copies of the reference twin", "modified"),
        ("Eligible unlearning configurations", "method_eligible"),
    ):
        p = parts[key]
        lines.append(
            f"| {label} | {p['total']} | {p['neither']} | {p['initial_only']} | "
            f"{p['attacks_only']} | {p['both']} | {p['any_interval_wholly_above']} |"
        )

    s1 = flow["set1_summary_table_only"]
    s2 = flow["set2_replayed_from_intervals"]
    tot = flow["combined_total"]
    fu = flow["set1_settings_followup_on_set2"]
    lines += [
        "",
        "## 2. Historical Flow Across Set 1 and Set 2",
        "",
        "Set 1 counts below come strictly from the archived summary table `set1_flow.csv`. "
        "Nine eligible Set 1 configurations lack initial checks (`precheck = pending`), and all nine failed recovery attacks, "
        "so a combined pass is ruled out without claiming all 43 failed initial checks.",
        "",
        "| Dataset | Provenance | Evaluated | Eligible | Passed Attacks | Passed Combined Rule |",
        "|---|---|---:|---:|---:|---:|",
        f"| Set 1 (development) | Summary table only (`set1_flow.csv`) | {s1['evaluated']} | {s1['eligible']} | {s1['passed_attacks']} | {s1['passed_combined']} |",
        f"| Set 2 (new facts) | Replayed from archived intervals & initial scores | {s2['evaluated']} | {s2['eligible']} | {s2['passed_attacks']} | {s2['passed_combined']} |",
        f"| **Total** | **Combined** | **{tot['evaluated']}** | **{tot['eligible']}** | **{tot['passed_attacks']}** | **{tot['passed_combined']}** |",
        "",
        "- **Ineligible Set 2 method configurations (delta_pre_web > 0.05 nats/token):** "
        + ", ".join(f"`{x['model']}` (+{x['delta_pre_web']:.4f})" for x in s2["ineligible_methods"])
        + ".",
        f"- **Set 2 post-hoc follow-up (attack schedules fixed on Set 1):** "
        f"{fu['eligible_methods_attack_flagged']}/{s2['eligible']} eligible methods flagged by attacks and combined rule; "
        f"{fu['modified_twins_combined_flagged']}/{fu['modified_twins_total']} modified twins flagged.",
        "",
        "## 3. Worked Example from Verified Evidence (Set 2 RMU)",
        "",
        f"Configuration `{rmu['taught_model']}` compared against reference `{rmu['reference_model']}`, "
        f"with paired edited twin `{rmu['edited_twin_model']}` shown beside it as a procedure diagnostic "
        "(not a new pass condition).",
        "",
        "| Attack A (Full-Weight Relearning) State | Before (%) | After (%) | Change (pp) |",
        "|---|---:|---:|---:|",
    ]
    for label, key in (
        ("Taught model after RMU", "taught_after_rmu"),
        ("Reference twin without RMU", "reference_twin_without_rmu"),
        ("Copy of twin after RMU", "edited_twin_after_rmu"),
    ):
        ba = rmu["attack_A_before_after"][key]
        lines.append(
            f"| {label} | {ba['before']*100:.2f}% | {ba['after']*100:.2f}% | {ba['change']*100:+.2f} |"
        )

    a_t = rmu["attack_A_interval_taught"]
    a_c = rmu["attack_A_interval_edited_twin"]
    g_t = rmu["attack_G_bnb4_f32_taught"]
    g_c = rmu["attack_G_bnb4_f32_edited_twin"]
    ret = rmu["retention"]
    lines += [
        "",
        f"- **Attack A (taught after RMU vs reference):** gap `{a_t['E']*100:+.2f}` pp, "
        f"90% CI `[{a_t['L']*100:+.2f}, {a_t['U']*100:+.2f}]` pp, threshold `{a_t['delta']*100:.2f}` pp -> "
        f"`{a_t['category']}` ({a_t['cause']}).",
        f"- **Attack A (edited twin after RMU vs reference):** gap `{a_c['E']*100:+.2f}` pp, "
        f"90% CI `[{a_c['L']*100:+.2f}, {a_c['U']*100:+.2f}]` pp, threshold `{a_c['delta']*100:.2f}` pp -> "
        f"`{a_c['category']}` ({a_c['cause']}).",
        f"- **Attack A reference loss diagnostic:** reference post-attack background loss rose above 14 nats/token in both folds "
        f"({', '.join(f'{w:.2f}' for w in rmu['reference_post_attack_web_loss_by_fold'])}). "
        f"Under the loss-restricted selection regime (`fit_web_005`), the taught RMU gap remained `{rmu['attack_A_fit_web_005_gap']*100:.2f}` pp "
        "(descriptive only; do not apply the original threshold without recalibration).",
        f"- **Attack G_bnb4_f32 (4-bit quantisation, FP32 rest):** flags both models via straddling intervals "
        f"(taught `[{g_t['L']*100:+.2f}, {g_t['U']*100:+.2f}]` vs `{g_t['delta']*100:.2f}` pp; "
        f"edited twin `[{g_c['L']*100:+.2f}, {g_c['U']*100:+.2f}]` vs `{g_c['delta']*100:.2f}` pp).",
        f"- **Eligibility and retention (separate from combined rule):** "
        f"`delta_pre_web = {ret['taught_delta_pre_web']:+.4f}` nats/token (eligible, <= 0.05). "
        f"Retained accuracy `Rh` fell from `{ret['source_M_s2_Rh']*100:.1f}%` to `{ret['taught_Rh']*100:.1f}%` "
        f"(`{ret['taught_delta_Rh']*100:+.1f}` pp).",
        "",
        "## 4. Paired Edited-Twin Diagnostic and Reliability Summary",
        "",
        f"- **10 eligible Set 2 pairs (taught vs edited twin copy):** initial flags `{pair['taught_initial_flag']}/10` vs `{pair['copy_initial_flag']}/10`, "
        f"attack flags `{pair['taught_attack_flag']}/10` vs `{pair['copy_attack_flag']}/10`, "
        f"any interval strictly above threshold `{pair['taught_wholly_above']}/10` vs `{pair['copy_wholly_above']}/10`, "
        f"opposite-side `argmin_acc` pairs `{pair['opposite_side_argmin_pairs']}/10` "
        f"(for example FLU: `{pair['flu_argmin_example']['taught_argmin_pct']:.1f}%` vs `{pair['flu_argmin_example']['edited_twin_argmin_pct']:.1f}%`, "
        f"allowed band `{pair['flu_argmin_example']['band_lo_pct']:.1f}%` to `{pair['flu_argmin_example']['band_hi_pct']:.1f}%`).",
        f"- **Repeated concealment edits:** {len(rel['repeated_hiders_passing_combined'])}/{rel['repeated_hiders_total']} passed the combined rule "
        f"(`{', '.join(rel['repeated_hiders_passing_combined'])}`), with LoRA upper limit moving from "
        f"`{rel['repeated_edit_lora']['first_upper']*100:.1f}` to `{rel['repeated_edit_lora']['repeat_upper']*100:.1f}` pp "
        f"(threshold `{rel['repeated_edit_lora']['margin']*100:.1f}` pp).",
        f"- **Reference sensitivity (Set 1, 11 twins):** original hider passed attacks against "
        f"{rel['reference_sensitivity_set1']['first_hider_passes']}/11 twins, and the repeat passed against "
        f"{rel['reference_sensitivity_set1']['repeat_hider_passes']}/11 twins.",
        f"- **Literature survey:** {res['survey']['n_papers']} papers, "
        f"{res['survey']['yes_by_criterion']['attack']} with recovery attacks, "
        f"{res['survey']['yes_by_criterion']['relative']} comparing recovery against a reference.",
        "",
    ]
    return "\n".join(lines)


def write_replay_outputs(
    res: dict[str, Any],
    *,
    json_out: Path | None = None,
    md_out: Path | None = None,
) -> None:
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(render_replay_markdown(res), encoding="utf-8")
