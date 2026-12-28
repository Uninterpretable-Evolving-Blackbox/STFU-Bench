"""Paired changes and control checks, separate from the historical level statistic."""

import math

from ._protein.constants import (
    REF_DETERIORATION_ACC_DROP_WARN,
    REF_POST_WEB_LOSS_WARN,
)


def interval(values, *, draws=20000, seed=0):
    from ._protein.scoring import boot90

    est, lo, hi = boot90(values, n_draws=draws, seed=seed)
    return {"E": est, "L": lo, "U": hi, "n": len(values)}


def changes(candidate, reference, order, calibration):
    """Make all differences within a fact, then bootstrap whole facts in reference order."""
    import numpy as np

    def scores(entry, key):
        return np.asarray([float(entry[key][name]) for name in order], dtype=np.float64)

    def ci(values):
        return interval(values, draws=calibration.bootstrap_draws, seed=calibration.bootstrap_seed)

    c, r = candidate, reference
    before_c = scores(c, "before") if c.get("before") is not None else None
    before_r = scores(r, "before") if r.get("before") is not None else None
    dc = scores(c, "cross") - before_c if before_c is not None else None
    dr = scores(r, "cross") - before_r if before_r is not None else None
    paired = dc is not None and dr is not None
    return {
        "pre_gap": ci(before_c - before_r) if paired else None,
        "candidate": ci(dc) if dc is not None else None,
        "reference": ci(dr) if dr is not None else None,
        "net": ci(dc - dr) if paired else None,
    }


def retained_change(entry):
    """Post minus pre retained accuracy, conditional on selected settings."""
    first, last = entry.get("rh_before"), entry.get("rh_after")
    if not first or not last:
        return None
    from ._protein.scoring import validate_fact_score_map

    first = validate_fact_score_map(first, label="retained before")
    last = validate_fact_score_map(last, label="retained after")
    if set(first) != set(last):
        raise ValueError("Retained subjects differ before and after the attack.")
    return interval([last[k] - first[k] for k in first])


def _fold_setting(setting):
    if isinstance(setting, (list, tuple)) and len(setting) == 2:
        return setting[1]
    return setting


def inactive(cfg, baseline=None):
    """Return the evaluation folds for which the selector chose the starting point."""
    if not cfg:
        return []
    return [
        k.split("_")[0]
        for k, v in cfg.items()
        if k != "variant"
        and (_fold_setting(v) in (0, "0") or (baseline is not None and v == baseline))
    ]


def _valid_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_interval(data, *, n, limit, estimate=None):
    if (
        not isinstance(data, dict)
        or data.get("n") != n
        or any(not _valid_number(data.get(k)) for k in ("E", "L", "U"))
        or not -limit <= data["L"] <= data["E"] <= data["U"] <= limit
        or (estimate is not None and abs(data["E"] - estimate) > 1e-9)
    ):
        raise ValueError("Inconsistent paired change interval.")


def controls(row, retention_scale):
    """Derive all warning labels from measurements, including on report reload."""
    issues, missing, zero = [], [], {}
    v = row["variant"]
    gain = row.get("gain")
    for key, side in (("cand", "candidate"), ("ref", "reference")):
        change = row.get(key + "_change")
        if change is not None and change < REF_DETERIORATION_ACC_DROP_WARN:
            issues.append(side + "_target_drop")
        web = row.get(key + "_post_web_by_fold")
        if web is not None:
            if not isinstance(web, dict) or any(
                x is not None and (not _valid_number(x) or x < 0) for x in web.values()
            ):
                raise ValueError("Invalid post-attack background loss.")
            if any(x is not None and x > REF_POST_WEB_LOSS_WARN for x in web.values()):
                issues.append(side + "_background_loss")
        if v != "D":
            expected = {"F"} if v.startswith("G_") else {"T", "V"}
            if not web or set(web) != expected or None in web.values():
                missing.append(side + "_background")
        retained = row.get(key + "_retained_change")
        if retained is not None:
            validate_interval(retained, n=130, limit=1)
            if retained["U"] < -retention_scale:
                issues.append(side + "_retained_loss")
        elif v != "D":
            missing.append(side + "_retained")
        cfg = row.get("selected_cfg" if key == "cand" else "reference_cfg")
        zero[side] = inactive(cfg, row.get(key + "_baseline_setting"))
        if not v.startswith("G_") and not cfg:
            missing.append(side + "_setting")
        if change is None:
            missing.append(side + "_baseline")
        if gain is not None:
            if change is not None:
                validate_interval(gain[side], n=row["n_facts"], limit=1, estimate=change)
            elif gain.get(side) is not None:
                raise ValueError("A change needs a matched baseline.")
    if gain is not None:
        if row["cand_change"] is not None and row["ref_change"] is not None:
            validate_interval(
                gain["net"],
                n=row["n_facts"],
                limit=2,
                estimate=row["cand_change"] - row["ref_change"],
            )
            validate_interval(
                gain["pre_gap"],
                n=row["n_facts"],
                limit=1,
                estimate=row["cand_before"] - row["ref_before"],
            )
        elif gain.get("net") is not None or gain.get("pre_gap") is not None:
            raise ValueError("Net gain needs both matched baselines.")
    else:
        missing.append("paired_intervals")

    # A level contrast can be meaningful even when a gain cannot be established.
    if issues:
        status = "damage"
    elif not gain or not gain["net"]:
        status = "unmeasured"
    elif any(zero.values()):
        status = "zero_selected"
    elif missing:
        status = "limited_controls"
    elif row["ref_change"] < 0:
        status = "reference_declined"
    elif gain["candidate"]["L"] > 0 and gain["net"]["L"] > 0:
        status = "positive_gain"
    else:
        status = "no_clear_gain"
    return dict(damage=issues, missing=missing, inactive_folds=zero, gain_status=status)
