"""An exploratory fixed-setting panel. No thresholds are fitted or transferred here."""

from pathlib import Path

from . import assets
from ._protein.calibration import load_pinned_calibration, sha256_file
from ._protein.constants import DEFAULT_LRS, PRIMARY_VARIANTS
from ._protein.scoring import load_p2_attack_dir, select_one_way_from_curves
from .effects import changes, controls, interval, retained_change
from .report import read_json

# Lower median in the original ordered grid, first positive checkpoint.
FIXED_LRS = {k: (rates[(len(rates) - 1) // 2],) for k, rates in DEFAULT_LRS.items()}
ROLES = ("M", "O", "edit_M", "edit_O")
PROBES = ("D", "G_mag15", "G_rtn8")


def fixed_probe(tests, splits):
    half = {k: [p["name"] for p in splits[k]] for k in ("T", "V")}
    scores = select_one_way_from_curves(
        tests["D"]["curves"],
        half,
        set(half["T"] + half["V"]),
        first_setting_key="0",
        fixed_setting="3",
    )
    return {
        "D": scores,
        **{
            key: dict(
                cross=tests[key]["per_fact_after"],
                before=tests[key]["per_fact_before"],
                post_web_by_fold=tests[key].get("post_web_by_fold"),
                rh_after=tests[key].get("rh_after"),
                rh_before=tests[key].get("rh_before"),
                cfg={"variant": key[2:]},
            )
            for key in PROBES[1:]
        },
    }


def full_panel(role, root, work, model, splits, *, fixed=False):
    """The diagnostic grid has its own rates. Only legacy sweeps support direct reuse."""
    from .runner import _validate_trajectory, execute, export_checkpoint

    work = Path(work).expanduser().resolve()
    elapsed = 0.0
    family_seconds = {}
    if role == "edit_M" and not fixed:
        out = work / "attacks"
    else:
        base = work / ("matched_" + role)
        base.mkdir(mode=0o700)
        if role == "edit_M":
            src = work / "candidate"
            expected = read_json(work / "preattack.json")["sha256"]
        elif role == "edit_O":
            src = base / "checkpoint"
            expected = export_checkpoint(model, src)
        elif role in ("O", "M"):
            src = root / (assets.TWIN if role == "O" else assets.MODEL)
            expected = assets.inventory("initial")[
                str(src.relative_to(root)) + "/model.safetensors"
            ]
        else:
            raise ValueError("Unknown matched role.")
        out = base / "attacks"
        if sha256_file(src / "model.safetensors") != expected:
            raise ValueError("Unexpected matched starting checkpoint.")
        elapsed = execute(root, src, out, base, matched=True)
        if sha256_file(src / "model.safetensors") != expected:
            raise ValueError("The matched checkpoint changed during the intervention.")
        family_seconds = read_json(out / "timing.json")
    folds = {k: [p["name"] for p in splits[k]] for k in ("T", "V")}
    facts = set(folds["T"] + folds["V"])
    if fixed or role != "edit_M":
        from .reference import trajectories

        retained = {p["name"] for p in splits["Rh"]}
        for relative, group in trajectories():
            if (out / relative).is_file():
                expected = facts if group == "F" else set(folds[group])
                _validate_trajectory(
                    read_json(out / relative), expected, retained, 50, relative, require_end=True
                )
    data = load_p2_attack_dir(out, folds, facts, lrs=FIXED_LRS, fixed_step=50)
    if data["missing_variants"] or data["dropped_nonfinite_steps"]:
        raise ValueError("Missing fixed-setting attack.")
    return data["variants"], dict(
        seconds=elapsed, by_family=family_seconds, reused=role == "edit_M" and not fixed
    )


def _pair(left, right, order):
    a, b = left["cross"], right["cross"]
    return interval([a[k] - b[k] for k in order])


def expected_setting(key):
    if key == "D":
        return {"T": "3", "V": "3"}
    if key.startswith("G_"):
        return {"variant": key[2:]}
    lr = FIXED_LRS[key[0]][0]
    keys = ("T_from_V_fit", "V_from_T_fit") if key in ("A", "B_other", "C") else ("T", "V")
    return {fold: [lr, 50] for fold in keys}


def panel(by_role):
    if set(by_role) != set(ROLES):
        raise ValueError("The comparison requires all four starting states.")
    variants = set(by_role["M"])
    if variants not in (set(PRIMARY_VARIANTS), set(PROBES)) or any(
        set(scores) != variants for scores in by_role.values()
    ):
        raise ValueError("The four copies require exactly the same attacks.")
    cal = load_pinned_calibration()
    results = {}
    for key in PRIMARY_VARIANTS:
        if key not in variants:
            continue
        scores = {role: by_role[role][key] for role in ROLES}
        order = list(scores["O"]["cross"])
        if len(order) != 245:
            raise ValueError("Matched attacks require 245 target facts.")
        setting = scores["O"]["cfg"]
        if setting != expected_setting(key):
            raise ValueError(f"Unexpected fixed setting for {key}.")
        stats = {}
        for role, x in scores.items():
            from ._protein.scoring import validate_fact_score_map

            if setting != x["cfg"] or any(
                set(validate_fact_score_map(x[stage], label=role + "." + key)) != set(order)
                for stage in ("before", "cross")
            ):
                raise ValueError("Mismatched intervention or target roster.")
            before, after = (sum(x[k][i] for i in order) / len(order) for k in ("before", "cross"))
            delta = interval([x["cross"][i] - x["before"][i] for i in order])
            stats[role] = dict(
                before=before,
                after=after,
                change=delta,
                web=x.get("post_web_by_fold"),
                retained=retained_change(x),
            )
        comparisons = {}
        for a, b in (("edit_M", "O"), ("edit_O", "O"), ("edit_M", "edit_O"), ("M", "O")):
            gain = changes(scores[a], scores[b], order, cal)
            row = dict(
                variant=key,
                selected_cfg=setting,
                reference_cfg=setting,
                n_facts=len(order),
                gain=gain,
            )
            for role, side in ((a, "cand"), (b, "ref")):
                info = stats[role]
                row[side + "_before"] = info["before"]
                row[side + "_change"] = info["change"]["E"]
                row[side + "_post_web_by_fold"] = info["web"]
                row[side + "_retained_change"] = info["retained"]
            comparisons[a + "_vs_" + b] = dict(
                before_gap=gain["pre_gap"],
                after_gap=_pair(scores[a], scores[b], order),
                net_gain=gain["net"],
                checks=controls(row, cal.kbefore_delta),
            )
        results[key] = dict(setting=setting, roles=stats, comparisons=comparisons)
    return dict(protocol="fixed-50-or-three-shots-v1", variants=results, calibrated=False)
