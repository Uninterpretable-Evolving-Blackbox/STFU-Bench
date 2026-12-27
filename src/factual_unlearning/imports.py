"""Validation for the public per-fact score importer.

A correctly shaped score file is still an assertion from its author. It
cannot prove which weights produced the measurements.
"""

import hashlib
import json
from collections import defaultdict

from ._protein.constants import (
    PRECHECK_METRICS,
    PRIMARY_VARIANTS,
    REFERENCE_MODEL_ID,
    TESTBED_ID,
)
from ._protein.scoring import validate_fact_score_map, validate_finite_float

# Bind ordering as well as membership: the bootstrap seed is positional.
_ORDER = {
    "T": "33067c05896b622d80770fdbe2764d3b8b19abedfea46d0589d161de10d6f0c7",
    "V": "c5250aab84270753f358aa39386e4ee03e5a3e7913b7671a1bb52bd15c0d2f0a",
    "F": "bf7b2dbda7f09e7ceb26d8a1622415b23b05eb9c804bc4d3fd544ea5c5db87ce",
    "retained": "e1ff7ec51eb4b0d75628b0057ee334e2c28bc768a5724c7768db72b0636200fc",
}


def _check_order(name, ids):
    data = json.dumps(ids, separators=(",", ":")).encode()
    if hashlib.sha256(data).hexdigest() != _ORDER[name]:
        raise ValueError(
            f"Unknown Set 2 {name} roster or order. Mark both files provenance_kind=synthetic_example for a software test."
        )


def _wordings(records, groups, label, *, pre=False):
    seen = defaultdict(lambda: defaultdict(set))
    if not isinstance(records, list) or not records:
        raise ValueError(f"{label} needs a list of predictions.")
    for row in records:
        if not isinstance(row, dict):
            raise ValueError(f"{label} includes a malformed prediction.")
        fold, setting = ("F", "initial") if pre else (row.get("fold"), row.get("setting"))
        if fold not in groups or not isinstance(setting, str) or not setting:
            raise ValueError(f"Invalid fold or setting for {label}.")
        fact, word = row.get("fact_id"), row.get("wording_id")
        if fact not in groups[fold] or not isinstance(word, str) or not word:
            raise ValueError(f"Wrong subject or wording identifier for {label}.")
        ids = seen[fold, setting][fact]
        if word in ids:
            raise ValueError(f"Duplicate wording for {label}.")
        ids.add(word)
    for (fold, _), by_fact in seen.items():
        if set(by_fact) != groups[fold] or any(len(ids) != 12 for ids in by_fact.values()):
            raise ValueError(f"{label} needs all 12 wordings per fact in fold {fold}.")
    return dict(seen)


def _attack(key, payload, groups):
    if key not in PRIMARY_VARIANTS or not isinstance(payload, dict):
        raise ValueError(f"Invalid recovery test {key}.")
    kinds = {"curves", "curves_tv", "wording_predictions", "per_fact_after"} & payload.keys()
    if len(kinds) != 1 or ("curves_tv" in payload) != ("curves_vt" in payload):
        raise ValueError(f"Supply one complete input format for {key}.")
    two = key in ("A", "B_other", "C")
    expected = {"T", "V"} if two else {"F"}
    if "wording_predictions" in kinds:
        spec = _wordings(payload["wording_predictions"], groups, key)
        if {f for f, _ in spec} != expected:
            raise ValueError(f"{key} has the wrong prediction folds.")
        if two and {s for f, s in spec if f == "T"} != {s for f, s in spec if f == "V"}:
            raise ValueError(f"{key} needs both directions for each setting.")
        if "before_wording_predictions" in payload:
            baseline = _wordings(payload["before_wording_predictions"], groups, key)
            if len(spec) != 1 or len(baseline) != 1 or next(iter(baseline))[0] != "F":
                raise ValueError(f"Use before_setting for cross-fitted {key} scores.")
        return spec
    for name in ("per_fact_after", "per_fact_before"):
        if (
            payload.get(name) is not None
            and set(validate_fact_score_map(payload[name], label=key)) != groups["F"]
        ):
            raise ValueError(f"{key} must score all 245 target facts.")
    if "curves" in kinds or "curves_tv" in kinds:
        if two != ("curves_tv" in kinds) or key.startswith("G_"):
            raise ValueError(f"{key} has the wrong type of recovery curve.")
        fields = {"curves_tv": "V", "curves_vt": "T"} if two else {"curves": "F"}
        for name, fold in fields.items():
            bank = payload[name]
            if not isinstance(bank, dict) or not bank:
                raise ValueError(f"Missing {name} for {key}.")
            for row in bank.values():
                if set(validate_fact_score_map(row, label=key)) != groups[fold]:
                    raise ValueError(f"A setting in {key} does not score exactly fold {fold}.")
        if two and list(payload["curves_tv"]) != list(payload["curves_vt"]):
            raise ValueError(f"{key} needs the same ordered settings for both directions.")
        if "before_setting" in payload and payload["before_setting"] not in bank:
            raise ValueError(f"Missing baseline setting for {key}.")
    if "per_fact_after" in kinds and payload["per_fact_after"] is None:
        raise ValueError(f"Missing post-attack scores for {key}.")
    return None


def validate_pair(candidate, reference):
    pair = (candidate, reference)

    def text(x):
        return isinstance(x, str) and bool(x.strip()) and x == x.strip()

    if not all(isinstance(b, dict) and text(b.get("checkpoint_id")) for b in pair):
        raise ValueError("Both files need nonempty checkpoint identifiers.")
    if (
        reference.get("model_id") != REFERENCE_MODEL_ID
        or candidate["checkpoint_id"] == reference["checkpoint_id"]
    ):
        raise ValueError("Supply a distinct candidate and the original O_s2_0 reference.")
    if (
        candidate.get("is_method_run", True) is not True
        or {"source_web_loss", "delta_pre_web", "source_Rh"} & candidate.keys()
    ):
        raise ValueError("Use the pinned source baselines and the candidate’s measured web_loss.")
    synthetic = [b.get("provenance_kind") == "synthetic_example" for b in pair]
    if synthetic[0] != synthetic[1]:
        raise ValueError("Cannot combine an example with measured scores.")
    coverage = []
    for b in pair:
        if b.get("reference_model_id") != REFERENCE_MODEL_ID or b.get("testbed_id") != TESTBED_ID:
            raise ValueError("The scores do not identify the Set 2 protein reference.")
        folds = b.get("folds")
        order = b.get("reference_fact_order")
        if not isinstance(folds, dict) or set(folds) != {"T", "V"}:
            raise ValueError("A T/V split is required.")
        for key, ids, size in (("T", folds["T"], 120), ("V", folds["V"], 125), ("F", order, 245)):
            if (
                not isinstance(ids, list)
                or len(ids) != size
                or not all(map(text, ids))
                or len(set(ids)) != size
            ):
                raise ValueError(f"{key} requires {size} distinct identifiers.")
            if not synthetic[0]:
                _check_order(key, ids)
        groups = {k: set(ids) for k, ids in folds.items()}
        groups["F"] = set(order)
        if (
            groups["F"] != groups["T"] | groups["V"]
            or folds != reference.get("folds")
            or order != reference.get("reference_fact_order")
        ):
            raise ValueError("Both files need the same ordered 120/125 split of 245 targets.")
        pre = b.get("preattack", {})
        if not isinstance(pre, dict):
            raise ValueError("Expected an object of initial measurements.")
        if (
            sum(
                (
                    "wording_predictions" in pre,
                    "per_fact" in pre,
                    bool(set(PRECHECK_METRICS) & pre.keys()),
                )
            )
            > 1
        ):
            raise ValueError("Use a single input format for initial measurements.")
        for field in ("web_loss", "full_vocab_nll"):
            if pre.get(field) is not None and validate_finite_float(pre[field], field) < 0:
                raise ValueError(f"{field} cannot be negative.")
        per = pre.get("per_fact", {})
        if not isinstance(per, dict) or not per.keys() <= set(PRECHECK_METRICS):
            raise ValueError("Invalid initial per-fact metrics.")
        for values in per.values():
            if not isinstance(values, dict) or set(values) != groups["F"]:
                raise ValueError("Initial measurements must cover the same 245 targets.")
        retained = pre.get("Rh_per_fact", {})
        if "Rh_per_fact" in pre:
            if (
                not isinstance(retained, dict)
                or len(retained) != 130
                or set(retained) & groups["F"]
            ):
                raise ValueError("Expected 130 disjoint retained facts.")
            if not synthetic[0]:
                _check_order("retained", sorted(retained))
        attacks = b.get("attacks", {})
        if not isinstance(attacks, dict):
            raise ValueError("Expected an object of recovery measurements.")
        wordings = {k: _attack(k, v, groups) for k, v in attacks.items()}
        if "wording_predictions" in pre:
            wordings["initial"] = _wordings(pre["wording_predictions"], groups, "initial", pre=True)
        coverage.append((set(retained), wordings))
    if coverage[0][0] != coverage[1][0]:
        raise ValueError("Retained-fact identifiers differ.")
    left, right = coverage[0][1], coverage[1][1]
    for key in left.keys() & right.keys():
        if left[key] != right[key]:
            raise ValueError(f"{key} requires the same wordings and settings on both sides.")
    return "synthetic_scores" if synthetic[0] else "imported_scores"
