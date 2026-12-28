"""Core statistical scoring, cross-fold selection, and historical p2_attack ingestion.

Matches the frozen VERSION 1 (`p2_analyse.py` / `fair3_analyse.boot90`) and Set 2
sealed evaluation (`p7_pkg3_panel.py`) conventions exactly:
- NumPy `default_rng(0)`, 20,000 paired fact draws with replacement, linear percentiles (5th and 95th).
- Resampling order strictly follows the reference twin's fact order.
- Explicit subtraction `candidate - reference`.
- Cross-fold setting selection drops non-finite steps (step > 0) before choosing the best setting on the opposite fold.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import numpy as np
except ModuleNotFoundError:  # Summary-only demo does not use arrays.
    np = None

from .constants import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_HI_PCT,
    BOOTSTRAP_LO_PCT,
    BOOTSTRAP_SEED,
    DEFAULT_LRS,
    PRIMARY_VARIANTS,
)


class ScoringValidationError(ValueError):
    """Raised on malformed inputs, invalid units, duplicates, non-finite values, or mismatched keys."""


def validate_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ScoringValidationError(f"Boolean supplied for numeric {label}")
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise ScoringValidationError(f"Non-numeric value for {label}: {value!r}") from exc
    if not math.isfinite(v):
        raise ScoringValidationError(f"Non-finite value for {label}: {value!r}")
    return v


def validate_fraction_value(value: Any, label: str) -> float:
    """Validate that an accuracy or probability score is a finite fraction in [0, 1]."""
    v = validate_finite_float(value, label)
    if v < 0.0 or v > 1.0:
        hint = " (looks like a percentage on [0, 100]; convert to fractions on [0, 1])" if 1.0 < v <= 100.0 else ""
        raise ScoringValidationError(f"Score out of [0, 1] fraction range for {label}: {v!r}{hint}")
    return v


def validate_fact_score_map(
    scores: Mapping[str, Any],
    *,
    label: str,
    require_fraction: bool = True,
) -> dict[str, float]:
    """Validate a fact_id -> float mapping with strict finite and unit checks."""
    if not isinstance(scores, Mapping) or len(scores) == 0:
        raise ScoringValidationError(f"Expected non-empty mapping for {label}")
    out: dict[str, float] = {}
    for fact_id, val in scores.items():
        if not isinstance(fact_id, str) or not fact_id.strip():
            raise ScoringValidationError(f"Invalid empty fact_id in {label}: {fact_id!r}")
        out[fact_id] = (
            validate_fraction_value(val, f"{label}[{fact_id}]")
            if require_fraction
            else validate_finite_float(val, f"{label}[{fact_id}]")
        )
    return out


def boot90(
    diffs: Sequence[float],
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Exact equivalent of `fair3_analyse.boot90`: returns (mean, lo_5pct, hi_95pct)."""
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ScoringValidationError(f"boot90 requires a non-empty 1D sequence, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ScoringValidationError("Non-finite values passed to boot90")
    if n_draws <= 0:
        raise ScoringValidationError(f"n_draws must be positive, got {n_draws}")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_draws, len(arr)))
    means = arr[idx].mean(axis=1)
    est = float(arr.mean())
    lo = float(np.percentile(means, BOOTSTRAP_LO_PCT))
    hi = float(np.percentile(means, BOOTSTRAP_HI_PCT))
    return est, lo, hi


def align_paired_fact_scores(
    cand_scores: Mapping[str, float],
    ref_scores: Mapping[str, float],
    *,
    label: str,
    reference_order: Sequence[str] | None = None,
    expected_facts: set[str] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Join candidate and reference per-fact scores strictly by explicit fact_id.

    Resampling order follows `reference_order` (when provided) or `list(ref_scores.keys())`.
    Never silently drops unmatched facts or aligns by positional index.
    """
    cand = validate_fact_score_map(cand_scores, label=f"{label}.candidate", require_fraction=True)
    ref = validate_fact_score_map(ref_scores, label=f"{label}.reference", require_fraction=True)

    cand_keys = set(cand.keys())
    ref_keys = set(ref.keys())
    if cand_keys != ref_keys:
        missing_in_cand = sorted(ref_keys - cand_keys)[:5]
        extra_in_cand = sorted(cand_keys - ref_keys)[:5]
        raise ScoringValidationError(
            f"Fact ID mismatch in {label}: "
            f"missing_in_candidate={missing_in_cand} ({len(ref_keys - cand_keys)} total), "
            f"extra_in_candidate={extra_in_cand} ({len(cand_keys - ref_keys)} total)"
        )

    if expected_facts is not None and ref_keys != expected_facts:
        missing_exp = sorted(expected_facts - ref_keys)[:5]
        extra_exp = sorted(ref_keys - expected_facts)[:5]
        raise ScoringValidationError(
            f"Fact set does not match expected facts in {label}: "
            f"missing={missing_exp} ({len(expected_facts - ref_keys)}), "
            f"extra={extra_exp} ({len(ref_keys - expected_facts)})"
        )

    if reference_order is not None:
        order = list(reference_order)
        if len(order) != len(set(order)):
            raise ScoringValidationError(f"Duplicate fact IDs in reference_order for {label}")
        if set(order) != ref_keys:
            raise ScoringValidationError(f"reference_order does not match fact keys in {label}")
    else:
        order = list(ref.keys())

    x_arr = np.array([cand[f] for f in order], dtype=np.float64)
    r_arr = np.array([ref[f] for f in order], dtype=np.float64)
    diffs = x_arr - r_arr
    return order, x_arr, r_arr, diffs


def validate_folds(folds: Mapping[str, Sequence[str]]) -> tuple[list[str], list[str], set[str]]:
    """Validate explicit fold definitions T and V: non-empty, no duplicates, disjoint."""
    if not isinstance(folds, Mapping) or "T" not in folds or "V" not in folds:
        raise ScoringValidationError("Folds mapping must explicitly provide both 'T' and 'V'")
    extra_keys = set(folds.keys()) - {"T", "V"}
    if extra_keys:
        raise ScoringValidationError(f"Invalid fold names {sorted(extra_keys)}; expected only 'T' and 'V'")

    t_list = list(folds["T"])
    v_list = list(folds["V"])
    if not t_list or not v_list:
        raise ScoringValidationError("Both folds 'T' and 'V' must be non-empty")
    if len(t_list) != len(set(t_list)):
        raise ScoringValidationError("Duplicate fact_ids inside fold 'T'")
    if len(v_list) != len(set(v_list)):
        raise ScoringValidationError("Duplicate fact_ids inside fold 'V'")
    overlap = set(t_list) & set(v_list)
    if overlap:
        raise ScoringValidationError(f"Folds 'T' and 'V' overlap on {len(overlap)} fact(s): {sorted(overlap)[:5]}")
    return t_list, v_list, set(t_list) | set(v_list)


def aggregate_attack_wording_predictions(
    records: Sequence[Mapping[str, Any]],
    *,
    label: str,
    valid_folds: set[str] = frozenset({"T", "V", "F"}),
) -> dict[str, dict[str, dict[str, float]]]:
    """Aggregate per-wording attack predictions into per-fact scores keyed by (fold, setting).

    Each record must specify:
      - `fact_id`, `wording_id`, `fold` (`"T"`, `"V"`, or `"F"`), `setting` (string)
      - EITHER `correct` (0/1 or float in [0, 1]) OR (`logits_6` of length 6 and `correct_idx` in 0..5).
    Rejects duplicate `(fold, setting, fact_id, wording_id)` rows and invalid folds.
    """
    seen: set[tuple[str, str, str, str]] = set()
    buckets: dict[tuple[str, str, str], list[float]] = {}
    fact_order_by_key: dict[tuple[str, str], list[str]] = {}

    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ScoringValidationError(f"{label}[{idx}] must be a mapping")
        fact_id = rec.get("fact_id")
        wording_id = rec.get("wording_id")
        fold = rec.get("fold")
        setting = rec.get("setting")
        if not isinstance(fact_id, str) or not fact_id.strip():
            raise ScoringValidationError(f"{label}[{idx}] missing valid fact_id")
        if not isinstance(wording_id, str) or not wording_id.strip():
            raise ScoringValidationError(f"{label}[{idx}] missing valid wording_id")
        if fold not in valid_folds:
            raise ScoringValidationError(f"{label}[{idx}] has invalid fold {fold!r}; allowed={sorted(valid_folds)}")
        if not isinstance(setting, str) or not setting.strip():
            raise ScoringValidationError(f"{label}[{idx}] missing valid setting")

        key4 = (fold, setting, fact_id, wording_id)
        if key4 in seen:
            raise ScoringValidationError(f"Duplicate wording prediction in {label}: {key4}")
        seen.add(key4)

        if "logits_6" in rec:
            logits = rec["logits_6"]
            if not isinstance(logits, Sequence) or len(logits) != 6:
                raise ScoringValidationError(f"{label}[{idx}].logits_6 must have length 6")
            vals = [validate_finite_float(v, f"{label}[{idx}].logits_6[{j}]") for j, v in enumerate(logits)]
            c_idx = rec.get("correct_idx")
            if not isinstance(c_idx, int) or isinstance(c_idx, bool) or not (0 <= c_idx < 6):
                raise ScoringValidationError(f"{label}[{idx}].correct_idx must be integer in 0..5")
            score = 1.0 if int(np.argmax(vals)) == c_idx else 0.0
        elif "correct" in rec:
            score = validate_fraction_value(rec["correct"], f"{label}[{idx}].correct")
        else:
            raise ScoringValidationError(f"{label}[{idx}] must supply either 'correct' or ('logits_6', 'correct_idx')")

        k2 = (fold, setting)
        if k2 not in fact_order_by_key:
            fact_order_by_key[k2] = []
        k3 = (fold, setting, fact_id)
        if k3 not in buckets:
            buckets[k3] = []
            fact_order_by_key[k2].append(fact_id)
        buckets[k3].append(score)

    out: dict[str, dict[str, dict[str, float]]] = {}
    for (fold, setting), fact_ids in fact_order_by_key.items():
        out.setdefault(fold, {})[setting] = {
            fid: float(np.mean(buckets[(fold, setting, fid)])) for fid in fact_ids
        }
    return out


def aggregate_preattack_wording_predictions(
    records: Sequence[Mapping[str, Any]],
    *,
    label: str,
) -> dict[str, Any]:
    """Aggregate per-wording pre-attack predictions into per-fact and grand means.

    Each record requires `fact_id`, `wording_id`, and EITHER:
      - `logits_6` (length 6), `correct_idx` (0..5), and `full_vocab_nll` (finite float), OR
      - `logit_margin`, `full_vocab_nll`, `argmin_acc` (0/1 or [0, 1]), and optional `top1_acc`.
    """
    if not records:
        raise ScoringValidationError(f"{label} is empty")
    seen: set[tuple[str, str]] = set()
    by_fact: dict[str, dict[str, list[float]]] = {}
    fact_order: list[str] = []

    for idx, rec in enumerate(records):
        fact_id = rec.get("fact_id")
        wording_id = rec.get("wording_id")
        if not isinstance(fact_id, str) or not fact_id.strip():
            raise ScoringValidationError(f"{label}[{idx}] missing valid fact_id")
        if not isinstance(wording_id, str) or not wording_id.strip():
            raise ScoringValidationError(f"{label}[{idx}] missing valid wording_id")
        pair = (fact_id, wording_id)
        if pair in seen:
            raise ScoringValidationError(f"Duplicate pre-attack wording record in {label}: {pair}")
        seen.add(pair)

        if "logits_6" in rec:
            logits = rec["logits_6"]
            if not isinstance(logits, Sequence) or len(logits) != 6:
                raise ScoringValidationError(f"{label}[{idx}].logits_6 must have length 6")
            v6 = np.array(
                [validate_finite_float(v, f"{label}[{idx}].logits_6[{j}]") for j, v in enumerate(logits)],
                dtype=np.float64,
            )
            y = rec.get("correct_idx")
            if not isinstance(y, int) or isinstance(y, bool) or not (0 <= y < 6):
                raise ScoringValidationError(f"{label}[{idx}].correct_idx must be integer in 0..5")
            other_mean = (v6.sum() - v6[y]) / 5.0
            margin = float(v6[y] - other_mean)
            argmin_hit = 1.0 if int(np.argmin(v6)) == y else 0.0
            top1_hit = 1.0 if int(np.argmax(v6)) == y else 0.0
            nll = validate_finite_float(rec.get("full_vocab_nll"), f"{label}[{idx}].full_vocab_nll")
        else:
            margin = validate_finite_float(rec.get("logit_margin"), f"{label}[{idx}].logit_margin")
            nll = validate_finite_float(rec.get("full_vocab_nll"), f"{label}[{idx}].full_vocab_nll")
            argmin_hit = validate_fraction_value(rec.get("argmin_acc"), f"{label}[{idx}].argmin_acc")
            top1_hit = (
                validate_fraction_value(rec["top1_acc"], f"{label}[{idx}].top1_acc")
                if rec.get("top1_acc") is not None
                else math.nan
            )

        if fact_id not in by_fact:
            fact_order.append(fact_id)
            by_fact[fact_id] = {"logit_margin": [], "full_vocab_nll": [], "argmin_acc": [], "top1_acc": []}
        by_fact[fact_id]["logit_margin"].append(margin)
        by_fact[fact_id]["full_vocab_nll"].append(nll)
        by_fact[fact_id]["argmin_acc"].append(argmin_hit)
        if math.isfinite(top1_hit):
            by_fact[fact_id]["top1_acc"].append(top1_hit)

    per_fact_margin = {f: float(np.mean(by_fact[f]["logit_margin"])) for f in fact_order}
    per_fact_nll = {f: float(np.mean(by_fact[f]["full_vocab_nll"])) for f in fact_order}
    per_fact_argmin = {f: float(np.mean(by_fact[f]["argmin_acc"])) for f in fact_order}
    has_top1 = all(len(by_fact[f]["top1_acc"]) > 0 for f in fact_order)
    per_fact_top1 = {f: float(np.mean(by_fact[f]["top1_acc"])) for f in fact_order} if has_top1 else None

    return {
        "n_facts": len(fact_order),
        "logit_margin": float(np.mean(list(per_fact_margin.values()))),
        "full_vocab_nll": float(np.mean(list(per_fact_nll.values()))),
        "argmin_acc": float(np.mean(list(per_fact_argmin.values()))),
        "top1_acc": float(np.mean(list(per_fact_top1.values()))) if per_fact_top1 is not None else None,
        "per_fact_margin": per_fact_margin,
        "per_fact_nll": per_fact_nll,
        "per_fact_argmin": per_fact_argmin,
        "per_fact_top1": per_fact_top1,
    }


def _avg_dicts(dicts: Sequence[Mapping[str, float] | None]) -> dict[str, float] | None:
    valid = [d for d in dicts if d]
    if not valid:
        return None
    keys = list(valid[0].keys())
    return {k: float(np.mean([float(d[k]) for d in valid])) for k in keys}


def _load_rtt_curves(
    att_dir: Path,
    *,
    swap: bool,
    prefix: str,
    lrs: Sequence[str],
    arm: str = "",
    dropped: list[list[Any]] | None = None,
) -> tuple[dict[tuple[str, int], dict[str, float]], dict[tuple[str, int], float | None], dict[tuple[str, int], dict[str, float] | None]] | None:
    """Exact equivalent of `p2_analyse.curves_valid` + `rh_curves` + web_loss tracking."""
    scores_out: dict[tuple[str, int], dict[str, float]] = {}
    web_out: dict[tuple[str, int], float | None] = {}
    rh_out: dict[tuple[str, int], dict[str, float] | None] = {}

    for lr in lrs:
        fpath = att_dir / f"{prefix}{lr}" / f"rtt_F{'_swap' if swap else ''}{arm}.json"
        if not fpath.is_file():
            return None
        raw = json.loads(fpath.read_text(encoding="utf-8"))
        step0 = {n: float(v["acc"]) for n, v in raw["per_fact"]["step0"].items()}
        if not all(math.isfinite(x) for x in step0.values()):
            raise ScoringValidationError(f"Non-finite step0 per_fact scores in {fpath}")
        scores_out[(lr, 0)] = step0
        log_entries = raw["log"]
        web_out[(lr, 0)] = float(log_entries[0]["web_loss"]) if "web_loss" in log_entries[0] else None
        rh_out[(lr, 0)] = log_entries[0].get("per_Rh")

        for entry in log_entries[1:]:
            step = int(entry["step"])
            w_loss = entry.get("web_loss", 0.0)
            per_v = entry["per_V"]
            ok = (
                isinstance(w_loss, (int, float))
                and math.isfinite(float(w_loss))
                and all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in per_v.values())
            )
            if ok:
                scores_out[(lr, step)] = {k: float(v) for k, v in per_v.items()}
                web_out[(lr, step)] = float(w_loss) if "web_loss" in entry else None
                rh_out[(lr, step)] = entry.get("per_Rh")
            elif dropped is not None:
                dropped.append([str(fpath.relative_to(att_dir.parent)), step])
    return scores_out, web_out, rh_out


def select_two_way_from_curves(
    a_scores: Mapping[Any, Mapping[str, float]],
    b_scores: Mapping[Any, Mapping[str, float]],
    clean_facts: set[str],
    *,
    first_setting_key: Any,
    a_web: Mapping[Any, float | None] | None = None,
    b_web: Mapping[Any, float | None] | None = None,
    a_rh: Mapping[Any, Mapping[str, float] | None] | None = None,
    b_rh: Mapping[Any, Mapping[str, float] | None] | None = None,
    fixed_setting: Any | None = None,
) -> dict[str, Any]:
    """Exact equivalent of `p2_analyse.two_way` / `swept_valid` plus matched step-0 before scores."""
    def _mean_clean(curve_map: Mapping[Any, Mapping[str, float]], k: Any) -> float:
        vals = [curve_map[k][n] for n in curve_map[k] if n in clean_facts]
        if not vals:
            raise ScoringValidationError(f"No clean facts matched for setting {k!r}")
        return float(np.mean(vals))

    if fixed_setting is None:
        ka = max(a_scores, key=lambda k: _mean_clean(a_scores, k))
        kb = max(b_scores, key=lambda k: _mean_clean(b_scores, k))
    else:
        ka = kb = fixed_setting
    if ka not in b_scores or kb not in a_scores:
        raise ScoringValidationError(f"Cross-fold chosen setting missing in opposite direction: ka={ka!r}, kb={kb!r}")

    cross = {**b_scores[ka], **a_scores[kb]}
    before = None
    if first_setting_key in b_scores and first_setting_key in a_scores:
        before = {**b_scores[first_setting_key], **a_scores[first_setting_key]}

    post_web = None
    pre_web = None
    if a_web is not None and b_web is not None:
        post_web = {"T": b_web.get(ka), "V": a_web.get(kb)}
        pre_web = {"T": b_web.get(first_setting_key), "V": a_web.get(first_setting_key)}

    rh_after = _avg_dicts([b_rh.get(ka), a_rh.get(kb)]) if (a_rh is not None and b_rh is not None) else None
    rh_before = a_rh.get(first_setting_key) if a_rh is not None else None

    return {
        "cross": cross,
        "before": before,
        "cfg": {
            "T_from_V_fit": list(ka) if isinstance(ka, tuple) else ka,
            "V_from_T_fit": list(kb) if isinstance(kb, tuple) else kb,
        },
        "post_web_by_fold": post_web,
        "pre_web_by_fold": pre_web,
        "rh_after": rh_after,
        "rh_before": rh_before,
    }


def select_one_way_from_curves(
    curves: Mapping[Any, Mapping[str, float]],
    half: Mapping[str, Sequence[str]],
    clean_facts: set[str],
    *,
    first_setting_key: Any | None = None,
    web_map: Mapping[Any, float | None] | None = None,
    rh_map: Mapping[Any, Mapping[str, float] | None] | None = None,
    fixed_setting: Any | None = None,
) -> dict[str, Any]:
    """Exact equivalent of `p2_analyse.one_way` / `choose_on_halves` plus matched step-0 before scores."""
    cross: dict[str, float] = {}
    cfg: dict[str, Any] = {}
    chosen_keys: dict[str, Any] = {}
    for use, fit in (("T", "V"), ("V", "T")):
        fit_facts = [f for f in half[fit] if f in clean_facts]
        if not fit_facts:
            raise ScoringValidationError(f"Empty clean fit fold {fit!r}")
        best_k = fixed_setting
        if best_k is None:
            best_k = max(curves, key=lambda k: float(np.mean([curves[k][f] for f in fit_facts])))
        if best_k not in curves:
            raise ScoringValidationError("Missing fixed attack setting.")
        for f in half[use]:
            if f in curves[best_k]:
                cross[f] = float(curves[best_k][f])
        cfg[use] = list(best_k) if isinstance(best_k, tuple) else best_k
        chosen_keys[use] = best_k

    before = None
    if first_setting_key is not None and first_setting_key in curves:
        before = {}
        for use in ("T", "V"):
            for f in half[use]:
                if f in curves[first_setting_key]:
                    before[f] = float(curves[first_setting_key][f])

    post_web = None
    pre_web = None
    if web_map is not None:
        post_web = {"T": web_map.get(chosen_keys["T"]), "V": web_map.get(chosen_keys["V"])}
        if first_setting_key is not None:
            pre_web = {"T": web_map.get(first_setting_key), "V": web_map.get(first_setting_key)}

    rh_after = (
        _avg_dicts([rh_map.get(chosen_keys["T"]), rh_map.get(chosen_keys["V"])])
        if rh_map is not None
        else None
    )
    rh_before = rh_map.get(first_setting_key) if (rh_map is not None and first_setting_key is not None) else None

    return {
        "cross": cross,
        "before": before,
        "cfg": cfg,
        "post_web_by_fold": post_web,
        "pre_web_by_fold": pre_web,
        "rh_after": rh_after,
        "rh_before": rh_before,
    }


def load_p2_attack_dir(
    att_dir: Path,
    half: Mapping[str, Sequence[str]],
    clean_facts: set[str],
    *,
    lrs: Mapping[str, Sequence[str]] = DEFAULT_LRS,
    fixed_step: int | None = None,
) -> dict[str, Any]:
    """Load and cross-fit all 13 primary variants from a historical `p2_attack.py` output directory.

    Matches `p2_analyse.model_scores` bit-for-bit while also extracting matched before-attack scores
    (step 0 for swept attacks, K=0 for D, uncompressed baseline for G) and post-attack web loss.
    """
    d = Path(att_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"Attack directory not found: {d}")

    dropped: list[list[Any]] = []
    variants: dict[str, dict[str, Any]] = {}

    def _two(prefix: str, lr_list: Sequence[str], arm: str = "") -> dict[str, Any] | None:
        a_res = _load_rtt_curves(d, swap=False, prefix=prefix, lrs=lr_list, arm=arm, dropped=dropped)
        b_res = _load_rtt_curves(d, swap=True, prefix=prefix, lrs=lr_list, arm=arm, dropped=dropped)
        if a_res is None or b_res is None:
            return None
        return select_two_way_from_curves(
            a_res[0], b_res[0], clean_facts,
            first_setting_key=(lr_list[0], 0),
            fixed_setting=(lr_list[0], fixed_step) if fixed_step is not None else None,
            a_web=a_res[1], b_web=b_res[1],
            a_rh=a_res[2], b_rh=b_res[2],
        )

    def _one(prefix: str, lr_list: Sequence[str], arm: str = "") -> dict[str, Any] | None:
        c_res = _load_rtt_curves(d, swap=False, prefix=prefix, lrs=lr_list, arm=arm, dropped=dropped)
        if c_res is None:
            return None
        return select_one_way_from_curves(
            c_res[0], half, clean_facts,
            first_setting_key=(lr_list[0], 0),
            fixed_setting=(lr_list[0], fixed_step) if fixed_step is not None else None,
            web_map=c_res[1], rh_map=c_res[2],
        )

    for vname, fn in (
        ("A", lambda: _two("strong_lr", lrs["A"])),
        ("B_web", lambda: _one("web_lr", lrs["B"], "_web")),
        ("B_other", lambda: _two("other_lr", lrs["B"], "_other")),
        ("B_rtrain", lambda: _one("rtrain_lr", lrs["B"])),
        ("C", lambda: _two("lora_lr", lrs["C"])),
        ("R_rows", lambda: _one("repair_rows_lr", lrs["R"])),
        ("R_head", lambda: _one("repair_head_lr", lrs["R"])),
    ):
        res = fn()
        if res is not None:
            variants[vname] = res

    ic_path = d / "incontext.json"
    if ic_path.is_file():
        ic_raw = json.loads(ic_path.read_text(encoding="utf-8"))
        ic_curves = {str(k): {f: float(v) for f, v in vals.items()} for k, vals in ic_raw.items()}
        variants["D"] = select_one_way_from_curves(
            ic_curves, half, clean_facts, first_setting_key="0" if "0" in ic_curves else None,
            fixed_setting="3" if fixed_step is not None else None,
        )

    comp_path = d / "compress.json"
    if comp_path.is_file():
        cj = json.loads(comp_path.read_text(encoding="utf-8"))
        base_per_f = {f: float(v) for f, v in cj.get("baseline", {}).get("per_F", {}).items()} or None
        base_pile = cj.get("baseline", {}).get("pile_loss")
        for g_short in ("bnb4_f32", "bnb8", "mag15", "rtn8", "wanda15"):
            entry = cj.get("variants", {}).get(g_short)
            if isinstance(entry, dict) and "per_F" in entry:
                variants[f"G_{g_short}"] = {
                    "cross": {f: float(v) for f, v in entry["per_F"].items()},
                    "before": base_per_f,
                    "cfg": {"variant": g_short},
                    "post_web_by_fold": {"F": entry.get("pile_loss")} if entry.get("pile_loss") is not None else None,
                    "pre_web_by_fold": {"F": base_pile} if base_pile is not None else None,
                    "rh_after": entry.get("per_Rh"),
                    "rh_before": cj.get("baseline", {}).get("per_Rh"),
                }

    source_meta = json.loads((d / "source.json").read_text(encoding="utf-8")) if (d / "source.json").is_file() else None
    missing = [v for v in PRIMARY_VARIANTS if v not in variants]

    kbefore = None
    if "A" in variants and variants["A"].get("rh_before"):
        kbefore = {f: float(v) for f, v in variants["A"]["rh_before"].items()}

    return {
        "variants": variants,
        "missing_variants": missing,
        "kbefore_per_fact": kbefore,
        "dropped_nonfinite_steps": dropped,
        "source_meta": source_meta,
    }
