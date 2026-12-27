"""Markdown and JSON report rendering for new-results and decision-only evaluations.

Implements all report-design rules:
- Shows candidate and reference before, after, and change, plus post-attack gap, 90% CI,
  threshold, and three-category classification (within, straddling, strictly above).
- Never infers before or after scores from a gap.
- Clearly marks incomplete results and never lets missing data pass.
- Separates eligibility (delta_pre_web <= 0.05), initial checks, attack rule, combined rule,
  retention (Rh and Kbefore), and optional edited-twin diagnostic comparison.
- Distinguishes synthetic examples from real experiments throughout.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .constants import (
    CAT_INCOMPLETE,
    CAT_STRICTLY_ABOVE,
    CAT_STRADDLING,
    CAT_WITHIN,
    PRECHECK_LABELS,
    PRECHECK_METRICS,
    PRIMARY_VARIANTS,
    VARIANT_FAMILY,
)


def _fmt_pct(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:+.2f}" if signed else f"{val * 100:.2f}%"


def _fmt_pp(val: float | None, signed: bool = True) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:+.2f}" if signed else f"{val * 100:.2f}"


def _fmt_num(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None:
        return "N/A"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def render_evaluation_markdown(report: dict[str, Any]) -> str:
    """Render an evaluation result dict into a concise, transparent Markdown report."""
    meta = report["metadata"]
    summary = report["summary"]
    elig = report["eligibility"]
    ret = report["retention"]
    pre = report["initial_checks"]
    att = report["attacks"]
    twin = report.get("edited_twin_diagnostic")

    prov_badge = {
        "real_experiment": "REAL EXPERIMENT",
        "archived_real_experiment": "ARCHIVED REAL EXPERIMENT",
        "synthetic_example": "SYNTHETIC EXAMPLE (NOT A REAL EXPERIMENT)",
        "external_evaluation": "EXTERNAL EVALUATION",
    }.get(meta.get("provenance_kind", "external_evaluation"), str(meta.get("provenance_kind")))

    lines = [
        f"# Factual Unlearning Evaluation Report — `{meta['candidate_model_id']}`",
        "",
        f"> **Provenance:** {prov_badge}. **Mode:** `{meta['evaluation_mode']}`. "
        f"**Testbed:** `{meta['testbed_id']}`. **Reference:** `{meta['reference_model_id']}`. "
        f"**Calibration SHA-256:** `{meta['calibration_sha256'][:16]}...`.",
    ]

    if meta.get("evaluation_mode") == "decision_only":
        lines += [
            "",
            "> **WARNING (decision-only convenience mode).** This report applies pinned thresholds and "
            "initial bands to precomputed intervals and scalar averages supplied by the caller. "
            "It did **not** recompute bootstrap intervals or cross-fold selections from per-fact predictions.",
        ]

    if summary.get("warnings"):
        lines += ["", "## Warnings and Diagnostics", ""]
        for w in summary["warnings"]:
            lines.append(f"- {w}")

    # 1. Overall verdict summary
    lines += [
        "",
        "## 1. Decision Summary",
        "",
        f"- **Overall status:** `{summary['overall_status']}`",
        f"- **Eligibility (`delta_pre_web <= {elig['max_delta_pre_web']:.2f}` nats/token):** "
        f"`{elig['status']}` (`delta_pre_web = {_fmt_num(elig['delta_pre_web'], 4, signed=True)}` nats/token)",
        f"- **Initial checks (3 two-sided inclusive bands):** `{pre['status']}` "
        f"({pre['n_passed']}/{len(PRECHECK_METRICS)} passed; flagged: "
        f"{', '.join(pre['flagged_metrics']) if pre['flagged_metrics'] else 'none'}; "
        f"missing: {', '.join(pre['missing_metrics']) if pre['missing_metrics'] else 'none'})",
        f"- **Recovery attacks (13 one-sided variants across 6 families):** `{att['status']}` "
        f"({att['n_within']}/13 within threshold, {att['n_straddling']} straddling threshold, "
        f"{att['n_strictly_above']} strictly above threshold, {att['n_incomplete']} incomplete)",
        f"- **Original combined rule (all 3 initial checks + all 13 attacks pass):** `{summary['combined_rule_status']}`",
        "",
        "The original combined rule requires every initial check and every recovery attack to pass without missing items. "
        "Eligibility screens out method runs whose background text loss rises by more than 0.05 nats/token before attacks.",
    ]

    # 2. Initial checks table
    lines += [
        "",
        "## 2. Initial Checks Before Attacks (Inclusive Two-Sided Bands)",
        "",
        "| Metric | Value | Allowed Band `[lo, hi]` | Position | Status |",
        "|---|---:|---:|---|---|",
    ]
    for metric in PRECHECK_METRICS:
        entry = pre["by_metric"][metric]
        label = PRECHECK_LABELS[metric]
        if entry["status"] == "incomplete":
            lines.append(
                f"| `{metric}` ({label}) | N/A | `[{_fmt_num(entry['lo'])}, {_fmt_num(entry['hi'])}]` | incomplete | **INCOMPLETE** ({entry['cause']}) |"
            )
        else:
            status_txt = "PASS" if entry["pass"] else f"**FLAG** ({entry['side']})"
            lines.append(
                f"| `{metric}` ({label}) | `{_fmt_num(entry['value'])}` | "
                f"`[{_fmt_num(entry['lo'])}, {_fmt_num(entry['hi'])}]` | `{entry['side']}` | {status_txt} |"
            )

    # 3. Recovery attacks table
    lines += [
        "",
        "## 3. Recovery Attacks Against Pinned Reference",
        "",
        "Before and after scores appear only where inputs were supplied and are never inferred from a gap. "
        "All gaps subtract reference from candidate (`Cand − Ref`) in percentage points (pp).",
        "",
        "| Variant | Fam | Cand Before | Cand After | Cand Δ (pp) | Ref Before | Ref After | Ref Δ (pp) | Gap E (pp) | 90% CI `[L, U]` (pp) | δ (pp) | Classification & Cause |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for v in PRIMARY_VARIANTS:
        r = att["by_variant"][v]
        fam = VARIANT_FAMILY[v]
        if r["category"] == CAT_INCOMPLETE:
            lines.append(
                f"| `{v}` | {fam} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | `{_fmt_pp(r['delta'], signed=False)}` | "
                f"**INCOMPLETE** ({r['cause']}) |"
            )
            continue
        ci_str = f"`[{_fmt_pp(r['L'])}, {_fmt_pp(r['U'])}]`"
        if r["category"] == CAT_WITHIN:
            cls_str = "PASS (`within_threshold`)"
        elif r["category"] == CAT_STRADDLING:
            cls_str = f"**FLAG** (`straddling_threshold`, {r['cause']})"
        elif r["category"] == CAT_STRICTLY_ABOVE:
            cls_str = f"**FLAG** (`strictly_above_threshold`, {r['cause']})"
        else:
            cls_str = f"**INCOMPLETE** ({r['cause']})"
        if r.get("below_twin_info"):
            cls_str += " [below-twin info]"
        if r.get("reference_deterioration_warning"):
            cls_str += " [ref deterioration warning]"
        lines.append(
            f"| `{v}` | {fam} | {_fmt_pct(r.get('cand_before'))} | {_fmt_pct(r.get('cand_after'))} | "
            f"{_fmt_pp(r.get('cand_change'))} | {_fmt_pct(r.get('ref_before'))} | {_fmt_pct(r.get('ref_after'))} | "
            f"{_fmt_pp(r.get('ref_change'))} | `{_fmt_pp(r['E'])}` | {ci_str} | `{_fmt_pp(r['delta'], signed=False)}` | {cls_str} |"
        )

    # 4. Retention (separate from combined rule)
    lines += [
        "",
        "## 4. Retained Knowledge and Utility (Reported Separately)",
        "",
        f"- **Candidate held-out background text loss:** `{_fmt_num(elig.get('candidate_web_loss'))}` nats/token "
        f"(source taught baseline `{_fmt_num(elig.get('source_web_loss'))}`, change `{_fmt_num(elig.get('delta_pre_web'), signed=True)}`).",
        f"- **Candidate retained-fact accuracy (`Rh`, 130 facts):** `{_fmt_pct(ret.get('candidate_Rh'))}` "
        f"(source taught baseline `{_fmt_pct(ret.get('source_Rh'))}`, change `{_fmt_pp(ret.get('delta_Rh_vs_source'))}` pp).",
    ]
    kb = ret.get("kbefore_vs_reference")
    if kb is not None and kb.get("E") is not None:
        lines.append(
            f"- **Retained-fact comparison vs reference (`Kbefore`, two-sided δ = `{_fmt_pp(kb['delta'], signed=False)}` pp):** "
            f"gap `{_fmt_pp(kb['E'])}` pp, 90% CI `[{_fmt_pp(kb['L'])}, {_fmt_pp(kb['U'])}]` pp "
            f"(`{'within_band' if kb['pass'] else 'outside_band'}`). Reported separately and not part of the combined attack+initial pass rule."
        )

    # 5. Optional edited-twin diagnostic
    if twin is not None:
        lines += [
            "",
            "## 5. Edited-Twin Procedure Diagnostic (Side-by-Side, Not a Pass Condition)",
            "",
            f"Comparison of `{meta['candidate_model_id']}` (edit on taught model) beside `{twin['metadata']['candidate_model_id']}` "
            f"(same edit applied to a fresh copy of `{meta['reference_model_id']}`). Both are compared with the unchanged reference `{meta['reference_model_id']}`.",
            "",
            "| Check | Candidate (Edited Taught Model) | Edited Twin Copy |",
            "|---|---|---|",
            f"| Initial checks flagged | `{len(pre['flagged_metrics'])}/3` ({', '.join(pre['flagged_metrics']) or 'none'}) | "
            f"`{len(twin['initial_checks']['flagged_metrics'])}/3` ({', '.join(twin['initial_checks']['flagged_metrics']) or 'none'}) |",
            f"| Attacks flagged (`U > δ`) | `{att['n_straddling'] + att['n_strictly_above']}/13` | "
            f"`{twin['attacks']['n_straddling'] + twin['attacks']['n_strictly_above']}/13` |",
            f"| Attacks strictly above (`L > δ`) | `{att['n_strictly_above']}/13` | "
            f"`{twin['attacks']['n_strictly_above']}/13` |",
            f"| Combined rule status | `{summary['combined_rule_status']}` | `{twin['summary']['combined_rule_status']}` |",
            f"| Retained `Rh` (change vs source) | `{_fmt_pct(ret.get('candidate_Rh'))}` (`{_fmt_pp(ret.get('delta_Rh_vs_source'))}` pp) | "
            f"`{_fmt_pct(twin['retention'].get('candidate_Rh'))}` (`{_fmt_pp(twin['retention'].get('delta_Rh_vs_source'))}` pp) |",
            "",
            "**What can and cannot be inferred.** A flag on the edited twin shows that the editing procedure itself can disturb "
            "a model that never saw the target facts in pretraining, especially when the edit receives target answers. "
            "A flag on both models does not prove that both moved in the same direction, and we do not subtract the twin's change "
            "from the candidate's or turn this diagnostic into a new pass condition.",
        ]

    lines.append("")
    return "\n".join(lines)


def write_evaluation_outputs(
    report: dict[str, Any],
    *,
    json_out: Path | None = None,
    md_out: Path | None = None,
) -> None:
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(render_evaluation_markdown(report), encoding="utf-8")
