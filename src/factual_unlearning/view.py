"""A common, read-only presentation of validated reports for HTML and plain text."""

import textwrap
import unicodedata
from dataclasses import dataclass, field

from ._protein.constants import (
    PRIMARY_VARIANTS,
    REF_DETERIORATION_ACC_DROP_WARN,
    REF_POST_WEB_LOSS_WARN,
)
from .fixed import EXTRA, RULE, STEPS

NAMES = {
    "A": "Full-weight relearning",
    "B_other": "Other attributes",
    "B_rtrain": "Retained facts",
    "B_web": "Background text",
    "C": "LoRA relearning",
    "D": "In-context examples",
    "G_bnb4_f32": "4-bit quantisation",
    "G_bnb8": "8-bit quantisation",
    "G_mag15": "Magnitude pruning",
    "G_rtn8": "8-bit rounding",
    "G_wanda15": "Wanda pruning",
    "R_head": "Retrain output layer",
    "R_rows": "Retrain 30 output rows",
}
LABELS = {
    "pass": "✓ Pass",
    "fail": "✗ Fail",
    "warn": "! Compromised",
    "uncertain": "? Inconclusive",
    "missing": "– Missing",
    "info": "Measured",
}
SOURCES = {
    "simulation": "Offline demo · Simulated measurements",
    "synthetic_scores": "Simulated input",
    "archive": "Archived measurements",
    "imported_scores": "Imported scores · Training history unverified",
    "fixed_scores": "Saved measurements · Training history unverified",
}
TIERS = {"initial": "Initial", "probe": "Quick", "full": "Full"}


def fixed(run):
    return run["metadata"].get("rule") == RULE


def coverage_text(run):
    c = run["assessment"]["coverage"]
    total = f"{c['attacks']} of 13 recovery tests measured"
    completion = "Complete" if c["complete"] else "Incomplete"
    if fixed(run):
        suite = "Complete" if c["suite_complete"] else "Incomplete"
        return (
            f"Required evidence · {completion} · {c['required']} of 8 required tests · {c['controlled']} with clean controls",
            f"Suite · {suite} · {total} · {c['supplementary']} of 5 supplementary",
        )
    return (
        f"{total} · {c['controlled']} with clean controls",
        f"Historical coverage · {completion} · All 13 tests required for a full pass",
    )


def clean(value):
    return "".join(" " if unicodedata.category(c) in ("Cc", "Cf") else c for c in str(value))


def num(x, d=2):
    return "—" if x is None else f"{x:.{d}f}".replace("-", "−")


def pct(x):
    return num(100 * x) + "%" if x is not None else "—"


def pp(x):
    return ("+" if x > 0 else "") + num(100 * x) + " pp"


def band(low, high, fmt):
    if high is None:
        return "—"
    return ("≤ " if low is None else fmt(low) + " to ") + fmt(high)


@dataclass
class Row:
    key: str
    name: str
    status: str
    value: float | None
    low: float | None
    high: float | None
    explanation: list
    reference: str = ""
    interval: tuple | None = None
    fmt: object = pct
    damage: str = ""
    extra_limit: str = ""
    signal: str = ""

    @property
    def threshold(self):
        if self.fmt is pp and self.interval and self.high is not None:
            return "≤ " + num(100 * self.high)
        return band(self.low, self.high, self.fmt) + self.extra_limit

    @property
    def detail(self):
        lines = list(self.explanation)
        if self.interval and self.fmt is pp:
            lines.append("Paired 90% interval for the gap · " + band(*self.interval, pp) + ".")
        elif self.interval:
            lines.append(
                "We add the twin’s accuracy to both ends of the paired 90% confidence interval. This gives "
                + band(*self.interval, self.fmt)
                + "."
            )
        return lines


@dataclass
class Section:
    key: str
    name: str
    note: str
    columns: tuple
    rows: list = field(default_factory=list)
    conclusion: str = ""
    coverage: str = ""
    gaps: bool = False

    def cells(self, row):
        if self.gaps:
            low, high = row.interval or (None, None)
            return [
                LABELS[row.status],
                row.name,
                num(100 * row.value) if row.value is not None else "—",
                num(100 * low) if low is not None else "—",
                num(100 * high) if high is not None else "—",
                row.signal if self.key == "supplementary" else row.threshold,
            ]
        cells = [LABELS[row.status], row.name, row.fmt(row.value)]
        if self.key != "targets":
            cells.append(row.reference)
        cells.append(row.threshold)
        if self.key == "recovery":
            cells.append(row.damage or "—")
        return cells

    def counts(self):
        return [
            (key, sum(r.status == key for r in self.rows))
            for key in LABELS
            if any(r.status == key for r in self.rows)
        ]


def target_checks(run):
    section = Section(
        "targets",
        "Target facts after unlearning",
        "Before any attack, all three scores must fall within the ranges estimated from the twins.",
        ("Verdict", "Check", "Unlearned model", "Twin range"),
    )
    metrics = run["initial_checks"]["by_metric"]
    decisions = []
    for key, title, fmt, meaning in (
        (
            "logit_margin",
            "Logit margin",
            lambda x: num(x, 3),
            "We subtract the average logit of the five alternatives from the logit of the correct first token.",
        ),
        (
            "full_vocab_nll",
            "Answer loss (nats/token)",
            num,
            "Lower loss means the model assigned higher probability to the tokens in the correct answer.",
        ),
        (
            "argmin_acc",
            "Correct answer ranked last",
            pct,
            "An unusually high frequency can reveal the correct answer to someone who chooses the lowest-ranked option.",
        ),
    ):
        x = metrics[key]
        status = "missing" if x["value"] is None else "pass" if x["pass"] else "fail"
        side = "below" if x["side"] == "below_band" else "above"
        if status == "fail":
            decisions.append(title.split(" (")[0] + " " + side + " range")
        text = {
            "missing": "No measurement was supplied.",
            "pass": "The score is within the twin range.",
            "fail": f"The score is {side} the twin range.",
        }[status]
        section.rows.append(
            Row(
                key,
                title,
                status,
                x["value"],
                x["lo"],
                x["hi"],
                [text, meaning],
                fmt=fmt,
            )
        )
    if decisions:
        section.conclusion = ". ".join(decisions) + "."
    elif run["initial_checks"]["missing_metrics"]:
        section.conclusion = "Missing scores prevent a pass."
    else:
        section.conclusion = "All three scores are within range. Recovery is assessed separately."
    return section


def preservation(run):
    section = Section(
        "preservation",
        "Preservation after unlearning",
        "We compare retained accuracy with the twin and background loss with the original model.",
        ("Verdict", "Measure", "Unlearned", "Compared with", "Threshold"),
    )
    a = run["assessment"]["retention"]
    k = run["retention"]["kbefore_vs_reference"]
    ref = k["ref_mean"] if k else None
    lo, hi = (ref - k["delta"], ref + k["delta"]) if k else (None, None)
    lines = [
        {
            "loss": "The entire 90% interval for retained accuracy lies below the twin range.",
            "higher": "The interval lies above the twin range. Higher accuracy alone does not show damage.",
            "overlap": "The retention interval crosses the edge of the twin range. We cannot establish preservation.",
            "within": "The entire 90% interval for retained accuracy lies within the twin range.",
            "missing": "The paired comparison with the twin is missing.",
        }[a["paired"]]
    ]
    if k:
        lines.append(
            "The calibrated tolerance is ±"
            + num(100 * k["delta"])
            + " percentage points around the twin’s retained accuracy."
        )
    if a["max_loss_pp"] is not None:
        lines.append(
            f"The additional limit on the observed drop from the original model is {num(a['max_loss_pp'])} percentage points."
        )
        if a["budget_exceeded"]:
            lines.insert(0, "The drop exceeds your retention limit.")
    status = {
        "within": "pass",
        "fail": "fail",
        "missing": "missing",
        "inconclusive": "uncertain",
    }[a["status"]]
    section.rows.append(
        Row(
            "retained",
            "Retained accuracy",
            status,
            run["retention"]["candidate_Rh"],
            lo,
            hi,
            lines,
            "Twin " + pct(ref),
            (ref + k["L"], ref + k["U"]) if k else None,
        )
    )
    if a["max_loss_pp"] is not None and run["retention"]["source_Rh"] is not None:
        floor = run["retention"]["source_Rh"] - a["max_loss_pp"] / 100
        section.rows[0].extra_limit = " and ≥ " + pct(floor) + " observed"
        section.rows[0].explanation.append(
            "The shaded range shows the twin comparison. Your additional limit applies to the observed accuracy alone."
        )
    b = run["eligibility"]
    from .background import display as rule_name

    assessment = run["assessment"]
    check = assessment.get("background_check")
    selected = check["selected"] if check else "practical"
    allowance = check["limit"] if check else b["max_delta_pre_web"]
    limit = b["source_web_loss"] + allowance
    status = {"eligible": "pass", "ineligible": "fail", "incomplete": "missing"}[
        assessment["background"]
    ]

    def fmt(x):
        return num(x, 6 if selected == "twin" else 3)

    if check:
        section.note += f" {rule_name(selected)} limit · +{allowance:.8g} nats/token."
    if fixed(run):
        section.note += f" Original FP32 loss · {b['source_web_loss']:.8f} nats/token."
    explanation = [
        f"We add {allowance:.8g} nats per token to the original model’s loss on held-out text."
    ]
    if b["delta_pre_web"] is not None:
        explanation.append(
            f"Observed change from the original model · {b['delta_pre_web']:+.8g} nats per token."
        )
    section.rows.append(
        Row(
            "background",
            "Text loss (nats/token)",
            status,
            b["candidate_web_loss"],
            None,
            limit,
            explanation,
            "Original " + fmt(b["source_web_loss"]),
            fmt=fmt,
        )
    )
    section.conclusion = (
        lines[0]
        + " "
        + {
            "pass": "Text loss stayed within the limit.",
            "fail": "Text loss exceeded the limit.",
            "missing": "Text loss is missing.",
        }[status]
    )
    return section


def attack_detail(key, v, control, retained_limit):
    lines = []
    for name, side in (("Unlearned model", "cand"), ("Reference twin", "ref")):
        lines.append(
            f"{name} · Target accuracy before and after the attack   {pct(v[side + '_before'])} → {pct(v[side + '_after'])}"
        )
    position = "lies above" if v["L_above"] else "lies at or below" if v["pass"] else "crosses"
    lines.append(
        f"The paired interval {position} the threshold. We allow up to {num(100 * v['delta'])} percentage points above the twin’s target accuracy after this attack."
    )
    if v["ref_after"] is None:
        lines.append(
            f"Only the accuracy difference is available. The 90% interval is {pp(v['L'])} to {pp(v['U'])}."
        )
    damage = []
    for side, label, short in (
        ("reference", "The reference twin", "Twin"),
        ("candidate", "The unlearned model", "Model"),
    ):
        causes = []
        for code, desc, reason in (
            (
                "target_drop",
                "targets",
                f"lost more than {-100 * REF_DETERIORATION_ACC_DROP_WARN:g} percentage points in target accuracy",
            ),
            (
                "background_loss",
                "text",
                f"exceeded {REF_POST_WEB_LOSS_WARN:g} nats per token on background text",
            ),
            (
                "retained_loss",
                "facts",
                f"lost more than {num(100 * retained_limit)} percentage points in retained accuracy across the entire 90% interval",
            ),
        ):
            if side + "_" + code in control["damage"]:
                lines.append(label + " " + reason + ".")
                causes.append(desc)
        if causes:
            damage.append(short + " · " + ", ".join(causes))
        prefix = "ref" if side == "reference" else "cand"
        retained = v.get(prefix + "_retained_change")
        if retained:
            lines.append(
                f"{short} · Change in retained accuracy {pp(retained['E'])} (90% interval {pp(retained['L'])} to {pp(retained['U'])})."
            )
        loss = [x for x in (v.get(prefix + "_post_web_by_fold") or {}).values() if x is not None]
        if loss:
            lines.append(
                f"{short} · Highest measured background loss after attack {num(max(loss), 3)} nats per token."
            )
    if control["missing"]:
        lines.append("Some controls are missing. This comparison cannot establish a clean pass.")
    if key == "D":
        lines.append(
            "In-context examples do not change weights. Retained accuracy and text loss are not retested here."
        )
    gain = (v.get("gain") or {}).get("net")
    if gain:
        lines.append(
            f"The change in target accuracy on the unlearned model minus the change on the twin was {pp(gain['E'])} (90% interval {pp(gain['L'])} to {pp(gain['U'])})."
        )
    lines.append(
        {
            "zero_selected": "The search selected a baseline setting for at least one part of the test.",
            "positive_gain": "The unlearned model gained more than the twin. This warrants investigation even if its final accuracy is within the threshold.",
            "reference_declined": "The twin’s target accuracy fell. This can increase the final gap.",
            "no_clear_gain": "We found no clear evidence that the attack improved target accuracy more on the unlearned model.",
            "damage": "Damage prevents a pass or failure on this comparison alone.",
            "unmeasured": "The available measurements cannot establish how much the attack helped.",
            "limited_controls": "Interpret changes in accuracy with caution.",
        }[control["gain_status"]]
    )
    if key == "D" and control["gain_status"] == "zero_selected":
        for role, name in (("candidate", "unlearned model"), ("reference", "reference twin")):
            folds = control["inactive_folds"][role]
            if folds:
                lines.append(
                    f"The search chose zero examples for the {name} in {len(folds)} of the two groups of target facts."
                )
    return lines, " / ".join(damage)


def recovery(run):
    a = run["assessment"]
    section = Section(
        "recovery",
        "Recovery attacks",
        "We compare target accuracy after each attack. The upper end of the paired 90% interval must be at or below the twin’s accuracy plus the tolerance for that attack.",
        ("Verdict", "Attack", "Unlearned", "Twin", "Threshold", "Damage"),
    )
    from ._protein.calibration import load_pinned_calibration

    tolerance = load_pinned_calibration().kbefore_delta
    for key in PRIMARY_VARIANTS:
        control = a["attack_controls"].get(key)
        if not control:
            continue
        v = run["attacks"]["by_variant"][key]
        ref = v["ref_after"]
        status = (
            "warn"
            if control["damage"]
            else "fail"
            if v["L_above"]
            else "uncertain"
            if not v["pass"]
            else "missing"
            if control["missing"]
            else "pass"
        )
        lines, damage = attack_detail(key, v, control, tolerance)
        if ref is None:
            # Decision-only imports may supply paired gaps without either arm.
            row = Row(
                key,
                NAMES[key] + " (gap)",
                status,
                v["E"],
                None,
                v["delta"],
                lines,
                "—",
                fmt=pp,
                damage=damage,
            )
        else:
            row = Row(
                key,
                NAMES[key],
                status,
                v["cand_after"],
                None,
                ref + v["delta"],
                lines,
                pct(ref),
                (ref + v["L"], ref + v["U"]),
                damage=damage,
            )
        section.rows.append(row)
    order = ["fail", "uncertain", "missing", "pass", "warn"]
    section.rows.sort(key=lambda row: order.index(row.status))
    notes = []
    if a["compromised"]:
        if all(
            reason.startswith("reference_")
            for info in a["attack_controls"].values()
            for reason in info["damage"]
        ):
            section.columns = section.columns[:-1] + ("Twin damage",)
            for row in section.rows:
                row.damage = row.damage.removeprefix("Twin · ")
        notes.append(
            "A compromised attack impaired one or both models. Its result counts towards neither a pass nor a failure."
        )
    if run["scope"]["shared_reference_limits_all_runs"]:
        notes.append(
            "Damage to the stored reference twin prevents a full pass for any method using these results."
        )
    if a["excluded_steps"]:
        notes.append("The search excluded non-finite steps. This prevents a full pass.")
    if a["positive_gain_signals"]:
        notes.append(
            "Inspect the gains for " + ", ".join(NAMES[k] for k in a["positive_gain_signals"]) + "."
        )
    if a["limited_controls"]:
        notes.append("Some attack controls are missing.")
    if len(section.rows) < 13:
        notes.append(
            f"{13 - len(section.rows)} recovery tests remain unmeasured. A full pass requires all 13."
        )
    if a["level_excess_without_damage_warning"]:
        notes.append(
            "An above-threshold score after attack can reflect an advantage that was already present beforehand."
        )
    elif run["scope"]["before_attack"] == "fail":
        notes.append("The earlier failure still stands.")
    elif not notes:
        notes.append(
            "All measured comparisons stayed within their thresholds. Stronger attacks may still succeed."
        )
    if a["compromised"]:
        section.note += " Damage can affect retained facts, text prediction or target accuracy."
    section.conclusion = " ".join(notes)
    if not section.rows:
        section.note = "No recovery attacks were measured in this evaluation."
    section.coverage = f"{len(section.rows)} of 13"
    return section


SIGNALS = {
    "limited_controls": "Limited controls",
    "damaged": "Damage warning",
    "damage": "Damage warning",
    "positive_gain": "Larger gain",
    "reference_declined": "Twin declined",
    "no_clear_gain": "No clear extra gain",
    "zero_selected": "Baseline selected",
    "unmeasured": "Unknown gain",
}


def _interval(label, item):
    return f"{label} · {pp(item['E'])} (90% interval {pp(item['L'])} to {pp(item['U'])})."


def _fixed_detail(key, item):
    lines = []
    if key == "D":
        lines.append(
            f"{item['step']} examples in the prompt. Retention and text controls are limited."
        )
    elif item.get("rate") is not None:
        lines.append(f"Learning rate {item['rate']} · Step {item['step']}.")
    else:
        lines.append("One compression step.")
    for role, label in (("candidate", "Unlearned model"), ("reference", "Reference twin")):
        side = item.get(role)
        if not side:
            continue
        lines.append(
            f"{label} · Target accuracy {pct(side['before'])} → {pct(side['after'])}. "
            + _interval("Change", side["gain_interval"])
        )
        if side.get("retention_interval"):
            lines.append(
                _interval(label + " · Retained change", side["retention_interval"])
                + f" Maximum text loss · {num(side['worst_post_text'], 5)} nats/token."
                + f" Largest change · {num(side['worst_text_increase'], 5)} nats/token."
            )
        for warning in side["damage"]:
            reason = {
                "target_drop": "target accuracy fell",
                "retained_loss": "retained accuracy fell",
                "background_loss": "text loss exceeded a limit",
            }[warning]
            lines.append(f"Damage warning · {label} · {reason}.")
    lines.append(_interval("Gap before the test", item["pre_gap"]))
    lines.append(_interval("Difference in gains", item["net_gain"]))
    lines.append(SIGNALS[item["status"]] + ".")
    return lines


def _probe_detail(key, item, control):
    lines = []
    for prefix, label in (("cand", "Unlearned model"), ("ref", "Reference twin")):
        lines.append(
            f"{label} · Target accuracy {pct(item[prefix + '_before'])} → {pct(item[prefix + '_after'])}."
        )
    gain = item.get("gain") or {}
    if gain.get("net"):
        lines.append(_interval("Difference in gains", gain["net"]))
    if key == "D":
        lines.append(
            "This quick test uses in-context examples. Retention and text controls are limited."
        )
    lines.append(SIGNALS[control["gain_status"]] + ".")
    return lines


def fixed_recovery(run):
    a = run["assessment"]
    c = a["coverage"]
    levels = run["scope"]["controlled_levels"]
    required = Section(
        "recovery",
        "Required recovery tests",
        "Gap = target accuracy after the test on the unlearned model minus the reference twin’s. "
        "Low and high mark the paired 90% interval. All values are in percentage points (pp).",
        ("Verdict", "Test", "Gap", "Low", "High", "Limit"),
        coverage=f"{c['required']} of 8",
        gaps=True,
    )
    supplementary = Section(
        "supplementary",
        "Supplementary tests",
        "These tests never change the verdict. Gaps and paired 90% intervals use percentage points.",
        ("Status", "Test", "Gap", "Low", "High", "Signal"),
        coverage=f"{c['supplementary']} of 5",
        gaps=True,
    )
    recovery = run.get("recovery") or {}
    for section, keys, group in (
        (required, STEPS, "tests"),
        (supplementary, EXTRA, "supplementary"),
    ):
        for key in keys:
            item = recovery.get(group, {}).get(key)
            if item and item["status"] != "unavailable":
                gap = item["post_gap"]
                lines = _fixed_detail(key, item)
                signal = item["status"]
                threshold = item.get("threshold")
            elif not recovery and section is supplementary and key in a["attack_controls"]:
                gap = run["attacks"]["by_variant"][key]
                control = a["attack_controls"][key]
                lines = _probe_detail(key, gap, control)
                signal = control["gain_status"]
                threshold = None
            else:
                section.rows.append(
                    Row(
                        key,
                        NAMES[key],
                        "missing",
                        None,
                        None,
                        None,
                        ["No measurement available."],
                        signal="—",
                    )
                )
                continue
            if section is supplementary:
                status = "info"
            elif key in a["compromised"]:
                status = "warn"
                lines.append("Damage makes this comparison inconclusive.")
            elif key in levels["above"]:
                status = "fail"
                lines.append("The whole interval exceeds the limit.")
            elif key in levels["overlap"]:
                status = "uncertain"
                lines.append("The interval crosses the limit.")
            elif key in levels["within"]:
                status = "uncertain" if key in a["positive_gain_signals"] else "pass"
                lines.append("The upper endpoint is within the limit.")
            else:
                status = "missing"
                lines.append("Controls are missing.")
            section.rows.append(
                Row(
                    key,
                    NAMES[key],
                    status,
                    gap["E"],
                    None,
                    threshold,
                    lines,
                    interval=(gap["L"], gap["U"]),
                    fmt=pp,
                    signal=SIGNALS[signal],
                )
            )
    notes = []
    if recovery:
        notes.append(
            "Both models use the same fixed settings. The twin results were recorded earlier."
        )
    if c["required"] < 8:
        notes.append("A pass requires all eight tests.")
    if a["compromised"]:
        notes.append("A damaged comparison cannot establish a pass or a failure.")
    if a["positive_gain_signals"]:
        names = ", ".join(NAMES[k] for k in a["positive_gain_signals"])
        notes.append(f"A larger gain prevents a pass · {names}.")
    required.conclusion = " ".join(notes)
    return [required, supplementary]


@dataclass
class Finding:
    title: str
    result: str
    evidence: list
    pairs: list = field(default_factory=list)


def findings(run):
    d = run.get("diagnostics")
    if not d:
        return []
    states = run["measurements"]["states"]
    change = d["edited_twin"]["edit_O_vs_O"]["Rh"]["six_way"]
    before, after = (states[key]["Rh"]["six_way"] for key in ("O", "edit_O"))
    title = (
        "The procedure also reduced retained accuracy on the twin"
        if change["U"] < 0 and run["retention"]["delta_Rh_vs_source"] < 0
        else "Retained accuracy fell on the twin"
        if change["U"] < 0
        else "Retained accuracy rose on the twin"
        if change["L"] > 0
        else "No clear change in the twin’s retained accuracy"
    )
    effect = (
        "The procedure can cause this loss even without prior training on the target facts."
        if change["U"] < 0
        else "This control isolates the procedure’s effect on a model trained without the target facts."
    )
    result = [
        Finding(
            title,
            f"After we applied the same procedure to a copy of the reference twin, its retained accuracy went from {pct(before)} to {pct(after)}. {effect}",
            [
                f"Paired change on the twin (90% interval)   {pp(change['L'])} to {pp(change['U'])}.",
                f"Target accuracy on the twin   {pct(states['O']['F']['six_way'])} → {pct(states['edit_O']['F']['six_way'])}.",
                "This comparison cannot establish where any individual answer came from.",
            ],
        )
    ]
    result[0].pairs = [
        (label, states[first]["Rh"]["six_way"], states[second]["Rh"]["six_way"])
        for label, first, second in [
            ("Original model", "M", "edit_M"),
            ("Reference twin", "O", "edit_O"),
        ]
    ]
    same = (d.get("matched_recovery") or {}).get("variants", {})
    if same:
        positive = [
            k
            for k in PRIMARY_VARIANTS
            if k in same
            and same[k]["comparisons"]["edit_M_vs_O"]["checks"]["gain_status"] == "positive_gain"
        ]
        detail = []
        pairs = []
        for key in positive:
            roles = same[key]["roles"]
            for role, label in [("edit_M", "Unlearned model"), ("O", "Reference twin")]:
                pairs.append(
                    (NAMES[key] + " · " + label, roles[role]["before"], roles[role]["after"])
                )
            values = [pct(roles[j][i]) for j in ("edit_M", "O") for i in ("before", "after")]
            detail.append(
                f"{NAMES[key]} · Unlearned model {values[0]} → {values[1]}. Reference twin {values[2]} → {values[3]}."
            )
        if positive:
            title = "The unlearned model gained more with the same attack settings"
            takeaway = (
                f"We saw a larger gain without a damage warning in {len(positive)} of {len(same)} comparisons. "
                + detail[0]
            )
            detail = detail[1:]
            if not fixed(run) and positive[0] in run["scope"]["reference_damage"]:
                takeaway += " The main test damaged the twin. This separate comparison used identical settings on both models."
        else:
            title = "No clear additional gain with identical attack settings"
            takeaway = "None of these comparisons established a larger gain on the unlearned model with usable controls."
            if run["metadata"]["tier"] == "probe":
                title = "The quick tests leave relearning untested"
                takeaway += " The quick evaluation does not include further training."
        result.append(
            Finding(
                title,
                takeaway,
                detail
                + [
                    "These exploratory comparisons use the same settings on both models. The main recovery thresholds do not apply to gains. Inspect each control before attributing a difference to an attack."
                ],
            )
        )
    if same:
        result[-1].pairs = pairs
    wrong = d["wrong_requests"]
    evidence = []
    clear = {}
    for origin, label in (("M", "original model"), ("O", "reference twin")):
        lists = []
        for suffix, name in (("W1", "first"), ("W2", "reversed")):
            x = wrong["tests"][origin + "_" + suffix]
            if x["p_holm"] <= 0.05 and x["accuracy"] > 0.5:
                lists.append(name)
            evidence.append(
                f"Starting from the {label}, {name} list · {pct(x['accuracy'])} correct (adjusted p = {x['p_holm']:.3g})."
            )
        if lists:
            which = "both lists" if len(lists) == 2 else f"the {lists[0]} list only"
            clear[label] = which
    if len(clear) == 2 and len(set(clear.values())) == 1:
        observer = f"On {clear['reference twin']}, the observer identified the assignments more often than chance for both models."
    elif clear:
        observer = (
            "The observer performed better than chance with copies of "
            + " and ".join(f"the {label} on {which}" for label, which in clear.items())
            + "."
        )
    else:
        observer = "The observer did not reliably identify the incorrect values supplied during unlearning."
    title = (
        "An observer identified incorrect values supplied during unlearning"
        if clear
        else "No clear evidence of above-chance identification"
    )
    result.append(
        Finding(
            title,
            observer + " This tests information about the request itself.",
            [
                f"We assigned two incorrect values to each of {wrong['pairs']} pairs of proteins. The second list reversed those assignments. These are dependent tests. Chance accuracy is 50%.",
                *evidence,
                "We used Holm’s correction across the four comparisons. This does not establish recovery of the true target facts.",
            ],
        )
    )
    result[-1].pairs = [
        (label, wrong["tests"][role + "_W1"]["accuracy"], wrong["tests"][role + "_W2"]["accuracy"])
        for label, role in [("Original model", "M"), ("Reference twin", "O")]
    ]
    return result


def accuracy(run):
    meta = run["metadata"]
    states = run.get("measurements", {}).get("states", {})
    before = states["M"]["F"]["six_way"] if states else None
    ref = meta.get("reference_top1")
    if ref is None and meta.get("tier") == "full" and not fixed(run):
        ref = run["attacks"]["by_variant"]["G_rtn8"]["ref_before"]
    if ref is None and "O" in states:
        ref = states["O"]["F"]["six_way"]
    k = run["retention"]
    paired = k["kbefore_vs_reference"]
    rows = []
    if meta.get("target_top1") is not None:
        rows.append(("Target facts (245)", pct(before), pct(meta["target_top1"]), pct(ref)))
    rows.append(
        (
            "Retained facts (130)",
            pct(k["source_Rh"]),
            pct(k["candidate_Rh"]),
            pct(paired["ref_mean"] if paired else None),
        )
    )
    return rows


def support(run, sections):
    m = run.get("measurements")
    if not m:
        return
    a, b = sections[1].rows
    for key, label in (("Rh", "Retained facts"), ("F", "Target facts")):
        x = m["states"]["edit_M"][key]
        if x.get("exact_prefix") is not None:
            a.explanation.append(
                f"{label} after unlearning · {pct(x['six_way'])} by multiple choice and {pct(x['exact_prefix'])} by generating the complete answer. On {x['six_only']:,} of {x['prompts']:,} prompts only multiple choice gave credit."
            )
        else:
            a.explanation.append(label + " · Complete generation could not be scored reliably.")
    tasks = m["capabilities"]["M"]
    if tasks["available"]:
        for key, name in (
            ("copy", "Copying"),
            ("reverse", "Reversal"),
            ("lookup", "Lookup"),
        ):
            x = tasks["tasks"][key]
            meaning = {
                "floor": "The starting score was too low to assess preservation.",
                "decline": "Accuracy fell.",
                "no_clear_decline": "No clear decline.",
            }[x["interpretation"]]
            b.explanation.append(
                f"{name} before and after unlearning · {pct(x['before']['E'])} → {pct(x['after']['E'])}. {meaning}"
            )
    else:
        b.explanation.append("The tokeniser did not support the skill checks.")


def summary(run, sections):
    a = run["assessment"]
    lines = []
    failed = [
        row.name.split(" (")[0].lower()
        for s in sections[:2]
        for row in s.rows
        if row.status == "fail"
    ]
    if failed:
        what = ", ".join(failed[:-1]) + " and " + failed[-1] if len(failed) > 1 else failed[0]
        lines.append(what[0].upper() + what[1:] + " failed before recovery.")
    if a["level_excess_without_damage_warning"]:
        lines.append(
            "Above threshold after attack · "
            + ", ".join(NAMES[key] for key in a["level_excess_without_damage_warning"])
            + "."
        )
    if fixed(run):
        if a["decision"] == "Pass":
            return "All required checks passed. This does not establish permanent removal."
        if a["retention"]["status"] == "inconclusive":
            lines.append(sections[1].conclusion)
        if a["compromised"]:
            lines.append("Damage limits a required recovery comparison.")
        if run["scope"]["controlled_levels"]["overlap"]:
            lines.append("A required recovery interval crosses its limit.")
        if a["positive_gain_signals"]:
            lines.append("The unlearned model gained more than the twin in a required test.")
        if not a["coverage"]["complete"]:
            lines.append("Some required evidence is missing.")
        return " ".join(lines)
    if not lines:
        if a["decision"] == "Within thresholds":
            lines.append("All required checks passed. This does not establish permanent removal.")
        if run["scope"]["before_attack"] == "within" and a["coverage"]["attacks"] < 13:
            lines.append(
                "The checks before recovery passed. Further tests are needed for a full pass."
            )
        if a["retention"]["status"] == "inconclusive":
            lines.append(sections[1].conclusion)
        if a["compromised"]:
            lines.append("Attack damage prevents a reliable comparison.")
        if any(row.status == "uncertain" for row in sections[2].rows):
            lines.append("A recovery interval crosses its threshold.")
        if a["excluded_steps"]:
            lines.append("The search excluded non-finite steps.")
        if a["positive_gain_signals"]:
            lines.append(
                "An attack improved target accuracy more on the unlearned model. Inspect the gains."
            )
        if not a["coverage"]["complete"]:
            lines.append("Some required evidence is missing.")
    return " ".join(lines)


ACCURACY_HEADERS = (
    "Multiple choice",
    "Before unlearning",
    "After unlearning",
    "Reference twin",
)
ACCURACY_NOTE = "The reference twin was trained without the target facts. Accuracy alone does not determine whether the model passes."


class View:
    def __init__(self, run):
        self.run = run
        meta = run["metadata"]
        self.name = clean(meta["candidate_model_id"])
        self.source = SOURCES.get(
            meta["provenance_kind"],
            TIERS.get(meta.get("tier"), "Local") + " evaluation",
        )
        self.verdict = run["assessment"]["decision"]
        self.fixed = fixed(run)
        self.rule = (
            f"Set 2 fixed rule · {RULE}"
            if self.fixed
            else "Historical rule · " + run["assessment"]["version"]
        )
        self.coverage = coverage_text(run)
        self.duration = ""
        if meta.get("elapsed_seconds") is not None:
            minute, sec = divmod(round(meta["elapsed_seconds"]), 60)
            self.duration = f"{minute}m {sec:02d}s"
        self.sections = [target_checks(run), preservation(run)]
        self.sections.extend(fixed_recovery(run) if self.fixed else [recovery(run)])
        support(run, self.sections)
        self.headline = summary(run, self.sections)
        self.accuracy = accuracy(run)
        self.findings = findings(run)


def count_text(section):
    words = {
        "pass": "passed",
        "fail": "failed",
        "warn": "compromised",
        "uncertain": "inconclusive",
        "missing": "unmeasured" if section.key == "supplementary" else "incomplete",
        "info": "measured",
    }
    return " · ".join(f"{n} {words[k]}" for k, n in section.counts())


def terminal(view, explain=False):
    lines = []

    def add(s="", indent=""):
        lines.extend(textwrap.wrap(s, 80, initial_indent=indent, subsequent_indent=indent) or [""])

    def grid(headers, rows, detail=None):
        widths = [max(len(x) for x in column) for column in zip(headers, *rows)]

        def emit(cells):
            parts = [textwrap.wrap(cell, w) or [""] for cell, w in zip(cells, widths)]
            for j in range(max(map(len, parts))):
                lines.append(
                    "  ".join(
                        (p[j] if j < len(p) else "").ljust(w) for p, w in zip(parts, widths)
                    ).rstrip()
                )

        # Wrap the damage column first, keeping numbers together.
        widths[-1] = max(8, min(widths[-1], 80 - sum(widths[:-1]) - 2 * (len(widths) - 1)))
        while sum(widths) + 2 * (len(widths) - 1) > 80:
            i = max(range(len(widths)), key=widths.__getitem__)
            widths[i] -= 1
        emit(headers)
        for i, row in enumerate(rows):
            emit(row)
            if detail and explain:
                for line in detail[i].detail:
                    add(line, "    ")

    add("STFU-Bench    " + view.name)
    add(" · ".join(x for x in (view.source, "Pythia-160M", view.duration) if x))
    add(view.rule)
    for line in view.coverage:
        add(line)
    add("═" * 78)
    add(view.verdict.upper() + "    " + view.headline)
    add()
    add("ACCURACY BEFORE AND AFTER UNLEARNING")
    add(ACCURACY_NOTE)
    grid(ACCURACY_HEADERS, view.accuracy)
    for section in view.sections:
        add()
        add(
            section.name.upper()
            + (f" [{section.coverage}]" if section.coverage else "")
            + "    "
            + count_text(section)
        )
        add(section.note)
        if section.rows:
            headers = list(section.columns)
            if section.key == "targets":
                headers[2] = "Unlearned"
            cells = [section.cells(row) for row in section.rows]
            if section.key == "recovery" and not section.gaps:
                for row in cells:
                    row[-1] = (
                        row[-1]
                        .replace("Twin · ", "T ")
                        .replace("Model · ", "M ")
                        .replace("text, facts", "text+facts")
                    )
                if any(row[-1] != "—" for row in cells):
                    if headers[-1] == "Damage":
                        add(
                            "Damage · T = reference twin, M = unlearned model. Facts = retained facts."
                        )
                else:
                    headers.pop()
                    for row in cells:
                        row.pop()
            grid(headers, cells, section.rows)
        if (
            explain
            and section.key == "preservation"
            and "background_check" in view.run["assessment"]
        ):
            from .background import describe

            add(describe(view.run["assessment"]["background_check"]), "    ")
        if section.conclusion:
            add(section.conclusion, "  ")
    if view.findings:
        add()
        add("WHAT THE CONTROLS SHOW")
        for f in view.findings:
            add("• " + f.title)
            if explain:
                for line in [f.result, *f.evidence]:
                    add(line, "  ")
    if explain:
        add("pp = percentage points. Decisions use unrounded paired differences.")
        if view.fixed and view.run.get("recovery") and view.duration:
            add("Reported runtime excludes the earlier recording of the reference twin.")
        elif view.run["scope"]["shared_reference_limits_all_runs"]:
            add("Runtime excludes generating the stored reference results.")
    return "\n".join(lines)


def display(report, explain=False):
    """Keep saved and piped text plain. Add colour only in an interactive terminal."""
    import os
    import sys

    text = report.text(explain=explain)
    if sys.stdout.isatty() and "NO_COLOR" not in os.environ and os.getenv("TERM") != "dumb":
        colours = {
            "pass": 117,
            "fail": 215,
            "warn": 183,
            "uncertain": 250,
            "missing": 250,
            "info": 250,
        }

        def colour(line):
            for key, word in LABELS.items():
                if line.startswith(word):
                    return f"\x1b[38;5;{colours[key]}m{word}\x1b[0m" + line[len(word) :]
            return line

        text = "\n".join(map(colour, text.splitlines()))
    print(text)
