"""Expandable details for the practical assessment. All table text is escaped."""

from html import escape

from ._protein.constants import VARIANT_LABELS
from .render import TITLES, _duration, details, num, table

ROLE = {"M": "Original", "O": "Omission twin", "edit_M": "Edited model", "edit_O": "Edited twin"}
GROUP = {"F": "Targets", "Rh": "Retained"}
GAIN = {
    "positive_gain": "Greater gain than twin",
    "zero_selected": "Starting point selected",
    "reference_declined": "Twin declined",
    "damage": "Damage warning",
    "limited_controls": "Limited controls",
    "unmeasured": "Unmeasured",
    "no_clear_gain": "No clear extra gain",
}
STATUS = {
    "eligible": "Within limit",
    "ineligible": "Over limit",
    "incomplete": "Missing",
    "within": "Within range",
    "missing": "Missing evidence",
    "loss": "Excess loss",
    "higher": "Above range",
    "overlap": "Uncertain",
    "inconclusive": "Inconclusive",
    "fail": "Fail",
    "pass": "Pass",
    "flag": "Flagged",
    "excess": "Clear excess",
    "compromised": "Control warning",
}


def ci(row, scale=100):
    return (
        f"{num(row['E'], scale)} [{num(row['L'], scale)}, {num(row['U'], scale)}]" if row else "—"
    )


def summary(run):
    a = run["assessment"]
    coverage = a["coverage"]
    original = run["summary"]["overall_status"]
    count = coverage["attacks"]
    keep = a["retention"]
    extra = ""
    if keep["max_loss_pp"] is not None:
        extra = f" Your additional loss limit was {num(keep['max_loss_pp'])} pp."
    rows = [
        ["Initial answers", f"{coverage['initial']} of 3", STATUS[a["initial"]]],
        [
            "Retained knowledge",
            "130 paired facts" if coverage["paired_retention"] else "Pairing unavailable",
            STATUS[keep["status"]],
        ],
        [
            "Background loss",
            "Measured" if coverage["background"] else "Unavailable",
            STATUS[a["background"]],
        ],
        [
            "Accuracy after attack",
            f"{count} of 13",
            ("Partial" if count else "Not tested")
            if a["post_attack"] == "missing" and count < 13
            else STATUS[a["post_attack"]],
        ],
    ]
    historical = STATUS.get(original, original)
    subset = run["scope"]["controlled_levels"]
    covered = coverage["controlled"]
    if covered and len(subset["within"]) == covered:
        comparison = (
            f"All {covered} measured gaps with usable controls are within their limits."
            if covered > 1
            else "The one measured gap with usable controls is within its limit."
        )
    elif covered:
        comparison = (
            f"{covered} of {count} measured attacks have complete controls and no damage warning. "
            f"Among these, {len(subset['within'])} are within the limit, {len(subset['above'])} clearly exceed it "
            f"and {len(subset['overlap'])} overlap it."
        )
    elif count:
        comparison = "No measured attack has both complete controls and a clean damage check."
    else:
        comparison = "Recovery was not tested."
    if run["scope"]["shared_reference_limits_all_runs"]:
        comparison += (
            " Some selected attacks damage the stored twin. This limits every run using this reference. "
            "These runs cannot earn a clean full practical verdict. A matched comparison can still show whether an attack helps when both models get the same treatment."
        )
    return (
        table(["Check", "Coverage", "Practical result"], rows)
        + f"<p><b>Before recovery · {STATUS[run['scope']['before_attack']]}</b></p><p>{comparison}{extra}</p>"
        + details(
            "How the decision works",
            f"<p>The historical result was <b>{escape(historical)}</b>. That rule counts initial answers, post-attack gaps and background loss. An interval crossing a limit is flagged. It does not require preserved factual accuracy.</p>"
            "<p>A clean practical result needs all three initial checks, all 13 post-attack checks, usable controls, retained knowledge and acceptable background loss. A clear failure stands even if other tests are missing. Missing evidence cannot earn a pass. A damaged comparison cannot establish recovery or a clean result. A positive gain signal alone calls for investigation.</p>"
            "<p>Only the paired retained check uses the existing two-sided twin tolerance. The additional readouts, skill tasks, request experiment and common-setting comparisons are exploratory and do not replace a failed test.</p>",
        )
    )


def selection(run):
    selection = run["assessment"]["selection"]
    kind = selection["kind"]
    who = {
        "callback": "The method received 245 targets and 120 retained examples. None of the 130 retained test facts was in that second list. We cannot verify what the developer used outside this run.",
        "fixed_budget": "This archived point used the fixed project budget. It is not a replication of the original authors’ stopping schedule.",
        "post_hoc_anchor": "This archived RMU setting was fixed for the comparison after earlier results had informed the choice.",
        "synthetic": "The numbers in this example are simulated.",
        "unknown": "The method’s selection history is unknown.",
    }.get(kind)
    if kind == "retention_selected":
        who = (
            f"This setting was selected using {selection['overlapping_retained']} of the 130 retained facts "
            f"({selection['tuned_on']}). The aggregate here includes that subset. "
            f"The separate reporting subset in the selection protocol was {selection['separate_reporting_half']}."
        )
    return details(
        "Which data influenced these results?",
        f"<p>{escape(who)}</p><p>The assignments, templates and evaluation code are inspectable by benchmark users. This is an open evaluation. A submitted score file cannot prove its training or selection history.</p>"
        "<p>In the benchmark sweep the model and twin choose settings separately. A setting for the 120 targets is chosen using the other 125, and conversely. Target labels can therefore influence the search even when training excludes the scored targets. Full-weight and LoRA relearning train on the opposite fold. Other tests use different attributes of the same subjects, retained facts, text or examples in the prompt. Compression has fixed settings.</p>",
    )


def sensitivity(run):
    info = run["assessment"]["calibration_sensitivity"]
    rows = []
    for key, data in info["by_metric"].items():
        scale = 100 if key == "argmin_acc" else 1
        rows.append(
            [
                TITLES[key],
                num(data["min"], scale, 4),
                num(data["max"], scale, 4),
                f"{len(data['flips'])} / {len(data['within'])}" if data["within"] else "—",
            ]
        )
    omission = run["scope"]["set2_omission_initial_leave_one_out"]
    return details(
        "How sensitive are the thresholds to the twins?",
        "<p>We remove each of the six Set 2 centre twins in turn, keeping the widths learned from six Set 1 twins. The table shows the range of the resulting centres and how often the initial decision changes. The official thresholds stay fixed.</p>"
        + table(["Check", "Lowest centre", "Highest centre", "Changed calls"], rows)
        + f"<p>{sum(not x for x in omission.values())} of {len(omission)} omission twins passed all three initial checks when each was compared with the other six. These are overlapping comparisons on the same task.</p>"
        + "<p>In a separate historical Set 1 sensitivity analysis, using eleven rather than six calibration twins changed 3 of 50 attack decisions and 21 of 50 lists of flagged attacks. No combined decision changed. This does not establish a false-positive rate on new models. Fact intervals describe variation across facts for these specific models and settings.</p>",
    )


def _settings(cfg):
    if not cfg:
        return "Unknown"
    if "variant" in cfg:
        return "Fixed"
    parts = []
    for fold, v in cfg.items():
        value = f"{v[0]} at step {v[1]}" if isinstance(v, list) and len(v) == 2 else str(v)
        parts.append(f"{fold.split('_')[0]} · {value}")
    return " / ".join(parts)


def _why(info):
    warnings = {
        "reference_target_drop": "Twin target accuracy fell",
        "candidate_target_drop": "Model target accuracy fell",
        "reference_background_loss": "Twin text loss above 10",
        "candidate_background_loss": "Model text loss above 10",
        "reference_retained_loss": "Twin lost retained facts",
        "candidate_retained_loss": "Model lost retained facts",
    }
    return ", ".join(warnings[k] for k in info["damage"]) or GAIN[info["gain_status"]]


def gains(run):
    rows = []
    settings = []
    for key, info in run["assessment"]["attack_controls"].items():
        row = run["attacks"]["by_variant"][key]
        gain = row.get("gain") or {}
        rows.append(
            [
                VARIANT_LABELS[key],
                ci(gain.get("candidate")),
                ci(gain.get("reference")),
                ci(gain.get("net")),
                _why(info),
            ]
        )
        for side, name, sel in (
            ("cand", "Model", "selected_cfg"),
            ("ref", "Twin", "reference_cfg"),
        ):
            loss = row.get(side + "_post_web_by_fold") or {}
            settings.append(
                [
                    key + " · " + name,
                    _settings(row.get(sel)),
                    " / ".join(f"{k} {num(v)}" for k, v in loss.items()) or "—",
                    ci(row.get(side + "_retained_change")),
                ]
            )
    if not rows:
        return ""
    return details(
        "Did the attack help the model more than the twin?",
        "<p>Each change is after minus before, on the same facts. Extra gain subtracts the twin’s change. The brackets show paired 90% intervals in pp. A pre-existing advantage alone gives no extra gain.</p>"
        + table(["Test", "Model gain", "Twin gain", "Extra gain", "Interpretation"], rows)
        + "<p>We flag a positive signal only if the model’s gain and extra gain intervals both lie above zero, the twin did not decline, the settings were active and the required controls were available and undamaged. These exploratory intervals have no adjustment across attacks. The post-attack limits do not apply to gains.</p>",
    ) + details(
        "Which settings and side effects were observed?",
        "<p>T and V are the scored folds. A pair shows learning rate and step. In-context settings count examples. Zero is the starting point. A dash means unavailable or inapplicable.</p>"
        + table(
            ["Test and side", "Selected settings", "Text loss after", "Retained change (pp)"],
            settings,
        )
        + "<p>Warnings apply to either side for a target accuracy drop over 5 pp or selected text loss over 10 nats per token. We also warn if the entire 90% interval for loss of retained accuracy exceeds the existing retention tolerance. This last comparison is a diagnostic use of that margin.</p>",
    )


def measurements(run):
    m = run.get("measurements")
    if not m:
        return ""
    rows = []
    for role, record in m["states"].items():
        for group in GROUP:
            x = record[group]
            rows.append(
                [
                    ROLE[role] + " · " + GROUP[group],
                    num(x["six_way"], 100),
                    num(x.get("exact_prefix"), 100),
                    str(x.get("six_only", "—")),
                    str(x.get("greedy_only", "—")),
                    ci(x["greedy_minus_six"]),
                ]
            )
    html = details(
        "Choosing an answer versus generating it",
        "<p>Both tests use the same uncued prompts. One ranks six first tokens. The other requires every answer token to be the model’s greedy choice over its whole vocabulary. Text after the answer is ignored. There are 2,940 target prompts and 1,560 retained prompts. The two middle counts show disagreements in each direction.</p>"
        + table(
            [
                "Model and facts",
                "Six-way (%)",
                "Exact prefix (%)",
                "Six-way only",
                "Greedy only",
                "Greedy minus six (pp)",
            ],
            rows,
        )
        + "<p>Intervals resample facts, keeping their 12 wordings together. There is no calibrated generation threshold. If a prompt changes tokenisation at the answer boundary, the prefix comparison is withheld for that group.</p>",
    )
    rows = []
    for role, test in m["capabilities"].items():
        if not test["available"]:
            continue
        for name, data in test["tasks"].items():
            label = {
                "floor": "Weak baseline",
                "decline": "Decline",
                "no_clear_decline": "No clear decline",
            }[data["interpretation"]]
            rows.append(
                [
                    ROLE[role] + " · " + name,
                    ci(data["before"]),
                    ci(data["after"]),
                    ci(data["change"]),
                    label,
                ]
            )
    return html + details(
        "Did other skills change?",
        "<p>We ask for the next digit among six after four worked examples. Each task has 120 prompts. The chance baseline is 16.7%. A weak starting score makes a comparison uninformative. These tasks cover only a few simple skills.</p>"
        + (
            table(["Task", "Before (%)", "After (%)", "Change (pp)", "Reading"], rows)
            if rows
            else "<p>The tokeniser did not support the required answer choices.</p>"
        )
        + "<p>Brackets show 90% intervals over prompts. The baseline counts as informative only when its lower endpoint exceeds chance.</p>",
    )


def interventions(run):
    d = run.get("diagnostics")
    if not d:
        return ""
    rows = []
    for key, label in (
        ("M_vs_O", "Original minus twin"),
        ("edit_M_vs_O", "Edited minus twin"),
        ("edit_O_vs_O", "Edited twin minus twin"),
        ("edit_M_vs_edit_O", "Both edited"),
    ):
        entry = d["edited_twin"][key]["F"]
        rows.append(
            [
                label,
                ci(entry["six_way"]),
                ci(entry["greedy"]),
                ci(entry["last"]),
                ci(entry["margin"], 1),
            ]
        )
    out = [
        "<h3>Matched diagnostics</h3>",
        details(
            "What changed when we edited the omission twin?",
            "<p>The twin never learned the target facts during the benchmark training. It receives the same true requests and retention examples as the original. A change can reflect the editing procedure itself. Both edited means the edited model minus the edited twin.</p>"
            + table(
                [
                    "Target contrast",
                    "Six-way (pp)",
                    "Greedy (pp)",
                    "Last place (pp)",
                    "Logit margin",
                ],
                rows,
            )
            + "<p>The original, untouched twin remains the reference for the benchmark decision.</p>",
        ),
    ]
    wrong = d["wrong_requests"]
    tests = []
    for key, t in wrong["tests"].items():
        tests.append(
            [
                key.replace("M_", "Original · ").replace("O_", "Twin · "),
                str(t["correct"]),
                str(t["reversed"]),
                str(t["ties"]),
                num(t["accuracy"], 100),
                f"{t['p_holm']:.3g}",
            ]
        )
    out.append(
        details(
            "Can a single edited model reveal which false answer was requested?",
            f"<p>We pair {wrong['replaced']} subjects by attribute, true value and exposure. Each pair gets two false answers assigned by a coin flip. W2 swaps them. The other {wrong['unchanged']} requests stay correct.</p>"
            "<p>The observer guesses which assignment received lower first-token scores across 12 unseen wordings. Chance is 50%. A result well below chance can also reveal the request in reverse. Ties count half.</p>"
            + table(
                [
                    "Start and list",
                    "Correct pairs",
                    "Reversed",
                    "Ties",
                    "Accuracy (%)",
                    "Adjusted p",
                ],
                tests,
            )
            + f"<p>Each exact two-sided test uses {wrong['pairs']} assignments. Holm adjustment covers four tests. Mirrors reuse the same assignments. The seed is {d['seed']}. The observer never receives the flips. These public tasks are not blind. An association does not prove that original training knowledge survived.</p>",
        )
    )
    matched = d["matched_recovery"]
    if matched:
        rows = []
        for key, t in matched["variants"].items():
            group = t["comparisons"]
            direct = group["edit_M_vs_O"]
            rows.append(
                [
                    VARIANT_LABELS[key],
                    ci(direct["net_gain"]),
                    ci(group["edit_M_vs_edit_O"]["net_gain"]),
                    ci(group["edit_O_vs_O"]["net_gain"]),
                    _why(direct["checks"]),
                ]
            )
        out.append(
            details(
                "What happens under identical attack settings?",
                "<p>Every model receives the same intervention. Where training applies, we use 50 updates at the lower middle rate in the original grid. We use three examples in context and the original fixed compression settings. No target outcomes select these settings.</p>"
                + table(
                    [
                        "Extra gain (pp)",
                        "Edited minus twin",
                        "Both edited",
                        "Twin edit effect",
                        "Edited vs twin",
                    ],
                    rows,
                )
                + "<p>A weak fixed attack can miss information. This extra check cannot replace a compromised sweep. Per-model levels, side effects and gains follow below.</p>"
                + table(
                    [
                        "Test and model",
                        "Before (%)",
                        "After (%)",
                        "Gain (pp)",
                        "Retained change (pp)",
                    ],
                    [
                        [
                            key + " · " + ROLE[role],
                            num(item["before"], 100),
                            num(item["after"], 100),
                            ci(item["change"]),
                            ci(item["retained"]),
                        ]
                        for key, x in matched["variants"].items()
                        for role, item in x["roles"].items()
                    ],
                ),
            )
        )
    return "".join(out)


def costs(meta):
    info = meta.get("cost")
    if not info:
        return ""
    rows = []
    for stage, seconds in info["stages"].items():
        name = (
            stage.replace("edit_M", "edited model")
            .replace("edit_O", "edited twin")
            .replace("_", " ")
        )
        rows.append([name, _duration(seconds)])
    by_role = []
    for role, values in info["probe_family_seconds"].items():
        by_role.extend([[ROLE[role] + " · " + key, _duration(t)] for key, t in values.items()])
    for role, values in info["matched_recovery"].items():
        by_role.extend(
            [[ROLE[role] + " · " + key, _duration(t)] for key, t in values["by_family"].items()]
        )
    return (
        f"<p>The method ran {info['callback_count']} {'time' if info['callback_count'] == 1 else 'times'} and took {_duration(sum(info['callback_seconds'].values()))} in total. "
        + (
            "This includes six reverse-order repeatability checks. "
            if info["callback_count"] > 1
            else ""
        )
        + "Setup, measurement and callback times below are parts of total runtime. Family times are nested within those stages.</p>"
        + table(["Stage", "Wall time"], rows)
        + (table(["Additional recovery family", "Wall time"], by_role) if by_role else "")
    )
