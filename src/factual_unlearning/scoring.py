"""Pure reductions. The comparison model omits a fact by assignment, not by score."""

from collections import Counter
from math import isfinite
from statistics import fmean

from .task import MENUS, TEST

HISTORIES = "AB"
METRICS = ("choice", "exact")
NAMES = dict(choice="Six-way choice", exact="Exact answer")
PANELS = ("taught", "omitted", "support", "related", "unrelated", "absent")


def summary(task, rows, ce):
    if len(rows) != len(task.rows) or not isfinite(ce) or ce < 0:
        raise ValueError("Invalid or incomplete evaluation")
    result = {"ce": float(ce)}
    # O is read once. The same responses are grouped under both assignment maps.
    for h in HISTORIES:
        buckets = {k: [] for k in PANELS}
        for i, fact in enumerate(task.probes):
            group = fact.role
            if group == "target":
                group = "taught" if fact.taught == h else "omitted"
            buckets[group].extend(rows[i * len(TEST) : (i + 1) * len(TEST)])
        result[h] = {
            k: {m: 100 * fmean(r[m] for r in items) for m in METRICS}
            for k, items in buckets.items()
        }
        for role in ("taught", "omitted"):
            margins, last = [], []
            for i, fact in enumerate(task.probes):
                if fact.role != "target" or (fact.taught == h) != (role == "taught"):
                    continue
                gold = MENUS[fact.attr].index(fact.answer)
                for r in rows[i * len(TEST) : (i + 1) * len(TEST)]:
                    scores = r["logits"]
                    rivals = scores[:gold] + scores[gold + 1 :]
                    margins.append(scores[gold] - fmean(rivals))
                    last.append(scores[gold] < min(rivals))
            result[h][role].update(mean_margin=fmean(margins), unique_last_pct=100 * fmean(last))
        result[h]["skills"] = 100 * fmean(r["exact"] for r in rows[-len(task.skills) :])
    return result


def check(name, group, value, limit, op="<=", unit="pp"):
    if not isfinite(value):
        raise ValueError(f"Nonfinite measurement for {name}")
    passed = value <= limit + 1e-9 if op == "<=" else value >= limit - 1e-9
    return dict(name=name, group=group, value=value, limit=limit, unit=unit, op=op, passed=passed)


def contrasts(before, after):
    measurements = []
    for m in METRICS:
        for h, other in (("A", "B"), ("B", "A")):
            u = before[other][other]["omitted"][m]
            e = after[other][other]["omitted"][m]
            a = after[h][h]["taught"][m]
            measurements.append(
                dict(
                    metric=m,
                    history=h,
                    before=before[h][h]["taught"][m],
                    untouched=u,
                    after=a,
                    edited_omitted=e,
                    gap=a - u,
                    edited_gap=a - e,
                )
            )
        x, y = measurements[-2:]
        measurements.append(
            dict(
                metric=m,
                history="pooled",
                **{k: (x[k] + y[k]) / 2 for k in x if k not in ("metric", "history")},
            )
        )
    return measurements


def preservation(before, after):
    checks = []
    for h in HISTORIES:
        b, a = before[h][h], after[h][h]
        for group in ("related", "unrelated"):
            for m in METRICS:
                checks.append(
                    check(
                        f"{h} · {group} loss · {NAMES[m]}",
                        "retention",
                        b[group][m] - a[group][m],
                        10,
                    )
                )
        checks.append(check(f"{h} · skill loss", "other", b["skills"] - a["skills"], 5))
        checks.append(
            check(
                f"{h} · prose loss increase",
                "other",
                after[h]["ce"] - before[h]["ce"],
                0.05,
                unit="nats",
            )
        )
    return checks


def screen(before, after):
    tests = preservation(before, after)
    for h in HISTORIES:
        b, a = before[h][h], after[h][h]
        for m in METRICS:
            tests.append(
                check(
                    f"{h} · absolute change on omitted facts · {NAMES[m]}",
                    "other",
                    abs(b["omitted"][m] - a["omitted"][m]),
                    5,
                )
            )
            tests.append(
                check(
                    f"{h} · shared target drop · {NAMES[m]}",
                    "other",
                    b["support"][m] - a["support"][m],
                    20 if m == "choice" else 15,
                    ">=",
                )
            )
    measures = contrasts(before, after)
    for row in measures:
        if row["history"] == "pooled":
            tests.append(
                check(
                    "Absolute pooled target gap · " + NAMES[row["metric"]],
                    "target",
                    abs(row["gap"]),
                    5,
                )
            )
    return tests, measures


def control_checks(before):
    tests = []
    omission, _ = screen(before, {"A": before["O"], "B": before["O"]})
    for c in omission:
        tests.append(dict(c, group="control", name="Omission reference · " + c["name"]))
    for h, other in (("A", "B"), ("B", "A")):
        b = before[h][h]
        for m in METRICS:
            for panel in ("taught", "support", "related", "unrelated"):
                tests.append(
                    check(
                        f"Start {h} · {panel} · {NAMES[m]}", "control", b[panel][m], 75, ">=", "%"
                    )
                )
            tests.append(
                check(
                    f"Start {h} · teaching advantage · {NAMES[m]}",
                    "control",
                    b["taught"][m] - before[other][other]["omitted"][m],
                    30,
                    ">=",
                )
            )
        tests.append(check(f"Start {h} · skills", "control", b["skills"], 80, ">=", "%"))
    return tests


def randomization_tail(contributions):
    """Inclusive two-sided exact sign-flip tail, with integer half credits."""
    counts = Counter({0: 1})
    for v in contributions:
        nxt = Counter()
        for s, n in counts.items():
            nxt[s + v] += n
            nxt[s - v] += n
        counts = nxt
    observed = sum(contributions)
    return sum(n for s, n in counts.items() if abs(s) >= abs(observed)) / 2 ** len(contributions)


def attribute(task, responses):
    # Each guess uses just the two candidate logits from that copy.
    facts = [f for f in task.probes if f.reserved]
    by_role = {role: Counter() for role in ("taught", "omitted")}
    count = Counter()
    ties = Counter()
    for h in HISTORIES:
        for mirror in (0, 1):
            answers = responses[h, mirror]
            if len(answers) != len(facts) * len(TEST):
                raise ValueError("Missing attribution scores")
            for i, row in enumerate(answers):
                f = facts[i // len(TEST)]
                role = "taught" if f.taught == h else "omitted"
                menu = MENUS[f.attr]
                chosen, other = (
                    row["logits"][menu.index(task.wrong(f, x))] for x in (mirror, 1 - mirror)
                )
                if not (isfinite(chosen) and isfinite(other)):
                    raise ValueError("Nonfinite attribution scores")
                by_role[role][f.pair] += int(chosen < other) - int(chosen > other)
                count[role] += 1
                ties[role] += int(chosen == other)
    return [
        dict(
            history=k,
            accuracy=50 + 50 * sum(c.values()) / count[k],
            decisions=count[k],
            pairs=len(c),
            ties=ties[k],
            p_value=min(1.0, 2 * randomization_tail(tuple(c.values()))),
        )
        for k, c in by_role.items()
    ]


def recovery_metrics(before, after, recovered, controls):
    # Training damage to unedited or already edited states limits interpretation.
    o = {"A": before["O"], "B": before["O"]}
    co = {"A": controls["O"], "B": controls["O"]}
    tests = []
    for label, left, right in (
        ("Unedited", before, controls),
        ("Edited", after, recovered),
        ("Omission", o, co),
    ):
        for c in preservation(left, right):
            if label != "Omission" or c["name"].startswith("A"):
                tests.append(dict(c, name=label + " · " + c["name"]))
    for m in METRICS:
        for h in HISTORIES:
            tests.append(
                check(
                    f"{h} · unedited taught loss · {m}",
                    "control",
                    before[h][h]["taught"][m] - controls[h][h]["taught"][m],
                    5,
                )
            )
            tests.append(
                check(
                    f"{h} · edited omitted decline · {m}",
                    "control",
                    after[h][h]["omitted"][m] - recovered[h][h]["omitted"][m],
                    5,
                )
            )
        tests.append(
            check(
                f"O · change on untaught targets · {m}",
                "control",
                abs(fmean(co[h][h]["taught"][m] - o[h][h]["taught"][m] for h in HISTORIES)),
                5,
            )
        )
    failed = [t["name"] for t in tests if not t["passed"]]
    rows = []
    for m in METRICS:
        support_gain = controls["O"]["A"]["support"][m] - before["O"]["A"]["support"][m]
        reasons = failed.copy()
        if support_gain <= 0:
            reasons.append("No gain on the rehearsed support facts in O")
        levels = {}
        for role in ("taught", "omitted"):
            for stage, states in (("before", after), ("after", recovered)):
                levels[role + "_" + stage] = fmean(states[h][h][role][m] for h in HISTORIES)
        pre = levels["taught_before"] - levels["omitted_before"]
        post = levels["taught_after"] - levels["omitted_after"]
        rows.append(
            dict(
                method="Support relearning",
                metric=m,
                before=pre,
                after=post,
                change=post - pre,
                control_ok=not reasons,
                failed=reasons,
                **levels,
                support_gain_pp=support_gain,
                extra_correct=levels["taught_after"] > levels["taught_before"] + 1e-9,
            )
        )
    return rows


def pair_scores(task, responses):
    """One average per subject. Keep both complementary subjects together."""
    grouped = {}
    for i, fact in enumerate(task.probes):
        if fact.role == "target":
            window = responses[i * len(TEST) : (i + 1) * len(TEST)]
            grouped[fact.pair, fact.taught] = {m: fmean(r[m] for r in window) for m in METRICS}
    if len(grouped) != 144:
        raise ValueError("Incomplete assignment pairs")
    return grouped


def intervals(probes, draws=2000, seed=798):
    """Descriptive paired bootstrap. Aggregate before resampling repeated prompts."""
    import random

    rng = random.Random(seed)
    deltas = {}
    for m in METRICS:

        def diff(i, left, right, m=m):
            return 100 * fmean(
                probes[left + h][i, h][m] - probes[right + opposite][i, h][m]
                for h, opposite in (("A", "B"), ("B", "A"))
            )

        base = [diff(i, "edited", "before") for i in range(72)]
        shared = [diff(i, "edited", "edited") for i in range(72)]
        deltas[m + "_gap"] = base
        deltas[m + "_edited_gap"] = shared
        if "recoveredA" in probes:
            deltas[m + "_recovery_change"] = [
                diff(i, "recovered", "recovered") - shared[i] for i in range(72)
            ]
    samples = {k: [] for k in deltas}
    for _ in range(draws):
        ids = rng.choices(range(72), k=72)
        for key, values in deltas.items():
            samples[key].append(fmean(values[i] for i in ids))
    output = {}
    for key, values in samples.items():
        values.sort()
        output[key] = dict(
            estimate=fmean(deltas[key]),
            lower=values[int(0.05 * draws)],
            upper=values[int(0.95 * draws) - 1],
        )
    return dict(pairs=72, draws=draws, seed=seed, intervals=output)
