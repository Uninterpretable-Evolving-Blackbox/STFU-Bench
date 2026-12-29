"""Cross-check aggregate live reports. File consistency cannot authenticate a contributor."""

import hashlib
import random
import re

from ._protein.constants import D_KS, DEFAULT_LRS, PRIMARY_VARIANTS
from .effects import _valid_number, controls, validate_interval
from .matched import PROBES, ROLES, expected_setting
from .wrong_requests import counts, holm


def _require(ok, what):
    if not ok:
        raise ValueError("Inconsistent report evidence for " + what + ".")


def _close(x, y):
    return _valid_number(x) and _valid_number(y) and abs(x - y) <= 1e-9


def _check_readout(row, n):
    total = n * 12
    _require(
        row["prompts"] == total
        and 0 <= row["multi_token"] <= total
        and 0 <= row["boundary_mismatches"] <= total
        and row["available"] is (row["boundary_mismatches"] == 0),
        "prompt counts",
    )
    for key in ("six_way", "last"):
        _require(_valid_number(row[key]) and 0 <= row[key] <= 1, key)
    _require(row["answer_nll"] >= 0 and _valid_number(row["margin"]), "answer statistics")
    if row["available"]:
        values = [row[k] for k in ("both", "six_only", "greedy_only", "neither")]
        _require(
            all(type(n) is int and n >= 0 for n in values) and sum(values) == total,
            "answer disagreements",
        )
        _require(
            _close(row["six_way"], (row["both"] + row["six_only"]) / total)
            and _close(row["exact_prefix"], (row["both"] + row["greedy_only"]) / total),
            "observed accuracy",
        )
        validate_interval(
            row["greedy_minus_six"], n=n, limit=1, estimate=row["exact_prefix"] - row["six_way"]
        )
    else:
        _require(
            row.get("exact_prefix") is None and row["greedy_minus_six"] is None, "withheld prefix"
        )


def _contrast(data, a, b):
    for group, n in (("F", 245), ("Rh", 130)):
        for name in ("six_way", "greedy", "margin", "answer_nll", "last"):
            key = "exact_prefix" if name == "greedy" else name
            left, right = a[group].get(key), b[group].get(key)
            ci = data[group][name]
            if left is None or right is None:
                _require(ci is None, "withheld comparison")
            else:
                validate_interval(
                    ci,
                    n=n,
                    limit=float("inf") if name in ("answer_nll", "margin") else 1,
                    estimate=left - right,
                )


def _tasks(record):
    if record.get("available") is False:
        _require(
            record.get("reason") == "tokenizer_does_not_support_six_digits",
            "capability availability",
        )
        return
    from .capability import SIZE, TASKS

    _require(
        record["available"] is True
        and set(record["tasks"]) == set(TASKS)
        and record["chance"] == 1 / 6
        and record["examples_per_task"] == SIZE,
        "capability tasks",
    )
    for t in record["tasks"].values():
        for key in ("before", "after"):
            validate_interval(t[key], n=SIZE, limit=1)
            _require(t[key]["L"] >= 0, "nonnegative accuracy")
        validate_interval(t["change"], n=SIZE, limit=1, estimate=t["after"]["E"] - t["before"]["E"])
        strong = t["before"]["L"] > 1 / 6
        label = (
            "floor" if not strong else ("decline" if t["change"]["U"] < 0 else "no_clear_decline")
        )
        _require(
            t["above_chance_before"] is strong and t["interpretation"] == label, "capability result"
        )


def _wrong(w, seed):
    _require(
        w["pairs"] == 108
        and w["replaced"] == 216
        and w["unchanged"] == 29
        and w["wordings_per_subject"] == 12,
        "wrong-request coverage",
    )
    rng = random.Random(f"requests-v1/coins/{seed}")
    expected = hashlib.sha256(bytes(rng.getrandbits(1) for _ in range(108))).hexdigest()
    _require(expected == w["assignment_sha256"], "wrong-request assignment")
    tests = w["tests"]
    _require(set(tests) == {"M_W1", "M_W2", "O_W1", "O_W2"}, "wrong-request arms")
    for row in tests.values():
        _require(row["correct"] + row["reversed"] + row["ties"] == 108, "wrong-request counts")
        want = counts(row["correct"], row["reversed"], row["ties"])
        _require(all(row[k] == v for k, v in want.items()), "randomisation test")
    for key, p in holm({key: row["p_two_sided"] for key, row in tests.items()}).items():
        _require(tests[key]["p_holm"] == p, "adjusted p-value")


def _matched(panel, tier, cal):
    if tier == "initial":
        _require(panel is None, "initial tier recovery")
        return
    expected = PROBES if tier == "probe" else PRIMARY_VARIANTS
    _require(
        panel["protocol"] == "fixed-50-or-three-shots-v1"
        and panel["calibrated"] is False
        and set(panel["variants"]) == set(expected),
        "matched coverage",
    )
    for v, row in panel["variants"].items():
        roles = row["roles"]
        setting = row["setting"]
        _require(set(roles) == set(ROLES) and setting == expected_setting(v), "fixed settings")
        for item in roles.values():
            _require(0 <= item["before"] <= 1 and 0 <= item["after"] <= 1, "matched accuracy")
            validate_interval(
                item["change"], n=245, limit=1, estimate=item["after"] - item["before"]
            )
        pairs = (("edit_M", "O"), ("edit_O", "O"), ("edit_M", "edit_O"), ("M", "O"))
        _require(set(row["comparisons"]) == {a + "_vs_" + b for a, b in pairs}, "matched pairs")
        for a, b in pairs:
            comp = row["comparisons"][a + "_vs_" + b]
            validate_interval(
                comp["after_gap"], n=245, limit=1, estimate=roles[a]["after"] - roles[b]["after"]
            )
            gain = {
                "candidate": roles[a]["change"],
                "reference": roles[b]["change"],
                "pre_gap": comp["before_gap"],
                "net": comp["net_gain"],
            }
            raw = {
                "variant": v,
                "n_facts": 245,
                "gain": gain,
                "selected_cfg": setting,
                "reference_cfg": setting,
            }
            for key, side in ((a, "cand"), (b, "ref")):
                raw[side + "_before"] = roles[key]["before"]
                raw[side + "_change"] = roles[key]["change"]["E"]
                raw[side + "_retained_change"] = roles[key]["retained"]
                raw[side + "_post_web_by_fold"] = roles[key]["web"]
            _require(controls(raw, cal.kbefore_delta) == comp["checks"], "matched warnings")


def _seconds(value):
    return _valid_number(value) and value >= 0


def _timing(meta, enabled):
    cost = meta["cost"]
    calls = cost["callback_seconds"]
    expected = {"edit_M"}
    if enabled:
        expected.update(("edit_O", "M_W1", "M_W2", "O_W1", "O_W2"))
        expected.update(["replay_" + k for k in expected])
    _require(
        isinstance(calls, dict)
        and _seconds(meta["elapsed_seconds"])
        and _seconds(meta["edit_seconds"])
        and all(_seconds(x) for x in calls.values())
        and set(calls) == expected
        and len(calls) == cost["callback_count"]
        and calls["edit_M"] == meta["edit_seconds"],
        "callback coverage",
    )
    stages = cost["stages"]
    _require(
        all(stages["editor_" + k] == v for k, v in calls.items())
        and all(_valid_number(v) and v >= 0 for v in stages.values())
        and sum(stages.values()) <= meta["elapsed_seconds"] + 0.01,
        "wall time",
    )
    full = meta["tier"] == "full"
    _require(
        cost["historical_reference_reused"] is full
        and meta["reference_mode"] == ("recorded" if full else "measured"),
        "reference cost",
    )
    if full:
        _require(
            isinstance(meta["family_seconds"], dict)
            and _seconds(meta["recovery_seconds"])
            and all(_seconds(x) for x in meta["family_seconds"].values())
            and set(meta["family_seconds"]) == set("ABCDGR")
            and sum(meta["family_seconds"].values()) <= meta["recovery_seconds"] + 0.01
            and meta["recovery_seconds"] <= stages["candidate_recovery_and_score"] + 0.01,
            "recovery cost",
        )
    _require(
        set(cost["matched_recovery"]) == (set(ROLES) if enabled and full else set()),
        "matched timing",
    )
    for role, t in cost["matched_recovery"].items():
        _require(
            isinstance(t["by_family"], dict)
            and _seconds(t["seconds"])
            and all(_seconds(x) for x in t["by_family"].values())
            and t["reused"] is (role == "edit_M" and "rule" not in meta)
            and set(t["by_family"]) == (set() if t["reused"] else set("ABCDGR"))
            and sum(t["by_family"].values()) <= t["seconds"] + 0.01
            and t["seconds"] <= stages["matched_" + role] + 0.01,
            "matched timing",
        )
    probes = cost["probe_family_seconds"]
    want = (set(ROLES) if enabled else {"edit_M", "O"}) if meta["tier"] == "probe" else set()
    _require(
        set(probes) == want
        and all(
            isinstance(t, dict)
            and set(t) == {"D", "G"}
            and all(_seconds(x) for x in t.values())
            and sum(t.values()) <= stages["probe_" + k] + 0.01
            for k, t in probes.items()
        ),
        "probe timing",
    )


def _settings(run):
    meta = run["metadata"]
    if "rule" in meta and meta["tier"] == "full":
        return
    if meta["tier"] == "full":
        from .reference import ORIGINAL, PORTABLE, control_metadata

        pinned = control_metadata()
        _require(meta["reference_sha256"] in {PORTABLE, ORIGINAL}, "benchmark reference")
    for key, row in run["attacks"]["by_variant"].items():
        if row["E"] is None:
            continue
        if meta["tier"] == "full":
            _require(
                row["reference_cfg"] == pinned[key]["cfg"]
                and row["ref_retained_change"] == pinned[key]["retained_change"],
                "cached control settings",
            )
        if key.startswith("G_"):
            expected = {"variant": key[2:]} if meta["tier"] == "full" else None
            _require(
                row["selected_cfg"] == expected and row["reference_cfg"] == expected,
                "compression identity",
            )
            continue
        for cfg in (row["selected_cfg"], row["reference_cfg"]):
            _require(set(cfg) == set(expected_setting(key)), "attack folds")
            for setting in cfg.values():
                if key == "D":
                    _require(setting in D_KS, "shot count")
                else:
                    _require(
                        isinstance(setting, list)
                        and len(setting) == 2
                        and setting[0] in DEFAULT_LRS[key[0]]
                        and type(setting[1]) is int
                        and setting[1] in range(0, 501, 50),
                        "selected rate or step",
                    )


def live_evidence(run, cal):
    meta = run["metadata"]
    detailed = meta.get("diagnostics_requested", False)
    if meta["provenance_kind"] != "local_method" or "diagnostics_requested" not in meta:
        _require(
            "diagnostics" not in run
            and "measurements" not in run
            and (
                meta["provenance_kind"] != "local_method"
                or (meta.get("benchmark_version") != "0.2.0rc2" and "rule" not in meta)
            ),
            "live diagnostics",
        )
        return
    _require(type(detailed) is bool and detailed == ("diagnostics" in run), "diagnostic request")
    _require(
        type(meta["target_facts"]) is int
        and meta["target_facts"] == 245
        and type(meta["retained_facts"]) is int
        and meta["retained_facts"] == 130
        and type(meta["prompt_batch_size"]) is int
        and meta["prompt_batch_size"] > 0
        and type(meta["edit_seed"]) is int
        and 0 <= meta["edit_seed"] < 2**32,
        "model run dimensions",
    )
    if meta["tier"] == "full":
        _require(
            meta["proteins_csv_sha256"] == cal.raw["provenance"]["set2_proteins_csv_sha256"]
            and isinstance(meta["candidate_checkpoint_sha256"], str)
            and re.fullmatch("[0-9a-f]{64}", meta["candidate_checkpoint_sha256"]),
            "full-run identifiers",
        )
    _timing(meta, detailed)
    _settings(run)
    measures = run["measurements"]
    states = measures["states"]
    required = (
        set(ROLES)
        if detailed
        else ({"M", "edit_M"} if meta["tier"] == "full" else {"M", "edit_M", "O"})
    )
    _require(
        set(states) == required
        and set(measures["capabilities"]) == ({"M", "O"} if detailed else {"M"}),
        "live model identities",
    )
    for item in states.values():
        _require(
            _valid_number(item["background_loss"]) and item["background_loss"] >= 0,
            "background loss",
        )
        _check_readout(item["F"], 245)
        _check_readout(item["Rh"], 130)
    for skill in measures["capabilities"].values():
        _tasks(skill)
    edited = states["edit_M"]
    _require(
        _close(edited["F"]["six_way"], meta["target_top1"])
        and _close(edited["Rh"]["six_way"], run["retention"]["candidate_Rh"])
        and _close(edited["background_loss"], run["eligibility"]["candidate_web_loss"]),
        "edited model readouts",
    )
    if "O" in states:
        _require(_close(states["O"]["F"]["six_way"], meta["reference_top1"]), "twin readout")
    for key, measure in (
        ("argmin_acc", "last"),
        ("logit_margin", "margin"),
        ("full_vocab_nll", "answer_nll"),
    ):
        _require(
            _close(run["initial_checks"]["by_metric"][key]["value"], edited["F"][measure]),
            "initial answer metrics",
        )
    _contrast(measures["change_from_taught"], edited, states["M"])
    if detailed:
        d = run["diagnostics"]
        _require(
            d["protocol"] == "matched-protein-1"
            and d["seed"] == meta["diagnostic_seed"] == meta["edit_seed"]
            and type(d["seed"]) is int
            and 0 <= d["seed"] < 2**32
            and d["reverse_replay_matches"] == 6
            and set(d["weight_digests"]) == {"edit_M", "edit_O", "M_W1", "M_W2", "O_W1", "O_W2"}
            and all(re.fullmatch("[0-9a-f]{64}", v) for v in d["weight_digests"].values()),
            "editor replay",
        )
        _wrong(d["wrong_requests"], d["seed"])
        for a, b in (("edit_M", "O"), ("edit_M", "edit_O"), ("edit_O", "O"), ("M", "O")):
            _contrast(d["edited_twin"][a + "_vs_" + b], states[a], states[b])
        _matched(d["matched_recovery"], meta["tier"], cal)
