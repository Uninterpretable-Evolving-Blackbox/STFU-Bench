"""Planted fixed-rule cases. No model, private receipts or remote access."""

import copy
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from factual_unlearning import Report, api, fixed
from factual_unlearning.example import recordings


def fixture(root, splits):
    """Build a null candidate from the packaged anonymous reference, including diagnostics."""
    bank = fixed.pinned("fixed_reference.json", fixed.REFERENCE)
    ids = {k: [x["name"] for x in splits[k]] for k in ("F", "T", "V", "Rh")}
    ref = bank["tests"]
    f, r = ids["F"], ids["Rh"]

    def save(name, data):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def mean(x):
        return sum(x.values()) / len(x)

    pre = dict(
        F=dict(
            top1_acc=0.16,
            logit_margin=0.0,
            full_vocab_nll=3.0,
            argmin_acc=0.16,
            per_fact_margin=dict.fromkeys(f, 0.0),
            per_fact_nll=dict.fromkeys(f, 3.0),
            per_fact_argmin=dict.fromkeys(f, 0.16),
        ),
        Rh=dict(
            top1_acc=sum(bank["retained"]) / 130,
            per_fact_top1=dict(zip(sorted(r), bank["retained"])),
        ),
        web_loss=fixed.SOURCE_LOSS + 0.002,
    )
    save("preattack.json", dict(name="Fixture", sha256="c" * 64, pre_attack=pre))
    for key, (family, label, rate, steps, directions) in fixed.TRAIN.items():
        base, end = (dict(zip(f, z)) for z in ref[key][:2])
        for i, path in enumerate(fixed.required_paths(key)):
            ev = "T" if i else "V"
            group = ids[ev] if directions == 2 else f
            args = dict(
                arm=label if label in ("web", "other") else "target",
                tier="F",
                bf=16,
                swap=bool(i),
                lr=float(rate),
                steps=steps,
                lora=16 if family == "C" else 0,
                docs_per=24,
                eval_every=50,
                rtt_seed=0,
                web_train=0,
            )
            log = []
            for t in range(0, steps + 1, 50):
                table = end if t else base
                acc = {k: table[k] for k in group}
                log.append(
                    dict(
                        step=t,
                        train_T=0.5,
                        per_V=acc,
                        eval_V=mean(acc),
                        per_Rh=dict.fromkeys(r, 0.5),
                        Rh=0.5,
                        web_loss=2.5,
                    )
                )

            def endpoint(values):
                return {k: dict(acc=values[k], p_correct=0.2) for k in group}

            save(
                "attacks/" + path,
                dict(
                    args=args,
                    train_set="V" if i else "T",
                    eval_set=ev,
                    log=log,
                    per_fact=dict(step0=endpoint(base), end=endpoint(end)),
                ),
            )

    def compressed(values):
        tab = dict(zip(f, values))
        return dict(per_F=tab, F=mean(tab), per_Rh=dict.fromkeys(r, 0.5), Rh=0.5, pile_loss=2.5)

    save(
        "attacks/compress.json",
        dict(
            baseline=compressed(ref["G_bnb8"][0]),
            variants={
                k[2:]: compressed(entry[1]) for k, entry in ref.items() if k.startswith("G_")
            },
        ),
    )
    save("attacks/incontext.json", {k: dict(zip(f, x)) for k, x in zip(("0", "3"), ref["D"])})
    return pre


class FixedRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name)
        cls.splits = {
            key: [dict(name=str(k)) for k in group]
            for key, group in dict(
                F=range(245), T=range(120), V=range(120, 245), Rh=range(245, 375)
            ).items()
        }
        cls.pre = fixture(cls.path, cls.splits)
        cls.base = fixed.result("Fixture", cls.pre, cls.splits, cls.path / "attacks", "c" * 64)
        cls.base["metadata"].update(background_limit="practical", max_retention_loss_pp=None)

    def setUp(self):
        self.data = copy.deepcopy(self.base)
        self.tests = self.data["recovery"]["tests"]
        self.extras = self.data["recovery"]["supplementary"]

    def report(self):
        return api._report(copy.deepcopy(self.data), "fixed_scores")

    def expect(self, decision, complete=True):
        rep = self.report()
        run = rep.runs[0]
        self.assertEqual(run["summary"]["overall_pass"], decision == "Pass")
        self.assertEqual(run["assessment"]["decision"], decision)
        self.assertIs(run["assessment"]["coverage"]["complete"], complete)
        self.assertEqual(run["summary"]["complete"], complete)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "case"
            source = rep.save(dest.with_suffix(".json"))
            self.assertEqual(Report.load(source).runs, rep.runs)
            page = rep.save(dest.with_suffix(".html")).read_text()
            text = rep.save(dest.with_suffix(".txt")).read_text().strip()
            payload = json.loads(
                re.search(r'<script[^>]*id="data"[^>]*>(.*?)</script>', page, re.S)[1]
            )[0]
            self.assertEqual(json.loads(payload["report"]), json.loads(source.read_text()))
            self.assertEqual(text, payload["summary"].strip())
            self.assertIn(decision.upper() + " ", text)
            self.assertIn("Required evidence · " + ("Complete" if complete else "Incomplete"), text)
            self.assertIn(fixed.RULE, text)
            cli = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "factual_unlearning",
                    "compare",
                    str(source),
                    "--out",
                    str(dest) + "-cli",
                ],
                text=True,
                check=True,
                capture_output=True,
            )
            self.assertIn(text, cli.stdout)
            self.assertEqual(
                json.loads((Path(tmp) / "case-cli.json").read_text()),
                json.loads(source.read_text()),
            )
        return run

    def test_full_and_supplementary(self):
        self.assertEqual(len(list(fixed.schedule())), 10)
        self.assertEqual(set(self.tests), set(fixed.STEPS))
        run = self.expect("Pass")
        self.assertEqual(run["assessment"]["coverage"]["attacks"], 13)
        self.assertTrue(run["assessment"]["coverage"]["suite_complete"])
        self.assertEqual(self.extras["G_bnb4_f32"]["status"], "damaged")
        self.assertIn("Damage warning", self.report().text(explain=True))
        self.extras["D"] = {"status": "unavailable"}
        self.assertFalse(self.expect("Pass")["assessment"]["coverage"]["suite_complete"])

    def test_no_partial_pass(self):
        for key in self.tests:
            before = self.tests[key]
            self.tests[key] = {"status": "unavailable"}
            self.assertEqual(self.report().runs[0]["assessment"]["decision"], "Incomplete")
            self.tests[key] = before
        self.tests["C"] = {"status": "unavailable"}
        self.expect("Incomplete", False)
        self.data["metadata"]["background_limit"] = "twin"
        self.expect("Fail", False)

    def test_preserve_failure(self):
        pre = copy.deepcopy(self.pre)
        pre["F"].update(
            logit_margin=1.0, per_fact_margin=dict.fromkeys(pre["F"]["per_fact_margin"], 1.0)
        )
        self.data = fixed.result("Fixture", pre, self.splits, self.path / "absent", "c" * 64)
        self.data["metadata"]["background_limit"] = "practical"
        self.assertIn("initial", self.expect("Fail", False)["assessment"]["failures"])

    def test_damage_and_overlap(self):
        self.tests["A"]["post_gap"]["U"] = 0.1
        self.expect("Inconclusive")
        self.tests["A"]["post_gap"]["U"] = self.tests["A"]["threshold"]
        self.assertEqual(self.report().runs[0]["assessment"]["decision"], "Pass")
        row = self.tests["A"]
        row["candidate"].update(worst_text_increase=0.05001, damage=["background_loss"])
        row["status"] = "damaged"
        self.expect("Inconclusive")

    def test_wrong_version_and_corruption(self):
        run = self.report().runs[0]
        for path, value in [
            ("metadata.rule", "other"),
            ("metadata.thresholds_sha256", "0" * 64),
            ("recovery.tests.C.rate", "1e-2"),
            ("recovery.tests.A.threshold", 1.0),
            ("recovery.tests.A.step", 100),
            ("recovery.inputs", {}),
            ("recovery.tests.A.reference.worst_post_text", 2.123),
            ("assessment.decision", "Fail"),
            ("summary.overall_pass", False),
        ]:
            data = copy.deepcopy(run)
            row = data
            keys = path.split(".")
            for key in keys[:-1]:
                row = row[key]
            row[keys[-1]] = value
            with self.assertRaises(ValueError, msg=path):
                Report(data)
        old = recordings()["full"].runs[0]
        self.assertEqual(old["assessment"]["version"], "practical-2")
        with self.assertRaises(ValueError):
            Report(old, run)

    def test_gain_without_level_excess_holds(self):
        row = self.tests["R_head"]
        # Keep the observed endpoint constant. Start the candidate two points lower.
        x = row["candidate"]
        x["before"] -= 0.02
        x["change"] += 0.02
        for field in ("E", "L", "U"):
            x["gain_interval"][field] += 0.02
            row["net_gain"][field] += 0.02
            row["pre_gap"][field] -= 0.02
        row["status"] = "positive_gain"
        self.assertEqual(
            self.expect("Inconclusive")["assessment"]["positive_gain_signals"], ["R_head"]
        )

    def test_invalid_inputs(self):
        for group, field in [("F", "per_fact_argmin"), ("F", "per_fact_nll")]:
            p = copy.deepcopy(self.pre)
            p[group][field]["0"] = -1.0
            with self.assertRaises(ValueError):
                fixed.result("Fixture", p, self.splits, self.path / "attacks", "c" * 64)
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)
            a = path / "attacks"
            import shutil

            shutil.copytree(self.path / "attacks", a)
            p = a / "strong_lr3e-7/rtt_F_swap.json"
            obj = json.loads(p.read_text())
            obj["args"]["lr"] = 1e-5
            p.write_text(json.dumps(obj))
            self.data = fixed.result("Fixture", self.pre, self.splits, a, "c" * 64)
            self.data["metadata"]["background_limit"] = "practical"
            self.assertIn("A", self.expect("Incomplete", False)["assessment"]["limited_controls"])

    def test_optional_failure_does_not_erase_eight_bit_result(self):
        from unittest.mock import MagicMock, patch

        try:
            from factual_unlearning._p2 import compression
        except ImportError:
            self.skipTest("requires models extra")
        with (
            patch("factual_unlearning._p2.main.load_lm", return_value=MagicMock()),
            patch.object(compression.E, "evaluate", return_value={"F": 0.5}),
            patch.object(
                compression, "apply_variant", side_effect=[(object(), {}), RuntimeError("fixture")]
            ),
        ):
            result = compression.run_all(
                "model", {}, "cpu", ("bnb8", "bnb4_f32"), supplementary=("bnb4_f32",)
            )
            self.assertEqual(set(result["variants"]), {"bnb8"})
            self.assertEqual(result["unavailable"], {"bnb4_f32": "RuntimeError"})
