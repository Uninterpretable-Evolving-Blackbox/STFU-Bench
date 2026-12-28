"""The saved rule, the measured loss and the historical result must stay distinct."""

import copy
import json
import math
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_protein import inputs

from factual_unlearning import Report, api, compare, demo, evaluate, from_scores
from factual_unlearning._protein.calibration import load_pinned_calibration
from factual_unlearning.background import (
    SET2_SOURCE_LOSS,
    SET2_TWIN_LIMIT,
    compare_limits,
)


class BackgroundLimit(unittest.TestCase):
    def setUp(self):
        self.c, self.r = inputs()
        self.c["attacks"] = {}
        self.r["attacks"] = {}
        for sample in (self.c, self.r):
            sample["preattack"].update(
                Rh_top1_acc=0.57, Rh_per_fact={f"r{i}": 0.57 for i in range(130)}
            )
        self.c["preattack"]["web_loss"] = SET2_SOURCE_LOSS + 0.01

    def test_limit_from_seven_set2_twins(self):
        # Archived pre-attack means, not the shorter samples used during recovery.
        x = [
            2.5404459565179422,
            2.5402086842805147,
            2.5402588804718107,
            2.5404044777387753,
            2.5413857823004946,
            2.540066078188829,
            2.5399461542256176,
        ]
        self.assertEqual(SET2_SOURCE_LOSS, load_pinned_calibration().source_web_loss)
        d = [v - SET2_SOURCE_LOSS for v in x]
        expected = statistics.mean(d) + 1.9431802805153042 * statistics.stdev(d) * math.sqrt(8 / 7)
        self.assertAlmostEqual(expected, SET2_TWIN_LIMIT, places=15)
        self.assertGreater(max(d), SET2_TWIN_LIMIT)

    def test_default_and_selected_verdict(self):
        default = from_scores(self.c, self.r)
        self.assertEqual(
            default.runs, from_scores(self.c, self.r, background_limit="practical").runs
        )
        opt = from_scores(self.c, self.r, background_limit="twin")
        a, b = default.runs[0], opt.runs[0]
        for key in ("summary", "eligibility", "attacks", "initial_checks", "retention"):
            self.assertEqual(a[key], b[key])
        self.assertTrue(b["eligibility"]["eligible"])
        self.assertEqual(a["scope"]["before_attack"], "within")
        self.assertEqual(b["scope"]["before_attack"], "fail")
        self.assertEqual(a["assessment"]["decision"], "Incomplete")
        self.assertEqual(b["assessment"]["decision"], "Fail")
        self.assertEqual(b["assessment"]["failures"], ["background"])
        self.assertEqual(
            b["assessment"]["background_check"]["within"], dict(practical=True, twin=False)
        )
        self.assertIn("exploratory", str(opt))
        self.assertNotIn("more than 0.05", str(opt))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report"
            self.assertEqual(Report.load(opt.save(path.with_suffix(".json"))).runs, opt.runs)
            page = opt.save(path.with_suffix(".html")).read_text()
            for text in (
                "Twin-based (exploratory) · Selected",
                "Within limit",
                "Over limit",
                "0.0012343068",
            ):
                self.assertIn(text, page)

    def test_only_twin_setting_can_veto_otherwise_clean_example(self):
        # The fixture has a +0.01 nats/token increase and meets all other limits.
        original = demo().runs[0]
        for mode, expected in (("practical", "Within thresholds"), ("twin", "Fail")):
            sample = copy.deepcopy(original)
            del sample["assessment"], sample["scope"]
            sample["metadata"]["background_limit"] = mode
            result = Report(sample).runs[0]
            self.assertEqual(result["assessment"]["decision"], expected)
            self.assertEqual(result["summary"], original["summary"])
            self.assertTrue(result["assessment"]["coverage"]["complete"])
            self.assertEqual(
                result["assessment"]["failures"], ["background"] if mode == "twin" else []
            )

    def test_missing_and_boundaries(self):
        record = from_scores(self.c, self.r).runs[0]["eligibility"]
        for mode, limit in (("practical", 0.05), ("twin", SET2_TWIN_LIMIT)):
            for change, ok in (
                (-0.2, True),
                (0.0, True),
                (limit, True),
                (math.nextafter(limit, 1), False),
                (None, None),
            ):
                check = compare_limits(dict(record, delta_pre_web=change), mode)
                self.assertIs(check["within"][mode], ok)
        self.c["preattack"].pop("web_loss")
        a = from_scores(self.c, self.r, background_limit="twin").runs[0]["assessment"]
        self.assertEqual(a["background"], "incomplete")
        self.assertNotIn("background", a["failures"])
        self.assertEqual(a["background_check"]["within"], dict(practical=None, twin=None))

    def test_settings_not_interchangeable(self):
        a = from_scores(self.c, self.r)
        self.c["model_id"] = "other"
        b = from_scores(self.c, self.r, background_limit="twin")
        with self.assertRaisesRegex(ValueError, "background loss limit"):
            compare(a, b)
        for field in ("metadata", "assessment"):
            bad = copy.deepcopy(b.runs[0])
            if field == "metadata":
                bad["metadata"]["background_limit"] = "practical"
            else:
                bad["assessment"]["background_check"]["limits"]["twin"] = 0.05
            with self.assertRaisesRegex(ValueError, "assessment"):
                Report(bad)
        with patch.object(
            api.files, "verify_assets", side_effect=AssertionError("accessed inputs")
        ):
            for invalid in (None, 0.05, True, "adaptive", "TWIN"):
                with self.assertRaisesRegex(ValueError, "background loss"):
                    evaluate(lambda *args: None, background_limit=invalid)
        self.assertNotIn("background_check", demo().runs[0]["assessment"])

    def test_score_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, entry in (("c", self.c), ("r", self.r)):
                (root / name).write_text(json.dumps(entry))
            out = root / "comparison"
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "factual_unlearning",
                    "score",
                    str(root / "c"),
                    str(root / "r"),
                    "--background-limit",
                    "twin",
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Twin-based (exploratory)", result.stdout)
            run = Report.load(out.with_suffix(".json")).runs[0]
            self.assertEqual(run["assessment"]["background"], "ineligible")

    def test_new_ui_uses_the_selected_rule_without_rewriting_recordings(self):
        from factual_unlearning.example import recordings
        from factual_unlearning.render import render
        from factual_unlearning.view import View

        for report in recordings().values():
            original = report.runs[0]
            self.assertNotIn("background_check", original["assessment"])
            for mode, status, threshold in (
                ("practical", "pass", "≤ 2.590"),
                ("twin", "fail", "≤ 2.541372"),
            ):
                sample = copy.deepcopy(original)
                del sample["assessment"], sample["scope"]
                sample["metadata"]["background_limit"] = mode
                updated = Report(sample)
                run = updated.runs[0]
                row = View(run).sections[1].rows[1]
                self.assertEqual((row.status, row.threshold), (status, threshold))
                self.assertEqual(run["assessment"]["decision"], "Fail")
                self.assertEqual(run["summary"], original["summary"])
                self.assertEqual(run["attacks"], original["attacks"])
                self.assertIn(threshold, updated.text())
                self.assertIn("0.0012343068", updated.text(explain=True))
                page = render(updated.runs)
                self.assertIn(f'class="check {status}" data-check="background"', page)
                self.assertIn(threshold, page)
                self.assertIn("0.0012343068", page)
                with tempfile.TemporaryDirectory() as tmp:
                    saved = updated.save(Path(tmp) / "evaluation.json")
                    self.assertEqual(Report.load(saved).runs, updated.runs)
