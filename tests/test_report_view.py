"""Check the reporting boundary without loading a model or running an attack."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_protein import inputs

from factual_unlearning import Report, compare, demo, from_scores
from factual_unlearning.example import recordings
from factual_unlearning.render import render
from factual_unlearning.view import View, terminal


def downloads(page):
    return json.loads(
        page.split('<script type="application/json" id="data">')[1].split("</script>")[0]
    )


class ReportViews(unittest.TestCase):
    def test_default_example_is_the_verified_full_run_offline(self):
        entry = Path(__file__).resolve().parents[1] / "quickstart.py"
        with tempfile.TemporaryDirectory() as tmp:
            def invoke(*args):
                return subprocess.run(
                    [sys.executable, "-ISB", str(entry), *args],
                    cwd=tmp,
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout

            stdout = invoke()
            folder = Path(tmp) / "demo"
            page = (folder / "report.html").read_text(encoding="utf8")
            self.assertNotIn('id="picker"', page)
            self.assertIn("0.2.0rc3", page)
            item, = downloads(page)
            report = Report.load(folder / "report.json")
            run, = report.runs
            self.assertEqual(run["metadata"]["rule"], "set2-fixed-8-v1")
            self.assertEqual(run["assessment"]["decision"], "Fail")
            self.assertTrue(run["assessment"]["coverage"]["suite_complete"])
            self.assertEqual(run["assessment"]["compromised"], [])
            self.assertEqual(run["scope"]["controlled_levels"]["above"], ["B_rtrain"])
            self.assertEqual(len(run["recovery"]["tests"]), 8)
            self.assertEqual(len(run["recovery"]["supplementary"]), 5)
            training = run["recovery"]["tests"]["B_rtrain"]
            self.assertAlmostEqual(training["net_gain"]["E"] * 100, 16.29, places=2)
            self.assertEqual(item["tier"], "full")
            self.assertEqual(json.loads(item["report"])["runs"], report.runs)
            self.assertEqual(item["summary"], str(report))
            self.assertIn(item["summary"], stdout)
            self.assertEqual(
                (folder / "report.txt").read_text(encoding="utf8"), item["summary"] + "\n"
            )
            detailed = invoke("--out=example-0.3", "--explain")
            self.assertIn(item["explain"], detailed)
            self.assertEqual(item["explain"], report.text(explain=True))
            self.assertEqual(
                (Path(tmp) / "example-0.3.txt").read_text(encoding="utf8"), item["explain"] + "\n"
            )
            invoke("--legacy")
            self.assertEqual(Report.load(folder / "report.json").runs, report.runs)
            self.assertTrue((folder / "legacy-quick.json").is_file())

    def test_legacy_entry_point_and_exact_downloads(self):
        entry = Path(__file__).resolve().parents[1] / "quickstart.py"
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, "-ISB", str(entry), "--legacy", "--out", "demo/report"],
                cwd=tmp,
                check=True,
                capture_output=True,
                text=True,
            )
            folder = Path(tmp) / "demo"
            page = (folder / "report.html").read_text(encoding="utf8")
            self.assertNotIn("simulated scores", page.lower())
            saved = downloads(page)
            self.assertEqual([item["tier"] for item in saved], ["full", "probe"])
            for name, item in zip(("report", "report-quick"), saved):
                report = Report.load(folder / (name + ".json"))
                self.assertEqual(json.loads(item["report"])["runs"], report.runs)
                self.assertEqual(item["summary"], str(report))
                self.assertEqual(item["explain"], report.text(explain=True))
                self.assertEqual(
                    item["summary"] + "\n", (folder / (name + ".txt")).read_text(encoding="utf8")
                )
                self.assertLessEqual(max(map(len, item["summary"].splitlines())), 80)
                self.assertNotIn("18.85%", item["summary"])
                self.assertIn("Paired change", item["explain"])
            self.assertIn(saved[0]["summary"], proc.stdout)
            self.assertIn("18.85% to 31.41%", saved[0]["explain"])
            with self.assertRaises(ValueError):
                compare(*recordings().values())

    def test_verdict_counts_do_not_promote_damaged_attacks(self):
        for name, report in recordings().items():
            run = report.runs[0]
            view = View(run)
            targets, preserve, attacks = view.sections
            self.assertEqual(view.verdict, "Fail")
            self.assertEqual(targets.counts(), [("pass", 1), ("fail", 2)])
            self.assertEqual(preserve.counts(), [("pass", 1), ("fail", 1)])
            self.assertEqual(preserve.rows[0].threshold, "42.04% to 72.58%")
            self.assertEqual(
                attacks.counts(), [("pass", 5), ("warn", 8)] if name == "full" else [("pass", 3)]
            )
            self.assertEqual(
                {row.key for row in attacks.rows if row.status == "warn"},
                set(run["assessment"]["compromised"]),
            )
            for row in attacks.rows:
                raw = run["attacks"]["by_variant"][row.key]
                self.assertAlmostEqual(row.high, raw["ref_after"] + raw["delta"])
                self.assertAlmostEqual(row.interval[1], raw["ref_after"] + raw["U"])
            self.assertEqual(len(view.findings), 3)
            self.assertEqual("4 of 13" in terminal(view, True), name == "full")

    def test_simulation_and_escaping(self):
        r = demo()
        self.assertEqual(
            [View(x).verdict for x in r.runs], ["Within thresholds", "Fail", "Fail", "Inconclusive"]
        )
        self.assertEqual(View(r.runs[2]).sections[-1].rows[0].status, "fail")
        self.assertEqual(View(r.runs[3]).sections[-1].rows[0].status, "uncertain")
        label = "</script><script>alert(1)</script>\x1b[2J"
        r.runs[0]["metadata"]["candidate_model_id"] = label
        page = render(r.runs)
        self.assertNotIn("<script>alert", page)
        self.assertNotIn("\x1b", str(r))
        self.assertEqual(
            json.loads(downloads(page)[0]["report"])["runs"][0]["metadata"]["candidate_model_id"],
            label,
        )

    def test_no_attacks_and_optional_limit(self):
        c, r = inputs()
        c["attacks"] = {}
        for side in (c, r):
            side["preattack"].update(
                Rh_top1_acc=0.55, Rh_per_fact={f"k{i}": 0.55 for i in range(130)}
            )
        base = from_scores(c, r)
        strict = from_scores(c, r, max_retention_loss_pp=1)
        self.assertIn("INCOMPLETE", str(base))
        self.assertIn("0 of 13", str(base))
        self.assertIn("The drop exceeds your retention limit", str(strict))
        self.assertIn("FAIL", str(strict))
        self.assertIn("No recovery attacks", render(strict.runs))

    def test_missing_control_and_tampered_verdict(self):
        r = from_scores(*inputs())
        self.assertIn("Some attack controls are missing", str(r))
        self.assertIn("13 incomplete", render(r.runs))
        r.runs[0]["assessment"]["decision"] = "Fail"
        with self.assertRaises(ValueError):
            r.text()
