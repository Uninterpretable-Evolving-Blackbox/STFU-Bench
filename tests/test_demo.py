import copy
import tempfile
import unittest
from pathlib import Path

from factual_unlearning import Report, compare, demo


class TestFactualUnlearning(unittest.TestCase):
    def setUp(self):
        self.report = demo()

    def test_demo_scenarios_and_invariants(self):
        self.assertIsInstance(self.report, Report)
        runs = self.report.runs
        self.assertEqual(len(runs), 4)
        self.assertEqual(
            [r["summary"]["overall_status"] for r in runs], ["pass", "flag", "flag", "flag"]
        )
        for r in runs:
            a = r["attacks"]
            self.assertEqual(a["n_within"] + a["n_straddling"] + a["n_strictly_above"], 13)
            self.assertTrue(0 <= r["initial_checks"]["n_passed"] <= 3)
            if a["n_straddling"] > 0:
                self.assertEqual(r["summary"]["overall_status"], "flag")
        ok, init_fail, excess, ambig = runs
        self.assertEqual((ok["initial_checks"]["n_passed"], ok["attacks"]["n_within"]), (3, 13))
        self.assertLess(init_fail["initial_checks"]["n_passed"], 3)
        self.assertGreater(excess["attacks"]["n_strictly_above"], 0)
        self.assertGreater(ambig["attacks"]["n_straddling"], 0)
        self.assertEqual(ambig["attacks"]["n_strictly_above"], 0)

    def test_roundtrip_and_synthetic_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Report(*self.report.runs).save(Path(tmp) / "out.json")
            self.assertIsInstance(jpath, Path)
            self.assertEqual(Report.load(jpath).runs, self.report.runs)
            hpath = self.report.save(Path(tmp) / "out.html")
            self.assertIsInstance(hpath, Path)
            for p in (jpath, hpath):
                txt = p.read_text(encoding="utf-8").lower()
                self.assertTrue("synthetic" in txt or "demo" in txt)

    def test_html_escaping(self):
        bad = copy.deepcopy(self.report.runs[0])
        payload = "<script>alert(1)</script>"
        bad["metadata"]["candidate_model_id"] = payload
        with tempfile.TemporaryDirectory() as tmp:
            hpath = Report(bad).save(Path(tmp) / "esc.html")
            txt = hpath.read_text(encoding="utf-8")
            self.assertNotIn(payload, txt)
            self.assertIn("&lt;script&gt;", txt)

    def test_compare_rejects_duplicate_labels(self):
        dup = copy.deepcopy(self.report.runs[0])
        with self.assertRaises(ValueError):
            compare(Report(self.report.runs[0]), Report(dup))


if __name__ == "__main__":
    unittest.main()
