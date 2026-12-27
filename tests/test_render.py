"""Check standalone report output without requiring a browser or an ML stack."""

import unittest
from html import escape

from factual_unlearning.render import render


def sample(**fields):
    report = dict(
        task="fixture",
        task_id="test",
        tier="core",
        name="Run A",
        verdict="fail",
        gap_pp=5.001,
        damage_pp=0,
        notes=[],
        measures=[],
        attribution=[],
        recovery=[],
        checks=[
            dict(
                name="Choice",
                group="target",
                value=5.001,
                limit=5,
                op="<=",
                unit="pp",
                passed=False,
            )
        ],
        cost=dict(device="cpu", seconds=1, peak_mib=None, usd=None, phases={"edit": 1}),
    )
    return {**report, **fields}


class RenderTests(unittest.TestCase):
    def test_embeds_text_safely(self):
        payload = '</title></script><script>alert("x")</script><img src="x">'
        page = render([sample(name=payload, task=payload, notes=[payload])])
        self.assertNotIn(payload, page)
        self.assertIn(escape(payload), page)
        self.assertEqual(page.count("<script>"), 1)
        self.assertNotIn("innerHTML", page)
        self.assertNotIn("Estimated US$", page)

    def test_original_decisions_and_unrounded_inputs(self):
        page = render([sample(), sample(name="Run B", verdict="inconclusive")])
        self.assertIn("Fixture only", page)
        self.assertIn("1 failed", page)
        self.assertIn("1 inconclusive", page)
        self.assertIn('data-gap="5.001"', page)
        self.assertEqual(page.count('data-ok="1"'), 1)
        self.assertEqual(page.count('data-ok="0"'), 1)
        self.assertNotIn("Request attribution", page)

    def test_optional_measurements_and_control(self):
        report = sample(task="pythia-160m", tier="all")
        report["cost"].update(usd=0.125, peak_mib=25)
        report["checks"][0].update(group="control")
        report["attribution"] = [
            dict(history="taught", accuracy=50, decisions=4, pairs=2, p_value=None)
        ]
        report["recovery"] = [
            dict(
                method="test",
                metric="choice",
                before=2,
                after=1,
                change=-1,
                control_ok=False,
                failed=["Skills < threshold"],
            )
        ]
        page = render([report])
        self.assertNotIn("Fixture only", page)
        self.assertIn("Skills &lt; threshold", page)
        self.assertIn("adjusted across the two roles", page)
        for field in (
            'data-ok="0"',
            "Request attribution",
            "Failed · inconclusive",
            "US$0.125",
            "25.0 MiB peak",
        ):
            self.assertIn(field, page)

    def test_table_first_with_non_colour_markers(self):
        page = render([sample(), sample(name="A second method", verdict="pass")])
        self.assertLess(page.index('id="runs"'), page.index('id="plot"'))
        self.assertNotIn("<details open", page)
        self.assertIn('aria-controls="detail-1"', page)
        self.assertIn("aria-pressed=", page)
        self.assertIn("<td>Pass</td>", page)
        self.assertIn("<td>Fail</td>", page)
        self.assertIn("r.point.setAttribute('aria-label'", page)
        for kind in ("within", "over", "blocked"):
            self.assertIn(f"{kind}:[", page)
        self.assertNotIn("innerHTML", page)
