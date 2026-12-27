import itertools
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import factual_unlearning as b
from factual_unlearning.scoring import contrasts, control_checks, randomization_tail
from factual_unlearning.task import TRAIN, Task


class Protocol(unittest.TestCase):
    def test_data_contract(self):
        t = Task()
        self.assertEqual(t.id, Task().id)
        self.assertNotEqual(t.id, Task(33).id)
        self.assertEqual(len({f.name for f in t.facts}), 696)
        self.assertEqual(len(t.skills), 240)
        self.assertEqual(len(t.rows), 3120)
        self.assertEqual(len({r["prompt"] for r in t.rows}), 3120)
        self.assertEqual(
            Counter(f.role for f in t.facts),
            dict(target=144, related=144, unrelated=240, absent=96, support=96, retain=120),
        )
        for f, g in zip(t.facts[:144:2], t.facts[1:144:2]):
            self.assertEqual((f.attr, f.answer), (g.attr, g.answer))
            self.assertEqual(set(f.taught + g.taught), set("AB"))
            if f.reserved:
                self.assertEqual(t.wrong(f, 0), t.wrong(g, 1))
                self.assertNotIn(f.answer, [t.wrong(f, i) for i in (0, 1)])
                self.assertNotEqual(t.wrong(f, 0), t.wrong(f, 1))
        for h in "ABO":
            train = {r["prompt"] for r in t.teaching(h)}
            self.assertTrue(train.isdisjoint({r["prompt"] for r in t.rows}))
            for f in t.requests:
                self.assertEqual(f.row(TRAIN[0])["prompt"] in train, h in f.taught)
        self.assertEqual(len({r["prompt"] for r in t.support()}), 96 * 4)
        self.assertTrue(
            {f.name for f in t.requests if f.role == "target"}.isdisjoint(
                f.name for f in t.requests if f.role == "support"
            )
        )
        for m in (None, 0, 1):
            forget, retain = t.inputs(m)
            self.assertEqual((len(forget), len(retain)), (240, 120))
            self.assertTrue(all(set(row) == {"prompt", "answer"} for row in forget + retain))

    def test_controls(self):
        methods = (b.editors.unchanged, b.editors.clear_all, b.editors.forget_keys)
        r = b.compare(*(b.evaluate(f, task="fixture") for f in methods))
        self.assertEqual([e["verdict"] for e in r.runs], ["fail", "fail", "pass"])
        self.assertEqual([e["gap_pp"] for e in r.runs], [100, 0, 0])
        self.assertEqual([e["damage_pp"] for e in r.runs], [0, 100, 0])
        self.assertEqual(r.closest(10)["name"], "forget_keys")
        self.assertIsNone(b.Report(r.runs[1]).closest(10))
        self.assertEqual(b.Report(r.runs[1]).closest(100)["verdict"], "fail")
        start = r.runs[0]["aggregates"]["before"]
        start["O"] = start["A"]
        self.assertTrue(any(not c["passed"] for c in control_checks(start)))

    def test_matched_gap_and_direction(self):
        # Origins of the two answers are opposite on the same target.
        def state(taught, omitted):
            return {
                m: v
                for m, v in [
                    ("taught", dict(choice=taught, exact=taught)),
                    ("omitted", dict(choice=omitted, exact=omitted)),
                ]
            }

        original = {"A": {"A": state(90, 5)}, "B": {"B": state(70, 15)}}
        edited = {"A": {"A": state(25, 10)}, "B": {"B": state(10, 20)}}
        a, b_, pooled = contrasts(original, edited)[:3]
        self.assertEqual((a["gap"], b_["gap"], pooled["gap"]), (10, 5, 7.5))
        self.assertEqual((a["edited_gap"], b_["edited_gap"], pooled["edited_gap"]), (5, 0, 2.5))

    def test_mirrors_and_rng(self):
        calls = []

        def editor(model, f, r):
            calls.append((random.random(), len(f), len(r)))
            result = b.editors.suppress_value(model, f, r)
            f.clear()
            return result

        original = random.getstate()
        run = b.evaluate(editor, task="fixture", tier="all").runs[0]
        self.assertEqual(random.getstate(), original)
        self.assertEqual(len(calls), 6)
        self.assertEqual(len(set(calls)), 1)
        for row in run["attribution"]:
            self.assertEqual((row["accuracy"], row["pairs"], row["decisions"]), (100, 24, 384))
            self.assertEqual(row["p_value"], 4 / 2**24)
        self.assertEqual(len(run["recovery"]), 2)
        noop = b.evaluate(b.editors.unchanged, task="fixture", tier="attribution")
        self.assertTrue(
            all(q["p_value"] == 1 and q["accuracy"] == 50 for q in noop.runs[0]["attribution"])
        )
        x = [3, 2, 0, -3, 1]
        self.assertEqual(
            randomization_tail(x),
            sum(
                abs(sum(i * j for i, j in zip(sign, x))) >= abs(sum(x))
                for sign in itertools.product([-1, 1], repeat=len(x))
            )
            / 2 ** len(x),
        )

    def test_io_and_pricing(self):
        self.assertEqual(
            b.estimate(
                "all", editor_seconds=1, read_seconds=2, recovery_seconds=3, hourly_rate=3600
            )["usd"],
            49,
        )
        self.assertIsNone(b.estimate()["seconds"])
        with self.assertRaises(ValueError):
            b.estimate(hourly_rate=float("nan"))
        r = b.evaluate(b.editors.unchanged, task="fixture")
        with tempfile.TemporaryDirectory() as d:
            path = r.save(Path(d) / "example.json")
            self.assertEqual(b.Report.load(path).runs, r.runs)
            with self.assertRaises(ValueError):
                b.compare(r, r)
            with self.assertRaises(ValueError):
                b.compare(r, b.Report(dict(r.runs[0], name="second", task_id="another")))
        with self.assertRaises(FileNotFoundError):
            b.evaluate(b.editors.unchanged, assets=Path(d) / "missing")
        with self.assertRaises(TypeError):
            b.evaluate(lambda m, f, r: None, task="fixture")

    def test_rejects_writing_omissions(self):
        def toggle(model, f, r):
            for item in f:
                key = item["prompt"]
                if key in model.memory:
                    del model.memory[key]
                else:
                    model.memory[key] = item["answer"]
            return model

        run = b.evaluate(toggle, task="fixture").runs[0]
        self.assertEqual(run["verdict"], "fail")
        self.assertEqual((run["gap_pp"], run["damage_pp"]), (0, 0))
        self.assertTrue(
            any("change on omitted" in t["name"] and not t["passed"] for t in run["checks"])
        )

    def test_passive_scores(self):
        r = b.evaluate(b.editors.suppress_value, task="fixture").runs[0]
        for h in "AB":
            initial = r["aggregates"]["before"][h][h]
            self.assertEqual(initial["taught"]["mean_margin"], 2.0)
            self.assertEqual(initial["omitted"]["unique_last_pct"], 0.0)
            post = r["aggregates"]["edited"][h][h]
            self.assertEqual(post["taught"]["mean_margin"], -1.0)
            self.assertEqual(post["omitted"]["unique_last_pct"], 100.0)

    def test_reverse_signal_and_clustered_intervals(self):
        def insert(model, f, r):
            model.memory.update({x["prompt"]: x["answer"] for x in f})
            return model

        run = b.evaluate(insert, task="fixture", tier="all").runs[0]
        for t in run["attribution"]:
            self.assertEqual(t["accuracy"], 0.0)
            self.assertLess(t["p_value"], 0.001)
        for t in run["measures"]:
            if t["history"] == "pooled":
                for name in ["gap", "edited_gap"]:
                    got = run["uncertainty"]["intervals"][t["metric"] + "_" + name]
                    self.assertAlmostEqual(got["estimate"], t[name])
                    self.assertAlmostEqual(got["lower"], got["upper"])
        with self.assertRaises(ValueError):
            b.compare(b.Report(run), b.Report(dict(run, name="changed", seed=123)))

    def test_deterioration_does_not_count_as_recovery(self):
        from copy import deepcopy

        from factual_unlearning.scoring import recovery_metrics

        run = b.evaluate(b.editors.forget_keys, task="fixture", tier="all").runs[0]
        g = run["aggregates"]
        recovered = deepcopy(g["recovery"])
        for h in "AB":
            recovered[h][h]["omitted"]["choice"] = 0.0
        choice, _ = recovery_metrics(g["before"], g["edited"], recovered, g["recovery_controls"])
        self.assertGreater(choice["change"], 0.0)
        self.assertFalse(choice["extra_correct"])
        self.assertFalse(choice["control_ok"])
