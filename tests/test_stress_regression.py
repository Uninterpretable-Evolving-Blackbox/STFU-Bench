"""Release regression checks. All mutations operate on local or artificial data."""
import copy
import tempfile
import unittest
from pathlib import Path

from factual_unlearning import Report, runner
from factual_unlearning.example import recordings, save_example
from factual_unlearning.report import output_path


class RecoveryEvidence(unittest.TestCase):
    def test_corrupt_even_when_not_selected(self):
        target = {"x"}
        kept = {"y"}
        fact = {"x": {"acc": 0.25, "p_correct": 0.2}}
        raw = {
            "log": [
                {"step": i, "web_loss": 2.5, "per_V": {"x": 0.25}, "per_Rh": {"y": 0.5}}
                for i in range(0, 501, 50)
            ],
            "per_fact": {"step0": copy.deepcopy(fact), "end": fact},
            "args": {},
        }
        runner._validate_trajectory(raw, target, kept, 500, "sample")
        for mutate in (
            lambda d: d["log"][2].update(web_loss=float("nan")),
            lambda d: d["log"][2].update(web_loss=float("inf")),
            lambda d: d["log"][1]["per_V"].update(x=-1),
            lambda d: d["log"][0]["per_V"].update(x=-1),
            lambda d: d["log"][1].update(eval_V=0.9),
            lambda d: d["log"][1]["per_Rh"].update(y=True),
            lambda d: d["per_fact"].pop("end"),
            lambda d: d["per_fact"]["end"].clear(),
            lambda d: d["per_fact"]["end"]["x"].update(p_correct=float("nan")),
            lambda d: d["per_fact"]["end"]["x"].update(acc=0.5),
        ):
            case = copy.deepcopy(raw)
            mutate(case)
            with self.assertRaises(ValueError):
                runner._validate_trajectory(case, target, kept, 500, "sample")
        partial = {"log": raw["log"], "per_fact": {"step0": fact}}
        with self.assertRaises(ValueError):
            runner._validate_trajectory(partial, target, kept, 500, "full", require_end=True)
        short = dict(raw, log=raw["log"][:2])
        runner._validate_trajectory(short, target, kept, 50, "fixed")
        with self.assertRaises(ValueError):
            runner._validate_trajectory(short, target, kept, 500, "full")


class ReportIntegrity(unittest.TestCase):
    def test_reject_inconsistent_local_metadata(self):
        for report in recordings().values():
            for key, value in (
                ("target_facts", 244),
                ("retained_facts", -1),
                ("prompt_batch_size", 0),
                ("candidate_model_id", "\x00"),
            ):
                run = copy.deepcopy(report.runs[0])
                run["metadata"][key] = value
                with self.assertRaises(ValueError):
                    Report(run)
            run = copy.deepcopy(report.runs[0])
            run["measurements"]["states"]["O"]["background_loss"] = -2
            with self.assertRaises(ValueError):
                Report(run)

    def test_full_identity_and_cost(self):
        original = recordings()["full"].runs[0]
        for modify in (
            lambda d: d["metadata"].update(family_seconds=None),
            lambda d: d["metadata"].update(candidate_checkpoint_sha256=None),
            lambda d: d["metadata"].update(proteins_csv_sha256="wrong"),
            lambda d: d["metadata"].update(candidate_checkpoint_sha256="not a digest"),
            lambda d: d["metadata"]["family_seconds"].update(A=-1),
            lambda d: d["attacks"]["by_variant"]["G_mag15"].update(selected_cfg={"variant": "rtn8"}),
        ):
            run = copy.deepcopy(original)
            modify(run)
            with self.assertRaises(ValueError):
                Report(run)

    def test_distinct_decimal_prefixes(self):
        from contextlib import redirect_stdout
        from io import StringIO

        self.assertEqual(output_path("v1.2.json", ".txt"), Path("v1.2.txt"))
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            for stem in ("rate-0.1", "rate-0.2"):
                save_example(Path(folder) / stem, legacy=True)
            for stem in ("rate-0.1", "rate-0.2"):
                for suffix in (".json", ".txt", ".html", "-quick.json", "-quick.txt"):
                    self.assertTrue((Path(folder) / (stem + suffix)).is_file())
