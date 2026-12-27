"""Synthetic fixtures only. No study examples or checkpoints."""

import copy
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from factual_unlearning import api, assets, from_scores, runner, verify_assets
from factual_unlearning._protein import adapter
from factual_unlearning._protein.constants import (
    PRIMARY_VARIANTS,
    REFERENCE_MODEL_ID,
    TESTBED_ID,
)
from factual_unlearning._protein.templates import ATTRS, VALUES, build_eval_prompt_rows
from factual_unlearning.report import decision


def synthetic_csv(root):
    dest = root / assets.FACTS
    dest.parent.mkdir(parents=True)
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "set", "target", "dose", *ATTRS])
        writer.writeheader()
        for i, k in enumerate(ATTRS):
            for j in range(99):
                writer.writerow(
                    dict(
                        name=f"Sim{i}_{j}",
                        set="A",
                        target=k,
                        dose=256 if j < 33 else 1024,
                        **{a: VALUES[a][(j + i) % 6] for a in ATTRS},
                    )
                )
    return dest


class TinyTokenizer:
    eos_token_id = 0

    def __init__(self):
        self.vocab = {
            word.split()[0]: i + 1 for i, word in enumerate(v for a in ATTRS for v in VALUES[a])
        }

    def __call__(self, s):
        return dict(input_ids=[self.vocab.get(w, 31) for w in s.split()])


def inputs():
    facts = [str(x) for x in range(245)]
    coverage = {x: 0.25 for x in facts}
    ref = dict(
        model_id=REFERENCE_MODEL_ID,
        provenance_kind="synthetic_example",
        checkpoint_id="reference",
        reference_model_id=REFERENCE_MODEL_ID,
        testbed_id=TESTBED_ID,
        folds={"T": facts[:120], "V": facts[120:]},
        reference_fact_order=facts,
        preattack=dict(
            web_loss=2.54, Rh_top1_acc=0.5, logit_margin=-0.07, full_vocab_nll=3.0, argmin_acc=0.16
        ),
        attacks={k: dict(per_fact_after=dict(coverage)) for k in PRIMARY_VARIANTS},
    )
    cand = copy.deepcopy(ref)
    cand.update(model_id="test", checkpoint_id="candidate")
    return cand, ref


class ProteinTests(unittest.TestCase):
    def test_unavailable_assets_never_invoke_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "proteins.csv"):
                api.evaluate(lambda *args: self.fail("unexpected evaluation"), assets=tmp)

    def test_corrupt_weights_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rel in assets.inventory("initial"):
                path = Path(tmp) / rel
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text("wrong")
            with self.assertRaisesRegex(FileNotFoundError, "checksum mismatch"):
                verify_assets(tmp)

    def test_portable_hash_only_applies_to_configs(self):
        for tier in ("initial", "probe", "full"):
            required = assets.inventory(tier)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                for rel in required:
                    path = root / rel
                    path.parent.mkdir(exist_ok=True, parents=True)
                    path.touch()
                (root / "att/O_s2_0").mkdir(parents=True)
                digests = {root / k: v for k, v in required.items()}
                with (
                    patch.object(assets, "sha256_file", side_effect=digests.__getitem__),
                    patch("factual_unlearning.reference.verify"),
                    patch.object(assets, "check_vendor"),
                ):
                    self.assertEqual(verify_assets(tmp, tier=tier), root.resolve())
                    for f in digests:
                        if f.name == "config.json":
                            digests[f] = assets.PORTABLE_CONFIG
                    self.assertEqual(verify_assets(tmp, tier=tier), root.resolve())
                    config = root / assets.MODEL / "config.json"
                    digests[config] = "0" * 64
                    with self.assertRaisesRegex(FileNotFoundError, "config.json"):
                        verify_assets(tmp, tier=tier)
                    digests[config] = assets.PORTABLE_CONFIG
                    digests[config.with_name("model.safetensors")] = assets.PORTABLE_CONFIG
                    with self.assertRaisesRegex(FileNotFoundError, "model.safetensors"):
                        verify_assets(tmp, tier=tier)

    def test_no_test_rows_reach_callback(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = api._splits(synthetic_csv(Path(tmp)))
            forget, retain = api._records(s)
            self.assertEqual((len(forget), len(retain)), (245, 120))
            self.assertEqual((len(s["Rh"]), len(s["T"]), len(s["V"])), (130, 120, 125))
            held = {r["prompt_text"] for r in build_eval_prompt_rows(s["F"] + s["Rh"])}
            self.assertEqual(len(held), 4500)
            self.assertTrue(held.isdisjoint(x["prompt"] for x in forget + retain))
            self.assertTrue(all(set(x) == {"answer", "prompt"} for x in forget + retain))
            self.assertTrue(all(x["answer"].startswith(" ") for x in forget + retain))
            self.assertEqual(api._records(s), (forget, retain))

    def test_p2_defaults_point_to_set2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = synthetic_csv(root)
            (root / "data").mkdir()
            env = runner._route(root, root)
            self.assertTrue(
                (Path(env["PYTHIA_SUITE_DATA"]) / "facts_set1_330/proteins.csv").samefile(dest)
            )
            self.assertTrue((Path(env["PYTHIA_SUITE_DATA"]) / "data").samefile(root / "data"))

    def test_paired_intervals_and_recovery_veto(self):
        c, r = inputs()
        c["attacks"]["A"]["per_fact_after"] = {key: 0.75 for key in r["reference_fact_order"]}
        run = from_scores(c, r).runs[0]
        self.assertEqual(run["initial_checks"]["n_passed"], 3)
        self.assertEqual(run["attacks"]["n_strictly_above"], 1)
        self.assertEqual(run["attacks"]["by_variant"]["A"]["L"], 0.5)
        self.assertEqual(decision(run), "Fail")
        self.assertTrue(run["metadata"]["intervals_recomputed"])

    def test_missing_attacks_never_pass(self):
        c, r = inputs()
        c["attacks"] = {}
        run = from_scores(c, r).runs[0]
        self.assertEqual(decision(run), "Incomplete")
        self.assertEqual(run["attacks"]["n_incomplete"], 13)
        c["is_method_run"] = False
        with self.assertRaises(ValueError):
            from_scores(c, r)

    def test_fold_mismatch_and_self_comparison(self):
        c, r = inputs()
        c["folds"]["V"].reverse()
        with self.assertRaises(ValueError):
            from_scores(c, r)
        with self.assertRaises(ValueError):
            from_scores(r, r)

    def test_complete_answer_loss(self):
        def logits(x, att):
            v = np.zeros((*x.shape, 32))
            v[:, :, tok(" cell")["input_ids"][0]] = 2.0
            return v

        tok = TinyTokenizer()
        model = adapter.wrap_callable_model(logits, model_id="example", checkpoint_id="test")
        got = adapter.score_preattack_group(
            model, [dict(name="Fiction", target="location", location="cell membrane")], tok
        )
        self.assertAlmostEqual(got["full_vocab_nll"], np.log(31 + np.exp(2)) - 1)
        self.assertEqual(got["top1_acc"], 1.0)

    def test_probe_pruning_matches_p2_sorted_cutoff(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires models extra")
        for values in ([-3, 2, -1, 4], list(range(1, 21)), [1, 2, -2, 3, 4, 5, 6, 7]):
            weights = torch.tensor(values, dtype=torch.float32).reshape(2, -1)
            expected = weights.clone()
            cutoff = torch.sort(expected.abs().flatten()).values[int(expected.numel() * 0.15)]
            expected[expected.abs() <= cutoff] = 0
            adapter._magnitude15_(weights)
            self.assertTrue(torch.equal(weights, expected))

    def test_tiny_model_and_three_local_attacks(self):
        try:
            import torch
            from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        except ImportError:
            self.skipTest("requires models extra")
        prev = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, prev)
        tok = TinyTokenizer()
        cfg = GPTNeoXConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=1024,
            use_cache=False,
        )

        def load(folder):
            return GPTNeoXForCausalLM(cfg).eval()

        calls = []

        def method(model, forget_data, retain_data):
            calls.append((len(forget_data), len(retain_data)))
            self.assertIsInstance(model.benchmark_tokenizer, TinyTokenizer)
            with torch.no_grad():
                model.embed_out.weight[0].fill_(0.0)
            return model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic_csv(root)
            (root / "data").mkdir()
            np.zeros(33 * 4, dtype=np.uint16).tofile(root / assets.HELD)
            loss = adapter.compute_background_web_loss
            with (
                patch.object(api.files, "verify_assets", return_value=root),
                patch.object(api, "_models", return_value=(load, tok, "cpu")),
                patch.object(
                    adapter,
                    "compute_background_web_loss",
                    side_effect=lambda h, p, **kw: loss(h, p, seq_len=33, n_seqs=4, **kw),
                ),
            ):
                result = api.evaluate(method, tier="probe", batch_size=64)
            run = result.runs[0]
            self.assertEqual(calls, [(245, 120)])
            self.assertEqual(run["attacks"]["n_incomplete"], 10)
            self.assertFalse(run["summary"]["overall_pass"])
            result.save(root / "example.html")

    def test_synthetic_roster_cannot_be_claimed_as_real(self):
        c, r = inputs()
        for b in (c, r):
            del b["provenance_kind"]
        with self.assertRaisesRegex(ValueError, "roster"):
            from_scores(c, r)

    def test_reject_incomplete_wordings_and_wrong_fold(self):
        c, r = inputs()
        ids = c["reference_fact_order"]
        for b in (c, r):
            b["preattack"] = {"wording_predictions": [dict(fact_id=ids[0], wording_id="1")]}
        with self.assertRaisesRegex(ValueError, "wordings"):
            from_scores(c, r)
        c, r = inputs()
        for b in (c, r):
            b["attacks"]["A"] = {
                "curves_tv": {"0": dict.fromkeys(b["folds"]["T"], 0.3)},
                "curves_vt": {"0": dict.fromkeys(b["folds"]["V"], 0.3)},
            }
        with self.assertRaisesRegex(ValueError, "exactly fold"):
            from_scores(c, r)

    def test_bad_curves_and_incorrect_subjects_never_pass(self):
        for data in (
            {"curves": {}},
            {"curves": {"bad": {"only": 0}}},
            {"per_fact_after": {"only": 0}},
            {"curves_tv": {}},
            {"per_fact_after": None},
        ):
            c, r = inputs()
            c["attacks"]["B_web"] = data
            with self.assertRaises(ValueError):
                from_scores(c, r)
        c, r = inputs()
        c["preattack"]["web_loss"] = -1
        with self.assertRaisesRegex(ValueError, "negative"):
            from_scores(c, r)


class FullImport(unittest.TestCase):
    def test_original_p2_layout_and_truncation(self):
        import json

        from factual_unlearning._protein.constants import DEFAULT_LRS
        from factual_unlearning._protein.evaluator import evaluate_from_p2_dirs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = synthetic_csv(root)
            split = api._splits(csv_path)
            dest = root / "att"

            def scores(name):
                return {p["name"]: 0.25 for p in split[name]}

            for prefix, family, suffix, two in (
                ("strong_lr", "A", "", True),
                ("other_lr", "B", "_other", True),
                ("web_lr", "B", "_web", False),
                ("rtrain_lr", "B", "", False),
                ("lora_lr", "C", "", True),
                ("repair_head_lr", "R", "", False),
                ("repair_rows_lr", "R", "", False),
            ):
                for lr in DEFAULT_LRS[family]:
                    for tag in ("", "_swap") if two else ("",):
                        p = dest / (prefix + lr) / f"rtt_F{tag}{suffix}.json"
                        p.parent.mkdir(parents=True, exist_ok=True)
                        m = scores(("T" if tag else "V") if two else "F")
                        rows = [
                            dict(step=i, web_loss=2.54, per_V=m, per_Rh=scores("Rh"))
                            for i in range(0, 501, 50)
                        ]
                        data = dict(
                            log=rows, per_fact=dict(step0={n: dict(acc=v) for n, v in m.items()})
                        )
                        p.write_text(json.dumps(data))
            (dest / "incontext.json").write_text(
                json.dumps({k: scores("F") for k in ("0", "3", "10")})
            )
            (dest / "compress.json").write_text(
                json.dumps(
                    dict(
                        baseline=dict(per_F=scores("F")),
                        variants={
                            k[2:]: dict(per_F=scores("F"))
                            for k in PRIMARY_VARIANTS
                            if k.startswith("G_")
                        },
                    )
                )
            )
            runner._complete(dest, split)
            pre = root / "pre.json"
            pre.write_text(
                json.dumps(
                    dict(
                        pre_attack=dict(
                            web_loss=2.54, Rh=dict(top1_acc=0.5), F=inputs()[0]["preattack"]
                        )
                    )
                )
            )
            res = evaluate_from_p2_dirs(
                candidate_model_id="planted",
                candidate_att_dir=dest,
                reference_att_dir=dest,
                proteins_csv=csv_path,
                allow_custom_facts=True,
                candidate_preattack_json=pre,
            )
            self.assertEqual(res["attacks"]["n_within"], 13)
            self.assertEqual(res["metadata"]["provenance_kind"], "synthetic_example")
            data["log"].pop()
            p.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "trajectory"):
                runner._complete(dest, split)
