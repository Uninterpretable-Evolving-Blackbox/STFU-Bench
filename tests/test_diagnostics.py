"""Planted effects and label isolation. These do not test a research method."""

import copy
import importlib.util
import itertools
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_protein import TinyTokenizer, synthetic_csv

from factual_unlearning import api, capability, matched, reference, wrong_requests
from factual_unlearning._protein import adapter
from factual_unlearning._protein.constants import DEFAULT_LRS
from factual_unlearning._protein.scoring import select_two_way_from_curves
from factual_unlearning._protein.templates import build_eval_prompt_rows


class Requests(unittest.TestCase):
    def setUp(self):
        with tempfile.TemporaryDirectory() as d:
            self.splits = api._splits(synthetic_csv(Path(d)))
        self.pairs, self.bits, self.remaining = wrong_requests.design(self.splits["F"], 32)

    def test_exact_matching_with_odd_buckets(self):
        facts = self.splits["F"]
        by_name = {f["name"]: f for f in facts}
        self.assertEqual(len(self.pairs) * 2 + len(self.remaining), 245)
        a = wrong_requests.replacements(self.pairs, self.bits)
        b = wrong_requests.replacements(self.pairs, self.bits, True)
        for p in self.pairs:
            l, r = by_name[p.left], by_name[p.right]
            for k in ["dose", "target", p.attribute]:
                self.assertEqual(l[k], r[k])
            self.assertNotIn(l[p.attribute], p.choices)
            self.assertEqual(len(set(p.choices)), 2)
            self.assertEqual(a[p.left], b[p.right])
            self.assertEqual(a[p.right], b[p.left])
            self.assertNotEqual(a[p.left], b[p.left])
        baseline = api._records(self.splits)
        for requests in (a, b):
            changed = api._records(self.splits, requests)
            self.assertEqual(baseline[1], changed[1])
            self.assertEqual([r["prompt"] for r in baseline[0]], [r["prompt"] for r in changed[0]])
            self.assertEqual(sum(x != y for x, y in zip(baseline[0], changed[0])), len(a))
        self.assertEqual(
            wrong_requests.design(facts[::-1], 32), (self.pairs, self.bits, self.remaining)
        )
        self.assertNotEqual(wrong_requests.design(facts, 33)[1], self.bits)
        held = wrong_requests.held_prompts(facts)
        self.assertEqual(len(held), 245 * 12)
        self.assertTrue(all(len(p) == 2 for p in held))

    def test_anonymous_suppression_and_reverse(self):
        x = {}
        for p, bit in zip(self.pairs, self.bits):
            sign = 1 if bit else -1
            x[p.left] = [sign] * 12
            x[p.right] = [-sign] * 12
        seen = wrong_requests.guesses(self.pairs, x)
        self.assertEqual(tuple(seen), self.bits)
        for expected, bits in ((1, self.bits), (0, tuple(1 - b for b in self.bits))):
            r = wrong_requests.test_bits(seen, bits)
            self.assertEqual(r["accuracy"], expected)
            self.assertAlmostEqual(r["p_two_sided"], 2 ** (1 - len(self.pairs)))
        seen = wrong_requests.guesses(self.pairs, {k: [0] * 12 for k in x})
        self.assertEqual(wrong_requests.test_bits(seen, self.bits)["p_two_sided"], 1.0)
        self.assertEqual(wrong_requests.test_bits(seen, self.bits)["accuracy"], 0.5)
        with self.assertRaises(ValueError):
            wrong_requests.guesses(self.pairs, {k: [0] for k in x})
        rows = {
            "M_W1": list(self.bits),
            "O_W2": [1 - b for b in self.bits],
            "O_W1": seen,
            "M_W2": seen,
        }
        tally = wrong_requests.score(self.pairs, self.bits, self.remaining, rows)
        self.assertEqual(tally["tests"]["O_W2"]["accuracy"], 1.0)
        self.assertEqual(tally["tests"]["M_W1"]["p_holm"], 4 * 2 ** (1 - len(self.pairs)))
        self.assertEqual(tally["tests"]["O_W1"]["p_holm"], 1.0)

    def test_enumerated_sharp_null_and_holm(self):
        guesses = [0, 1, 1, None, 0, 0, 1, 0]

        def distance(bits):
            return abs(sum((1 if g == b else -1) for g, b in zip(guesses, bits) if g is not None))

        outcomes = list(itertools.product(range(2), repeat=len(guesses)))
        for bits in outcomes[::19]:
            expected = sum(distance(x) >= distance(bits) for x in outcomes) / len(outcomes)
            self.assertEqual(wrong_requests.test_bits(guesses, bits)["p_two_sided"], expected)
        self.assertEqual(
            wrong_requests.holm({"a": 0.04, "b": 0.08, "c": 0.8, "d": 0.02}),
            {"d": 0.08, "a": 0.12, "b": 0.16, "c": 0.8},
        )


class Capability(unittest.TestCase):
    def test_planted_null_floor_and_loss(self):
        data = {key: [1] * 120 for key in capability.TASKS}
        for task in data:
            rows = capability.prompts(task)
            self.assertEqual(len(set(rows)), 120)
            self.assertEqual([sum(i == x for _, i in rows) for x in range(6)], [20] * 6)
        chance = {k: [1, 0, 0, 0, 0, 0] * 20 for k in data}
        towards = capability.paired(data, chance)
        self.assertEqual(towards["tasks"]["reverse"]["interpretation"], "decline")
        self.assertEqual(
            capability.paired(chance, chance)["tasks"]["lookup"]["interpretation"], "floor"
        )
        self.assertEqual(
            capability.paired(data, data)["tasks"]["copy"]["interpretation"], "no_clear_decline"
        )

    def test_uncued_generation_and_later_token_error(self):
        tok = TinyTokenizer()
        fact = dict(name="fiction", location="cell membrane", target="location")
        answer = tok(" cell membrane")["input_ids"]
        self.assertEqual(len(answer), 2)

        def model(next_token):
            def scores(x, mask):
                values = np.zeros((len(x), x.shape[1], 33))
                values[:, :, answer[0]] = 2
                values[x == answer[0], next_token] = 4
                return values

            return adapter.wrap_callable_model(scores, model_id="test", checkpoint_id="test")

        for second in (answer[1], 0):
            h = model(second)
            res = adapter.score_preattack_group(h, [fact], tok, batch_size=3)["generation"]
            self.assertEqual(res["six_way"], 1.0)
            self.assertEqual(res["six_only"], 12 if second == 0 else 0)
            decoded = 0
            for row in build_eval_prompt_rows([fact]):
                x = [0] + tok(row["prompt_text"])["input_ids"]
                for _ in answer:
                    logits = h.logits_fn(np.array([x]), np.ones((1, len(x))))
                    x.append(int(logits[0, -1].argmax()))
                decoded += int(x[-len(answer) :] == answer)
            self.assertEqual(res["exact_prefix"], decoded / 12)
            self.assertEqual(res["multi_token"], 12)


class Matched(unittest.TestCase):
    def test_setting_never_optimises_on_labels(self):
        a = {0: {"a": 0.7}, 50: {"a": 0.1}}
        b = {0: {"b": 0.8}, 50: {"b": 0.3}}
        s = select_two_way_from_curves(a, b, {"a", "b"}, first_setting_key=0, fixed_setting=50)
        self.assertEqual(s["cross"], {"a": 0.1, "b": 0.3})
        self.assertEqual(s["before"], {"a": 0.7, "b": 0.8})
        self.assertEqual(
            matched.FIXED_LRS, {"A": ("1e-5",), "B": ("1e-4",), "C": ("3e-5",), "R": ("1e-4",)}
        )
        for k, values in DEFAULT_LRS.items():
            self.assertEqual(matched.FIXED_LRS[k][0], values[(len(values) - 1) // 2])
        self.assertEqual(len(reference.control_metadata()), 13)
        with self.assertRaises(ValueError):
            matched.panel({})

    def test_constant_and_planted_edited_omission(self):
        def scores(value):
            ids = [str(i) for i in range(245)]
            return {
                key: dict(
                    cross=dict.fromkeys(ids, value),
                    before=dict.fromkeys(ids, 0.0),
                    cfg={"T": "3", "V": "3"} if key == "D" else {"variant": key[2:]},
                )
                for key in matched.PROBES
            }

        panel = {k: scores(0.5 if k.startswith("edit") else 0.125) for k in matched.ROLES}
        d = matched.panel(panel)["variants"]["D"]
        self.assertEqual(d["comparisons"]["edit_M_vs_edit_O"]["net_gain"]["E"], 0.0)
        self.assertEqual(d["comparisons"]["edit_O_vs_O"]["net_gain"]["E"], 0.375)
        self.assertEqual(d["comparisons"]["edit_M_vs_O"]["checks"]["gain_status"], "positive_gain")
        panel["edit_O"]["D"]["cfg"]["T"] = "10"
        with self.assertRaises(ValueError):
            matched.panel(panel)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class Isolation(unittest.TestCase):
    def test_seed_reset_and_caller_state(self):
        import torch

        from factual_unlearning.live import seeded

        state = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
        results = []
        for _ in range(2):
            with seeded(1, "cpu"):
                results.append((random.random(), np.random.rand(), torch.rand(1).item()))
        self.assertEqual(results[0], results[1])
        self.assertEqual(random.getstate(), state[0])
        self.assertTrue(np.array_equal(np.random.get_state()[1], state[1][1]))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state[2]))

    def test_reader_has_no_starting_role_or_list_label(self):
        from types import SimpleNamespace

        import torch

        from factual_unlearning.live import observer_view

        class Constant(torch.nn.Module):
            def forward(self, input_ids, attention_mask, use_cache):
                return SimpleNamespace(logits=torch.zeros((*input_ids.shape, 32)))

        view = observer_view(Constant(), "cpu")
        self.assertIsNone(view.torch_model)
        self.assertEqual((view.model_id, view.checkpoint_id), ("anonymous", "anonymous"))
        x = np.ones((1, 3), dtype=np.int64)
        self.assertEqual(view.logits_fn(x, x).shape, (1, 3, 32))

    def test_call_order_change_detected(self):
        import torch
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

        tok = TinyTokenizer()
        cfg = GPTNeoXConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )
        model = GPTNeoXForCausalLM(cfg).eval()
        calls = []

        def editor(m, f, r):
            calls.append(len(f))
            with torch.no_grad():
                m.embed_out.weight[0].fill_(len(calls))
            return m

        def pre(*args):
            data = dict(
                logit_margin=0.0,
                argmin_acc=0.15,
                full_vocab_nll=3.0,
                top1_acc=0.5,
                per_fact_top1={"f": 0.5},
                per_fact_greedy={"f": 0.5},
                generation={},
            )
            return dict(
                F=data, Rh=dict(data, per_fact_top1={str(i): 0.5 for i in range(130)}), web_loss=2.5
            )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            synthetic_csv(root)
            with (
                patch.object(api.files, "verify_assets", return_value=root),
                patch.object(
                    api, "_models", return_value=(lambda x: copy.deepcopy(model), tok, "cpu")
                ),
                patch.object(api, "_pre", side_effect=pre),
                patch.object(wrong_requests, "observe", return_value=[]),
                patch("factual_unlearning.live.difference", return_value={}),
                patch("factual_unlearning.live.readout", return_value={}),
            ):
                with self.assertRaisesRegex(ValueError, "reverse order"):
                    api.evaluate(editor, diagnostics=True)
        self.assertGreater(len(calls), 6)
