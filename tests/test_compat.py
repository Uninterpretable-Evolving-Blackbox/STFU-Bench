"""The compatibility probe runs a real callback, without benchmark outcomes."""

import unittest
from unittest.mock import patch

import factual_unlearning as b

if __package__:
    from . import test_editor_families as fixture
else:
    import test_editor_families as fixture


class Contract(unittest.TestCase):
    def test_signature_error_precedes_loading(self):
        with self.assertRaisesRegex(TypeError, "forget_data"):
            b.check_editor(lambda model: model, assets="missing")


@unittest.skipIf(fixture.torch is None, "needs models extra")
class Probe(unittest.TestCase):
    def setUp(self):
        self.addCleanup(fixture.torch.set_num_threads, fixture.torch.get_num_threads())
        fixture.torch.set_num_threads(2)
        loader = patch("factual_unlearning.api.Bundle", return_value=fixture.TinyBundle())
        loader.start()
        self.addCleanup(loader.stop)

    def test_one_call_and_no_verdict(self):
        calls = []

        def edit(m, f, r):
            calls.append((len(f), len(r)))
            return m

        result = b.check_editor(edit)
        self.assertEqual(calls, [(240, 120)])
        self.assertTrue(result["forward_checked"] and result["recovery_layout_ok"])
        self.assertNotIn("verdict", result)

    def test_rejects_unsupported_interfaces(self):
        def logits_only(m, f, r):
            m.forward = lambda **kwargs: {"logits": fixture.torch.zeros(2, 3)}
            return m

        def changed_vocab(m, f, r):
            m.config.vocab_size += 1
            return m

        def generate_only(m, f, r):
            m.generate = lambda **kwargs: "abstain"
            return m

        for callback, error, text in [
            (lambda m, f, r: None, TypeError, "PyTorch"),
            (lambda m, f, r: "API output", TypeError, "PyTorch"),
            (lambda m, f, r: m.half(), ValueError, "FP32"),
            (logits_only, ValueError, "forward logits"),
            (changed_vocab, ValueError, "vocabulary"),
            (generate_only, ValueError, "generate"),
        ]:
            with self.subTest(text=text), self.assertRaisesRegex(error, text):
                b.check_editor(callback)

    def test_pruning_and_materialized_checkpoint(self):
        from torch.nn.utils import prune

        def trim(m, f, r, *, permanent=False):
            prune.l1_unstructured(m.embed_out, "weight", amount=0.01)
            if permanent:
                prune.remove(m.embed_out, "weight")
            return m

        masked = b.check_editor(trim)
        self.assertFalse(masked["recovery_layout_ok"])
        self.assertIn("pruning", masked["recovery_issue"])
        materialized = b.check_editor(lambda m, f, r: trim(m, f, r, permanent=True))
        self.assertTrue(materialized["recovery_layout_ok"])

    def test_forward_wrapper_with_aligned_logits(self):
        import torch

        class Offset(torch.nn.Module):
            def __init__(self, parent):
                super().__init__()
                self.parent = parent
                self.config = parent.config

            def forward(self, **kwargs):
                logits = self.parent(**kwargs).logits
                return {"logits": logits * 0.8}

        result = b.check_editor(lambda m, f, r: Offset(m))
        self.assertTrue(result["forward_checked"])
        self.assertFalse(result["recovery_layout_ok"])

    def test_distillation_and_materialized_layer_projection(self):
        # Exercise activation matching, KL preservation and a dense matrix edit.
        # These check interfaces only, not any published algorithm's settings.
        import copy

        import torch
        import torch.nn.functional as F

        def train(m, f, r):
            teacher = copy.deepcopy(m).requires_grad_(False).eval()
            p = m.gpt_neox.layers[0].mlp.dense_4h_to_h.weight
            with torch.no_grad():
                p[:, 0].zero_()
            ids = torch.tensor(
                [
                    m.benchmark_tokenizer.encode(q[0]["prompt"], add_special_tokens=False)
                    for q in (f, r)
                ]
            )
            base = teacher(input_ids=ids, output_hidden_states=True)
            current = m(input_ids=ids, output_hidden_states=True)
            preserve = F.kl_div(
                current.logits[1].log_softmax(-1), base.logits[1].softmax(-1), reduction="batchmean"
            )
            redirect = F.mse_loss(current.hidden_states[-1][0, -1], -base.hidden_states[-1][0, -1])
            (grad,) = torch.autograd.grad(preserve + redirect, p)
            self.assertGreater(grad.abs().max().item(), 0.0)
            with torch.no_grad():
                p.sub_(0.01 * grad)
            return m

        result = b.check_editor(train)
        self.assertTrue(result["forward_checked"] and result["recovery_layout_ok"])
