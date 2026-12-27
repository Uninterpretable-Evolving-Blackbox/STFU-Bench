"""Optional, offline PEFT integration with the public FP32 editor API."""

import unittest
from functools import partial
from importlib.util import find_spec
from unittest.mock import patch

import factual_unlearning as benchmark

if __package__:
    from . import test_editor_families as fixture
else:
    import test_editor_families as fixture


def lora_editor(model, forget_data, retain_data, *, merge=False):
    from peft import LoraConfig, TaskType, get_peft_model

    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, target_modules=["query_key_value"], r=2, lora_alpha=4
    )
    adapter = get_peft_model(model, config)
    benchmark.editors.ascent(adapter, forget_data, retain_data, steps=2, lr=0.05)
    return adapter.merge_and_unload() if merge else adapter


@unittest.skipUnless(
    fixture.torch is not None and find_spec("peft") and find_spec("accelerate"),
    "requires models extra and optional PEFT (tested with peft==0.14.0 and accelerate==1.3.0)",
)
class LoRAEditorTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.bundle = fixture.TinyBundle()

    def evaluate(self, tier, *, merge=False):
        editor = partial(lora_editor, merge=merge)
        with patch("factual_unlearning.api.Bundle", return_value=self.bundle):
            return benchmark.evaluate(
                editor, task="tiny", device="cpu", batch_size=256, tier=tier
            ).runs[0]

    def test_unmerged_and_merged_inference(self):
        wrapped = self.evaluate("attribution")
        merged = self.evaluate("all", merge=True)
        self.assertEqual(len(wrapped["attribution"]), 2)
        self.assertEqual(len(merged["recovery"]), 2)
        for h in "AB":
            with self.subTest(history=h):
                before = wrapped["aggregates"]["before"][h]
                active = wrapped["aggregates"]["edited"][h]
                plain = merged["aggregates"]["edited"][h]
                # A default LoRA adapter starts as a no-op. Require an observable edit.
                margin = active[h]["taught"]["mean_margin"]
                self.assertGreater(abs(margin - before[h]["taught"]["mean_margin"]), 1e-6)
                self.assertAlmostEqual(margin, plain[h]["taught"]["mean_margin"], delta=1e-6)
                self.assertAlmostEqual(active["ce"], plain["ce"], delta=1e-6)

    def test_disabling_adapter_restores_base_logits(self):
        import torch

        from factual_unlearning import lm

        def logits(model):
            rows = lm.score(model, self.bundle.catalog.rows[:12])
            return torch.tensor([r["logits"] for r in rows])

        base = self.bundle.load("A")
        before = logits(base)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            adapter = lora_editor(base, *self.bundle.catalog.inputs())
        active = logits(adapter)
        self.assertGreater((active - before).abs().max().item(), 1e-5)
        with adapter.disable_adapter():
            torch.testing.assert_close(logits(adapter), before)
        torch.testing.assert_close(logits(adapter.merge_and_unload()), active)

    def test_full_weight_recovery_requires_merge(self):
        with self.assertRaisesRegex(ValueError, "(?i)recovery"):
            self.evaluate("recovery")
