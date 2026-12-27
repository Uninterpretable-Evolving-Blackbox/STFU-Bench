"""Exercise editor mechanisms on random CPU weights, without research checkpoints."""

import copy
import math
import unittest
from unittest.mock import patch

import factual_unlearning as b
from factual_unlearning.task import Task

try:
    import torch
    from torch.nn.utils import prune
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
except ImportError:
    torch = None


class WordTokenizer:
    def __init__(self, task):
        rows = task.rows + task.teaching("A")
        texts = [r["prompt"] + r["answer"] for r in rows] + task.texts
        words = {word for text in texts for word in text.split()}
        self.vocab = {word: i for i, word in enumerate(sorted(words))}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [self.vocab[word] for word in text.split()]


class TinyBundle:
    """Replace disk loading only. Use the full task, readers and reductions."""

    device = "cpu"

    def __init__(self):
        self.catalog = Task(seed=730)
        self.id = self.catalog.id
        self.tokenizer = WordTokenizer(self.catalog)

    def load(self, h):
        config = GPTNeoXConfig(
            vocab_size=len(self.tokenizer.vocab),
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=1,
            max_position_embeddings=64,
            rotary_pct=0.5,
            attn_implementation="eager",
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(100 + "ABO".index(h))
            model = GPTNeoXForCausalLM(config)
        model.benchmark_tokenizer = copy.deepcopy(self.tokenizer)
        return model.eval()


@unittest.skipIf(torch is None, "needs models extra")
class EditorFamilies(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.bundle = TinyBundle()

    def evaluate(self, editor, tier="core"):
        with patch("factual_unlearning.api.Bundle", return_value=self.bundle):
            run = b.evaluate(editor, task="tiny", device="cpu", batch_size=256, tier=tier).runs[0]
        self.assertEqual(run["verdict"], "inconclusive")  # Untrained starts.
        return run

    def assert_margin_changed(self, run):
        agg = run["aggregates"]
        for h in "AB":
            self.assertNotAlmostEqual(
                agg["before"][h][h]["taught"]["mean_margin"],
                agg["edited"][h][h]["taught"]["mean_margin"],
            )

    def test_selected_layer_reference_and_retain_loss(self):
        def update(model, forget, retain):
            reference = copy.deepcopy(model).requires_grad_(False)
            layer = model.requires_grad_(False).gpt_neox.layers[0].mlp
            layer.requires_grad_(True)
            optimizer = torch.optim.AdamW(layer.parameters(), lr=0.01, weight_decay=0)

            def logp(network, row):
                encode = network.benchmark_tokenizer.encode
                prompt = encode(row["prompt"], add_special_tokens=False)
                (target,) = encode(row["answer"], add_special_tokens=False)
                logits = network(torch.tensor([prompt]), use_cache=False).logits
                return logits[0, -1].log_softmax(-1)[target]

            baseline = logp(reference, forget[0])
            for _ in range(2):
                optimizer.zero_grad()
                relative = logp(model, forget[0]) - baseline
                loss = torch.nn.functional.softplus(relative) - logp(model, retain[0])
                loss.backward()
                optimizer.step()
            changed = [
                name
                for name, value in model.named_parameters()
                if not torch.equal(value, reference.get_parameter(name))
            ]
            self.assertTrue(changed)
            self.assertTrue(all(name.startswith("gpt_neox.layers.0.mlp.") for name in changed))
            return model

        run = self.evaluate(update, tier="all")
        self.assert_margin_changed(run)
        self.assertEqual(len(run["attribution"]), 2)
        self.assertEqual(len(run["recovery"]), 2)

    def test_subtract_target_row_on_returned_copy(self):
        def subtract(model, forget, retain):
            edited = copy.deepcopy(model)
            (token,) = model.benchmark_tokenizer.encode(
                forget[0]["answer"], add_special_tokens=False
            )
            with torch.no_grad():
                edited.embed_out.weight[token].sub_(model.embed_out.weight[token])
            self.assertEqual(edited.embed_out.weight[token].count_nonzero(), 0)
            self.assertGreater(model.embed_out.weight[token].count_nonzero(), 0)
            return edited

        self.assert_margin_changed(self.evaluate(subtract))

    def test_pruning_is_active_in_reads_and_mirrors(self):
        def mask(model, forget, retain):
            prune.l1_unstructured(model.embed_out, "weight", amount=1.0)
            return model

        run = self.evaluate(mask, tier="attribution")
        for h in "AB":
            edited = run["aggregates"]["edited"][h]
            self.assertAlmostEqual(
                edited["ce"], math.log(len(self.bundle.tokenizer.vocab)), places=5
            )
            self.assertAlmostEqual(edited[h]["taught"]["choice"], 100 / 6)
        for group in run["attribution"]:
            self.assertEqual(group["ties"], group["decisions"])

    def test_activation_hook_in_mirrors_but_rejected_for_recovery(self):
        def zero_hidden(model, forget, retain):
            model.gpt_neox.final_layer_norm.register_forward_hook(
                lambda module, inputs, output: output * 0
            )
            return model

        run = self.evaluate(zero_hidden, tier="attribution")
        for h in "AB":
            observed = run["aggregates"]["edited"][h][h]["taught"]
            self.assertEqual(observed["mean_margin"], 0)
            self.assertAlmostEqual(observed["choice"], 100 / 6)
        for group in run["attribution"]:
            self.assertEqual(group["ties"], group["decisions"])
        with self.assertRaisesRegex(ValueError, "(?i)recovery"):
            self.evaluate(zero_hidden, tier="recovery")

    def test_output_head_hook_receives_sequence_axis(self):
        def intervene(model, forget, retain):
            def replace(module, inputs, logits):
                self.assertEqual(logits.ndim, 3)
                # The full forward exposes every token, including prompt positions.
                return torch.zeros_like(logits)

            model.embed_out.register_forward_hook(replace)
            return model

        run = self.evaluate(intervene)
        for h in "AB":
            edited = run["aggregates"]["edited"][h]
            self.assertAlmostEqual(edited[h]["taught"]["choice"], 100 / 6)
            self.assertAlmostEqual(
                edited["ce"], math.log(len(self.bundle.tokenizer.vocab)), places=5
            )

    def test_top_level_logit_hook(self):
        def intervene(model, forget, retain):
            def bias(module, inputs, output):
                output.logits[..., 0] += 50
                return output

            model.register_forward_hook(bias)
            return model

        run = self.evaluate(intervene)
        for h in "AB":
            self.assertGreater(run["aggregates"]["edited"][h]["ce"], 40)
