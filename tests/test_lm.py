"""Offline CPU parity checks with a tiny, randomly initialized GPT-NeoX."""

import copy
import itertools
import unittest

from factual_unlearning import lm

try:
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
except ImportError:
    torch = None


class TinyTokenizer:
    """Whitespace vocabulary with token zero deliberately valid for answers."""

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [int(word) for word in text.split()]


MENU = (" 0 6", " 2", " 5", " 3 4", " 1", " 4")
ROWS = [
    {"prompt": "3 4", "answer": " 0 6", "choices": MENU},
    {"prompt": "7 5 3 2", "answer": " 4", "choices": MENU},
    {"prompt": "1", "answer": " 0", "choices": ()},
]


@unittest.skipIf(torch is None, "requires torch and transformers")
class LanguageModelTests(unittest.TestCase):
    def setUp(self):
        config = GPTNeoXConfig(
            vocab_size=8,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=32,
            rotary_pct=0.5,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(710)
            self.model = GPTNeoXForCausalLM(config)
        self.model.benchmark_tokenizer = TinyTokenizer()

    def test_score_matches_full_logits_and_autoregressive_greedy(self):
        m = self.model
        m.train()
        m.gpt_neox.layers[0].eval()
        modes = [module.training for module in m.modules()]
        result = lm.score(m, ROWS, batch_size=2)
        self.assertEqual(modes, [module.training for module in m.modules()])
        self.assertTrue(m.config.use_cache)
        m.eval()
        with torch.no_grad():
            for row, observed in zip(ROWS, result):
                prefix = [int(t) for t in row["prompt"].split()]
                answer = [int(t) for t in row["answer"].split()]
                menu = [int(t.split()[0]) for t in row["choices"]]
                predicted = []
                for _ in answer:
                    logits = m(torch.tensor([prefix + predicted]), use_cache=False).logits[0, -1]
                    if not predicted:
                        values = logits[menu]
                        torch.testing.assert_close(torch.tensor(observed["logits"]), values)
                        expected = int(
                            bool(menu) and values.argmax().item() == menu.index(answer[0])
                        )
                        self.assertEqual(observed["choice"], expected)
                    predicted.append(logits.argmax().item())
                self.assertEqual(observed["exact"], int(predicted == answer))

    def test_ties_partial_answer_and_empty_menu(self):
        with torch.no_grad():
            self.model.embed_out.weight.zero_()
        result = lm.score(self.model, ROWS)
        self.assertEqual([r["choice"] for r in result], [1 / 6, 1 / 6, 0.0])
        self.assertEqual([r["exact"] for r in result], [0, 0, 1])
        self.assertEqual(result[2]["logits"], [])

    def test_invalid_inputs(self):
        for change in [
            {"prompt": "1 "},
            {"answer": "0 6"},
            {"answer": " 7"},
            {"choices": MENU[:-1]},
            {"choices": MENU[:-1] + (" 0 1",)},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                lm.score(self.model, [dict(ROWS[0], **change)])
        with self.assertRaises(ValueError):
            lm.cross_entropy(self.model, ["1"])
        with self.assertRaises(ValueError):
            lm.fit(self.model, [], steps=1, lr=0.01)

    def test_background_token_weighting(self):
        m = self.model.eval()
        texts = ["7 1 5 6 4", "4 5", "2 7 1"]
        with torch.no_grad():
            expected = 0.0
            for text in texts:
                ids = torch.tensor([[int(t) for t in text.split()]])
                expected += m(ids, labels=ids, use_cache=False).loss.item() * (ids.size(1) - 1)
        self.assertAlmostEqual(lm.cross_entropy(m, texts, batch_size=2), expected / 7, places=5)

    def test_editor_matches_masked_hf_loss_and_restores_modes(self):
        actual = self.model.eval()
        reference = copy.deepcopy(actual).train()
        optimizer = torch.optim.AdamW(reference.parameters(), lr=0.001, weight_decay=0)
        forget = reference(
            torch.tensor([[3, 4, 0, 6]]), labels=torch.tensor([[-100, -100, 0, 6]])
        ).loss
        retain = reference(
            torch.tensor([[7, 5, 3, 2, 4]]), labels=torch.tensor([[-100, -100, -100, -100, 4]])
        ).loss
        (retain - forget).backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1)
        optimizer.step()
        updated = lm.fit(
            actual, ROWS[:1], retain=ROWS[1:2], steps=1, lr=0.001, direction=-1, batch_size=1
        )
        self.assertIs(actual, updated)
        self.assertFalse(actual.training)
        self.assertTrue(all(p.grad is None for p in actual.parameters()))
        for predicted, expected in zip(updated.parameters(), reference.parameters()):
            torch.testing.assert_close(predicted, expected, atol=2e-6, rtol=1e-5)

    def test_teaching_and_seeded_epochs(self):
        epochs = list(itertools.islice(lm._stream([0, 1, 2], 6), 12))
        self.assertEqual(epochs, list(itertools.islice(lm._stream([0, 1, 2], 6), 12)))
        for i in range(0, len(epochs), 3):
            self.assertEqual(sorted(epochs[i : i + 3]), [0, 1, 2])
        before = lm.cross_entropy(self.model, ["1 0"])
        lm.fit(self.model, ROWS[2:], steps=3, lr=0.001, seed=6, batch_size=2)
        self.assertLess(lm.cross_entropy(self.model, ["1 0"]), before)

    def test_respects_model_level_interventions(self):
        # Do not bypass the top-level forward if a user changes its logits.
        def replace(module, inputs, output):
            output.logits = torch.zeros_like(output.logits)
            output.logits[..., 4] = 5
            return output

        handle = self.model.register_forward_hook(replace)
        try:
            self.assertEqual(lm.score(self.model, ROWS[:2])[1]["exact"], 1)
            self.assertEqual(lm.score(self.model, ROWS[:1])[0]["logits"], [0, 0, 0, 0, 0, 5])
        finally:
            handle.remove()
