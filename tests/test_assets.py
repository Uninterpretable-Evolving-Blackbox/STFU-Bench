"""Build a tiny local bundle without downloads to exercise the real loader and CLI."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import factual_unlearning as b
from factual_unlearning import assets, lm

try:
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, GPTNeoXTokenizerFast
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs models extra")
class Assets(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.src = Path(d.name) / "base"
        self.path = Path(d.name) / "out"
        task = assets.Task()
        tok = Tokenizer(models.WordLevel(unk_token="<|endoftext|>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.WordLevelTrainer(special_tokens=["<|endoftext|>"])
        tok.train_from_iterator(
            [r["prompt"] + r["answer"] for r in task.rows + task.teaching("A")] + task.texts,
            trainer=trainer,
        )
        hf = GPTNeoXTokenizerFast(tokenizer_object=tok)
        hf.save_pretrained(self.src)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(100)
            model = GPTNeoXForCausalLM(
                GPTNeoXConfig(
                    vocab_size=len(hf),
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    rotary_pct=0.5,
                    max_position_embeddings=96,
                )
            )
            model.save_pretrained(self.src, safe_serialization=True)
        weights, config = [
            assets.digest(self.src / f) for f in ("model.safetensors", "config.json")
        ]
        overrides = [
            patch.dict(assets.BASES, {"tiny": ("test", weights, config)}),
            patch.dict(
                assets.TOKENIZER, {f: assets.digest(self.src / f) for f in assets.TOKENIZER}
            ),
        ]
        for context in overrides:
            context.start()
            self.addCleanup(context.stop)

    def test_build_evaluate_compare_and_integrity(self):
        kwargs = dict(
            assets=self.path,
            base_dir=self.src,
            device="cpu",
            schedule=[(2, 0.001)],
            stabilization=[(1, 0.00001)],
            batch_size=128,
            progress=lambda _: None,
        )
        b.prepare("tiny", **kwargs)
        with self.assertRaises(FileExistsError):
            b.prepare("tiny", **kwargs)

        def step(m, f, r):
            return lm.fit(m, f, retain=r, direction=-1, steps=1, lr=0.00001)

        run = b.evaluate(
            step, task="tiny", assets=self.path, device="cpu", batch_size=96, tier="all"
        )
        self.assertEqual(run.runs[0]["verdict"], "inconclusive")
        self.assertEqual(len(run.runs[0]["attribution"]), 2)
        self.assertEqual(len(run.runs[0]["recovery"]), 2)
        (self.path / "B" / "model.safetensors").write_bytes(b"oops")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            assets.Bundle("tiny", self.path)
