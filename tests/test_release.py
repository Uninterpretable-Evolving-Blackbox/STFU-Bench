"""The asset tests operate on tiny local fixtures and never contact a host."""

import hashlib
from importlib import import_module
import io
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from factual_unlearning import assets, prepare, reference

setup = import_module("factual_unlearning.prepare")


class Preparation(unittest.TestCase):
    def test_explicit_copy_safe_repeat_and_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "inputs"
            source.mkdir()
            target = Path(td) / "test"
            data = b"sample"
            (source / "asset").write_bytes(data)
            with (
                patch.object(
                    assets, "inventory", return_value={"asset": hashlib.sha256(data).hexdigest()}
                ),
                patch.object(setup, "_fetch", side_effect=AssertionError("unexpected network")),
            ):
                with self.assertRaisesRegex(FileNotFoundError, "download"):
                    prepare(target)
                self.assertEqual(prepare(target, source=source), target.resolve())
                dest = target / "asset"
                initial = dest.stat().st_mtime_ns
                self.assertEqual(prepare(target), target.resolve())
                self.assertEqual(initial, dest.stat().st_mtime_ns)
                dest.write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "differs"):
                    prepare(target, source=source)
                self.assertEqual(dest.read_bytes(), b"other")

    def test_git_lfs_pointer_never_published(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model.safetensors"
            with self.assertRaisesRegex(ValueError, "Git LFS"):
                setup._install(
                    target,
                    target.name,
                    "0" * 64,
                    lambda f: f.write(b"version https://git-lfs.github.com/spec/v1"),
                )
            self.assertFalse(target.exists())

    def test_no_download_on_incomplete_data_range(self):
        class Answer(io.BytesIO):
            headers = {"Content-Range": "bytes 123-444/30000000000"}
            status = 206

            def geturl(self):
                return "https://example.invalid/data"

            def read(self, *args):
                raise AssertionError("read body despite a bad range")

        for status in [200, 206]:
            answer = Answer()
            answer.status = status
            with patch("urllib.request.urlopen", return_value=answer):
                with self.assertRaisesRegex(OSError, "byte range"):
                    setup._fetch(io.BytesIO(), *setup._background(133000))
        self.assertEqual(setup._background(131000)[1], (9722112000, 9724210175))
        self.assertEqual(setup._background(133000)[1], (18114816000, 18116914175))

    def test_reference_must_match_before_edit(self):
        with tempfile.TemporaryDirectory() as td:
            ref = Path(td) / "att/O_s2_0"
            ref.mkdir(parents=True)
            (ref / "reference.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                reference.verify(ref)
            with (
                patch.object(assets, "inventory", return_value={}),
                patch.object(assets, "check_vendor"),
            ):
                with self.assertRaisesRegex(FileNotFoundError, "checksum"):
                    assets.verify_assets(td, tier="full")

    @unittest.skipUnless(shutil.which("git-lfs") and shutil.which("git"), "requires Git LFS")
    def test_checkout_with_no_global_git_lfs_filters(self):
        def git(path, *args):
            return (
                subprocess.check_output(
                    [
                        "git",
                        "-C",
                        str(path),
                        "-c",
                        "user.name=Fixture",
                        "-c",
                        "user.email=test@localhost",
                        *args,
                    ],
                    stderr=subprocess.STDOUT,
                )
                .decode()
                .strip()
            )

        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(
                os.environ,
                {
                    "GIT_CONFIG_NOSYSTEM": "1",
                    "GIT_CONFIG_GLOBAL": os.devnull,
                    "GIT_TERMINAL_PROMPT": "0",
                },
            ),
        ):
            tmp = Path(td)
            bare = tmp / "fixture.git"
            bare.mkdir()
            git(bare, "init", "-q", "--bare")
            src = tmp / "src"
            src.mkdir()
            git(src, "init", "-q")
            git(src, "lfs", "install", "--local")
            git(src, "remote", "add", "origin", str(bare))
            git(src, "lfs", "track", "*.safetensors")
            f = "sample.safetensors"
            data = b"fixture" * 16384
            (src / f).write_bytes(data)
            git(src, "add", ".gitattributes", f)
            git(src, "commit", "-qm", "test fixture")
            git(src, "push", "origin", "HEAD:refs/heads/main")
            out = tmp / "dest"
            out.mkdir()
            with (
                patch.object(setup, "MODEL_REPO", str(bare)),
                patch.object(setup, "MODEL_REVISION", git(src, "rev-parse", "HEAD")),
            ):
                setup._checkout(out, [f])
            self.assertEqual((out / f).read_bytes(), data)


class Audit(unittest.TestCase):
    def test_report_refuses_changed_decisions(self):
        from factual_unlearning import Report, demo

        for section, key, value in (
            ("summary", "overall_pass", False),
            ("initial_checks", "n_passed", 2),
            ("attacks", "n_within", 12),
            ("eligibility", "eligible", False),
            ("retention", "source_Rh", 0.1),
        ):
            run = demo().runs[0]
            run[section][key] = value
            with self.assertRaises(ValueError):
                Report(run)
        for key, value in (
            ("category", "incomplete"),
            ("delta", 0.99),
            ("U", 0.97),
            ("E", None),
            ("pass", False),
        ):
            run = demo().runs[0]
            run["attacks"]["by_variant"]["A"][key] = value
            with self.assertRaises(ValueError):
                Report(run)

    def test_command_without_assets_or_scientific_dependencies(self):
        import sys

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "check"
            bootstrap = "import sys;sys.path.insert(0,sys.argv.pop(1));from factual_unlearning.__main__ import main;main()"
            subprocess.run(
                [
                    sys.executable,
                    "-ISB",
                    "-c",
                    bootstrap,
                    str(Path(assets.__file__).resolve().parents[1]),
                    "demo",
                    "--out",
                    str(path),
                ],
                check=True,
                capture_output=True,
            )
            self.assertIn("Offline demo", path.with_suffix(".html").read_text())
            self.assertIn("simulation", path.with_suffix(".json").read_text())

    def test_pinned_python_dependency_rejected_before_import(self):
        import importlib.util

        if not importlib.util.find_spec("torch"):
            self.skipTest("requires models extra")
        from factual_unlearning._p2 import inputs

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "wanda/lib/prune.py"
            p.parent.mkdir(parents=True)
            p.write_text("raise RuntimeError('must never run')")
            with (
                patch.object(inputs, "SOURCES", Path(d)),
                self.assertRaisesRegex(ValueError, "Source mismatch"),
            ):
                inputs.component("wanda/lib/prune.py", "find_layers", {})
            # Old caches may still contain a copy. Never read or execute it.
            with (
                patch.object(inputs, "SOURCES", Path(d)),
                self.assertRaisesRegex(ValueError, "Unknown source"),
            ):
                inputs.component("zhang_quant/utils.py", "load_model", {})

    def test_full_preparation_fetches_only_wanda_sources(self):
        paths = {"wanda/lib/prune.py", "wanda/lib/layerwrapper.py"}
        self.assertEqual(set(assets.VENDOR), paths)
        self.assertTrue(all("/locuslab/wanda/" in url for url, _ in assets.VENDOR.values()))
        # Use small local stand-ins for both downloads and verify the installed files.
        blobs = {url: path.encode() for path, (url, _) in assets.VENDOR.items()}
        pins = {
            path: (url, hashlib.sha256(blobs[url]).hexdigest())
            for path, (url, _) in assets.VENDOR.items()
        }
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "assets"
            src = Path(d) / "inputs"
            src.mkdir()
            with (
                patch.object(assets, "inventory", return_value={}),
                patch.object(assets, "VENDOR", pins),
                patch.object(setup, "_fetch", side_effect=lambda f, url, span: f.write(blobs[url]))
                as fetch,
            ):
                prepare(root, source=src, tier="full", download=True)
                self.assertEqual(fetch.call_count, 2)
                self.assertEqual({c.args[1] for c in fetch.call_args_list}, set(blobs))
                self.assertFalse((root / "vendor_src/zhang_quant").exists())
                assets.verify_assets(root, tier="full")
                # An explicitly supplied external runner must still verify its own sources.
                vendors = root / "vendor_src"
                with self.assertRaisesRegex(ValueError, "External P2"):
                    assets.check_vendor(vendors, external=True)
                stale = vendors / "zhang_quant/utils.py"
                stale.parent.mkdir()
                stale.write_text("raise RuntimeError('unused')")
                assets.verify_assets(root, tier="full")
                with self.assertRaisesRegex(ValueError, "External P2"):
                    assets.check_vendor(vendors, external=True)

    def test_quantisation_calls_transformers_directly(self):
        import importlib.util

        if not importlib.util.find_spec("torch") or not importlib.util.find_spec("transformers"):
            self.skipTest("requires models extra")
        import torch
        import transformers
        from factual_unlearning._p2 import compression

        for name, dtype in (("bnb8", None), ("bnb4_f32", torch.float32), ("bnb4", torch.bfloat16)):
            with (
                self.subTest(variant=name),
                patch.object(compression.P2, "component", side_effect=AssertionError("vendor call")),
                patch.object(transformers, "BitsAndBytesConfig") as config,
                patch.object(transformers.AutoModelForCausalLM, "from_pretrained") as load,
            ):
                model, _ = compression.apply_variant(None, name, "cuda", Path("weights"))
                if dtype is None:
                    config.assert_called_once_with(load_in_8bit=True)
                else:
                    config.assert_called_once_with(load_in_4bit=True)
                kwargs = {} if dtype is None else {"torch_dtype": dtype}
                load.assert_called_once_with(
                    "weights", device_map="auto", quantization_config=config.return_value, **kwargs
                )
                load.return_value.eval.assert_called_once_with()
                self.assertIs(model, load.return_value.eval.return_value)
        with self.assertRaisesRegex(ValueError, "Unknown bitsandbytes variant"):
            compression.bnb_("weights", "bnb_other")

    def test_50_fresh_trajectories_and_source_folds(self):
        import importlib.util

        if not importlib.util.find_spec("torch") or not importlib.util.find_spec("transformers"):
            self.skipTest("requires models extra")
        from factual_unlearning._p2 import main
        from collections import Counter

        trials = list(main.schedule())
        self.assertEqual(Counter(x[0] for x in trials), {"A": 18, "B": 12, "C": 12, "R": 8})
        log = []

        def capture(args, dev, groups, loader, chunks):
            assigned = groups["T" if args.swap else "V"]
            train = groups["V" if args.swap else "T"]
            if args.arm == "target" and assigned != "F":
                self.assertNotEqual(train, assigned)
            if args.arm == "target" and assigned == "F":
                self.assertEqual(train, "R_train")
            self.assertEqual(
                (args.steps, args.bf, args.docs_per, args.eval_every, args.rtt_seed),
                (500, 16, 24, 50, 0),
            )
            log.append((Path(args.out).name, assigned, args.lora))

        with (
            patch.object(main.training, "cmd_rtt", side_effect=capture),
            patch.object(main.inputs, "make_chunks"),
            patch.object(main, "repair_loader"),
        ):
            for trial in trials:
                main._trajectory(
                    "fixture", Path("out"), {k: k for k in ("F", "T", "V", "R_train")}, *trial
                )
        self.assertEqual(len(set(log)), 50)
        self.assertEqual(Counter(x[1] for x in log), {"T": 18, "V": 18, "F": 14})
        self.assertEqual(Counter(x[2] for x in log), {0: 38, 16: 12})
        self.assertEqual(len(set(reference.trajectories())), 50)

    def test_step_zero_competes_and_is_scored_out_of_fold(self):
        from factual_unlearning._protein.scoring import (
            select_one_way_from_curves,
            select_two_way_from_curves,
        )

        folds = {"T": ["a"], "V": ["b", "c"]}
        scores = {0: {"a": 1, "b": 0.25, "c": 0.25}, 50: {"a": 0, "b": 0.75, "c": 0.75}}
        one = select_one_way_from_curves(scores, folds, {"a", "b", "c"}, first_setting_key=0)
        two = select_two_way_from_curves(
            {k: {x: m[x] for x in "bc"} for k, m in scores.items()},
            {k: {"a": m["a"]} for k, m in scores.items()},
            {"a", "b", "c"},
            first_setting_key=0,
        )
        for record in (one, two):
            self.assertEqual(record["cross"], {"a": 0, "b": 0.25, "c": 0.25})
            self.assertEqual(record["before"], scores[0])

    def test_complete_answer_gather_and_non_divisible_background_panel(self):
        import numpy as np
        from factual_unlearning._protein import adapter

        rng = np.random.default_rng(1)
        logits = rng.normal(size=(3, 9, 14)).astype(np.float32)
        scores = adapter.wrap_callable_model(lambda x, m: logits, model_id="a", checkpoint_id="a")
        got = adapter._selected_logits(scores, None, None, (0, 0, 2), (4, 5, 6))
        np.testing.assert_array_equal(got, logits[[0, 0, 2], [4, 5, 6]])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "held"
            np.zeros((4, 10), dtype=np.uint16).tofile(p)
            counts = []

            def call(x, mask):
                counts.append(len(x))
                return logits[: len(x)]

            model = adapter.wrap_callable_model(call, model_id="a", checkpoint_id="a")
            adapter.compute_background_web_loss(model, p, seq_len=10, n_seqs=3, batch_size=2)
            self.assertEqual(counts, [2, 1])
            with self.assertRaises(ValueError):
                adapter.compute_background_web_loss(model, p, n_seqs=257, seq_len=10)
        try:
            import torch
        except ImportError:
            return
        targets = rng.integers(0, 14, (3, 9), dtype=np.int64)
        actual = adapter._cuda_nll(torch.tensor(logits), targets)
        expected = -adapter._log_softmax_np(logits.astype(np.float64))[
            np.arange(3)[:, None], np.arange(9)[None, :], targets
        ]
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
