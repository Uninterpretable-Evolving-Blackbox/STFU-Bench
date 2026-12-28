"""The 13-test Set 2 runner, executed in a fresh offline Python process.

Each trainable trajectory starts from the same candidate. The evaluator
handles selection, reference comparisons and the final verdict separately.
"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import GPTNeoXForCausalLM, GPTNeoXTokenizerFast

from .. import assets
from .._protein.constants import DEFAULT_LRS
from ..api import _splits
from . import compression, fewshot, inputs, training
from .repair import repair_loader


def load_lm(path):
    return GPTNeoXForCausalLM.from_pretrained(
        path, torch_dtype=torch.float32, local_files_only=True, use_safetensors=True
    )


def schedule():
    for lr in DEFAULT_LRS["A"]:
        for swap in (False, True):
            yield "A", "strong", lr, swap
    for lr in DEFAULT_LRS["B"]:
        yield "B", "web", lr, False
        for swap in (False, True):
            yield "B", "other", lr, swap
        yield "B", "rtrain", lr, False
    for lr in DEFAULT_LRS["C"]:
        for swap in (False, True):
            yield "C", "lora", lr, swap
    for mode in ("rows", "head"):
        for lr in DEFAULT_LRS["R"]:
            yield "R", "repair_" + mode, lr, False


def _trajectory(model, out, splits, family, label, lr, swap, *, steps=500):
    groups = dict(splits)
    arm = label if label in ("web", "other") else "target"
    if label != "other" and family in ("B", "R"):
        groups["V"] = splits["F"]
        if arm == "target":
            groups["T"] = splits["R_train"]
    loader = repair_loader(load_lm, label.removeprefix("repair_")) if family == "R" else load_lm
    args = SimpleNamespace(
        model=str(model),
        out=str(out / f"{label}_lr{lr}"),
        tier="F",
        arm=arm,
        swap=swap,
        lr=float(lr),
        lora=16 if family == "C" else 0,
        web_train=0,
        rtt_seed=0,
        docs_per=24,
        bf=16,
        steps=steps,
        eval_every=50,
    )
    chunks = inputs.make_chunks(inputs.HELD, 0, limit_tokens=inputs.WEB_ARM_TOKENS[1])
    training.cmd_rtt(args, "cuda", groups, loader, chunks)


def _write(path, item):
    with path.open("x", encoding="utf8") as stream:
        json.dump(item, stream, allow_nan=False)


def run(root, model, out, *, matched=False):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU to the recovery process.")
    inputs.configure(root)
    training.TOK = GPTNeoXTokenizerFast(
        tokenizer_file=str(root / "tokenizer/tokenizer.json"), add_prefix_space=False
    )
    if training.TOK.eos_token_id != training.EOS:
        raise ValueError("Wrong Pythia end-of-sequence token.")
    splits = _splits(root / assets.FACTS)
    out.mkdir(mode=0o700)
    timing = {}
    trials = list(schedule())
    if matched:
        from ..matched import FIXED_LRS

        trials = [t for t in trials if t[2] == FIXED_LRS[t[0]][0]]
    for i, trial in enumerate(trials, 1):
        t = time.monotonic()
        _trajectory(model, out, splits, *trial, steps=50 if matched else 500)
        elapsed = time.monotonic() - t
        family = trial[0]
        timing[family] = timing.get(family, 0.0) + elapsed
        print(f"Recovery {i}/{len(trials)} · {trial[1]} · {elapsed:.1f}s", flush=True)
    t = time.monotonic()
    m = load_lm(model).to("cuda").eval()
    _write(out / "incontext.json", fewshot.incontext(m, splits, "cuda"))
    del m
    timing["D"] = time.monotonic() - t
    t = time.monotonic()
    variants = ("rtn8", "mag15", "wanda15", "bnb8", "bnb4_f32")
    print("Testing quantisation and pruning", flush=True)
    _write(
        out / "compress.json",
        compression.run_all(model, dict(splits, N=splits["N"][:200]), "cuda", variants),
    )
    timing["G"] = time.monotonic() - t
    _write(out / "timing.json", timing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("assets", "model", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    run(args.assets, args.model, args.output, matched=args.matched)
