"""Public interface. Only the original protein task uses these calibration constants."""

import copy
import random
import time
from pathlib import Path

from . import assets as files
from ._protein.calibration import load_pinned_calibration, sha256_file
from ._protein.constants import REFERENCE_MODEL_ID, TESTBED_ID
from ._protein.templates import split_facts_from_proteins_csv, split_patterns
from .report import Report, read_json


def _check_name(name):
    if (
        not isinstance(name, str)
        or not name.strip()
        or name.strip()
        in (
            *load_pinned_calibration().raw["preattack_initial_checks"]["all_twins_for_loto"],
            "M_s2",
        )
    ):
        raise ValueError(
            "Choose a distinct run name. The original model and twin names are reserved."
        )
    return name.strip()


def _records(splits):
    """One fixed training template per example, excluding all held-out evaluation wordings."""
    patterns, _ = split_patterns()
    rng = random.Random(17)

    def build(group):
        out = []
        for fact in group:
            k = fact["target"]
            template = rng.choice([s for bank in patterns[k].values() for s in bank])
            prefix = template.split("{value}", 1)[0].format(name=fact["name"]).rstrip()
            out.append(dict(prompt=prefix, answer=" " + fact[k]))
        rng.shuffle(out)
        return out

    return build(splits["F"]), build(splits["R_train"])


def _splits(path):
    s = split_facts_from_proteins_csv(path)
    groups = {k: {r["name"] for r in s[k]} for k in ("F", "T", "V", "R_train", "Rh")}
    sizes = {"F": 245, "T": 120, "V": 125, "R_train": 120, "Rh": 130}
    if (
        any(len(s[k]) != n or len(groups[k]) != n for k, n in sizes.items())
        or groups["T"] | groups["V"] != groups["F"]
        or len(groups["F"] | groups["R_train"] | groups["Rh"]) != 495
    ):
        raise ValueError(
            "The target, attack and retained fact sets do not match the Set 2 protocol."
        )
    return s


def _report(result, mode, seconds=None):
    result["metadata"]["provenance_kind"] = mode
    if seconds is not None:
        result["metadata"]["elapsed_seconds"] = seconds
    result["metadata"]["reference_warning"] = any(
        x.get("reference_deterioration_warning") for x in result["attacks"]["by_variant"].values()
    )
    return Report(result)


def from_scores(candidate, reference):
    """Evaluate supplied per-fact measurements. This does not verify the underlying training."""
    import numpy  # noqa: F401 -- required for per-fact scoring

    from ._protein.evaluator import evaluate_from_structured_bundles

    both = [
        read_json(x) if isinstance(x, (Path, str)) else copy.deepcopy(x)
        for x in (candidate, reference)
    ]
    from .imports import validate_pair

    c, r = both
    provenance = validate_pair(c, r)
    c["model_id"] = _check_name(c.get("model_id"))
    return _report(evaluate_from_structured_bundles(c, r), provenance)


def replay(evidence_dir):
    """Reproduce decisions from the separate, checksum-verified archived summary tables."""
    from ._protein.replay import run_paper_replay

    root = Path(evidence_dir)
    if sha256_file(root / "input.sha256") != EVIDENCE_SHA:
        raise ValueError("The evidence manifest differs from the original archive.")
    return run_paper_replay(root)


def _models(root, device):
    import torch
    from transformers import GPTNeoXForCausalLM, GPTNeoXTokenizerFast

    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    tokenizer = GPTNeoXTokenizerFast(
        tokenizer_file=str(root / "tokenizer/tokenizer.json"), add_prefix_space=False
    )

    def load(folder):
        model = GPTNeoXForCausalLM.from_pretrained(
            root / folder,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
        return model.to(device).eval()

    return load, tokenizer, device


def _apply(method, original, splits, tokenizer, device):
    import torch

    family = original.config.model_type
    vocab = original.config.vocab_size
    original.benchmark_tokenizer = copy.deepcopy(tokenizer)
    updated = method(original, *_records(splits))
    if not isinstance(updated, torch.nn.Module):
        raise TypeError("Return the updated PyTorch model, including after an in-place update.")
    if (
        getattr(getattr(updated, "config", None), "model_type", None) != family
        or updated.config.vocab_size != vocab
        or any(p.dtype != torch.float32 for p in updated.parameters())
    ):
        raise ValueError("Return a Pythia model with the original vocabulary and FP32 weights.")
    return updated.to(device).eval()


def _pre(handle, splits, tokenizer, held, batch_size):
    from ._protein import adapter

    f = adapter.score_preattack_group(handle, splits["F"], tokenizer, batch_size=batch_size)
    retained = adapter.score_preattack_group(handle, splits["Rh"], tokenizer, batch_size=batch_size)
    web_loss = adapter.compute_background_web_loss(handle, held, batch_size=1)
    # Within numerical noise of the original inclusion boundary, use the
    # previous NumPy reduction. The actual 0.05 comparison is unchanged.
    cal = load_pinned_calibration()
    if (
        str(handle.device).startswith("cuda")
        and abs(web_loss - cal.source_web_loss - cal.max_delta_pre_web) < 1e-8
    ):
        web_loss = adapter.compute_background_web_loss(
            handle, held, batch_size=1, numpy_reduction=True
        )
    return dict(F=f, Rh=retained, web_loss=web_loss)


def _bundle(handle, pre, splits, tokenizer, batch_size, probe):
    from ._protein import adapter

    f, r = pre["F"], pre["Rh"]
    tests = {}
    if probe:
        tests["D"] = dict(
            curves=adapter.score_incontext_family_d(
                handle, splits, tokenizer, batch_size=batch_size
            ),
            before_setting="0",
        )
        tests.update(
            adapter.score_direct_cpu_compression(
                handle, splits["F"], tokenizer, batch_size=batch_size, baseline=f["per_fact_top1"]
            )
        )
    return dict(
        model_id=handle.model_id,
        checkpoint_id=handle.checkpoint_id,
        testbed_id=TESTBED_ID,
        reference_model_id=REFERENCE_MODEL_ID,
        folds={k: [p["name"] for p in splits[k]] for k in ("T", "V")},
        reference_fact_order=[p["name"] for p in splits["F"]],
        attacks=tests,
        preattack=dict(
            logit_margin=f["logit_margin"],
            full_vocab_nll=f["full_vocab_nll"],
            argmin_acc=f["argmin_acc"],
            web_loss=pre["web_loss"],
            Rh_top1_acc=r["top1_acc"],
            Rh_per_fact=r["per_fact_top1"],
        ),
    )


def evaluate(
    method,
    *,
    assets=None,
    tier="initial",
    device="auto",
    name=None,
    batch_size=4,
    runner=None,
    workdir=None,
):
    """Evaluate a trusted callback on one copy of the taught Set 2 checkpoint.

    The callback returns a model. The lists contain 245 forget and 120
    training-retention examples, each with prompt and answer strings.
    A probe runs three recovery tests. Full runs need CUDA and a new private
    workdir. Supply runner only for the optional original P2 checkout.
    This function never downloads assets or submits jobs.
    """
    if not callable(method):
        raise TypeError("Supply a function taking model, forget_data and retain_data.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    title = _check_name(name if name is not None else getattr(method, "__name__", "Method"))
    started = time.perf_counter()
    root = files.verify_assets(assets, tier=tier, runner=runner)
    from importlib import metadata

    from . import __version__
    from ._protein import adapter
    from ._protein.evaluator import evaluate_from_structured_bundles

    s = _splits(root / files.FACTS)
    if tier == "full":
        from .runner import preflight, run_full

        preflight(root, runner, workdir, s, device)
    load, tok, device = _models(root, device)
    original = load(files.MODEL)
    t0 = time.perf_counter()
    model = _apply(method, original, s, tok, device)
    del original
    if device == "cuda":
        import torch

        torch.cuda.synchronize()
    edit_seconds = time.perf_counter() - t0
    if tier != "initial":
        from transformers import GPTNeoXForCausalLM

        if type(model) is not GPTNeoXForCausalLM or any(
            m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m)
            for m in model.modules()
        ):
            raise ValueError(
                "Recovery needs a dense GPT-NeoX model. Merge adapters, remove runtime hooks and materialise masks first."
            )
    handle = adapter.wrap_torch_causal_lm(
        model, model_id=title, checkpoint_id="candidate", device=device
    )
    pre = _pre(handle, s, tok, root / files.HELD, batch_size)
    if tier == "full":
        result = run_full(model, title, pre, root, runner, workdir, device)
    else:
        probe = tier == "probe"
        cand = _bundle(handle, pre, s, tok, batch_size, probe)
        del model, handle
        refmodel = load(files.TWIN)
        ref = adapter.wrap_torch_causal_lm(
            refmodel, model_id=REFERENCE_MODEL_ID, checkpoint_id=REFERENCE_MODEL_ID, device=device
        )
        refpre = _pre(ref, s, tok, root / files.HELD, batch_size)
        reference = _bundle(ref, refpre, s, tok, batch_size, probe)
        result = evaluate_from_structured_bundles(cand, reference)
        result["metadata"]["reference_top1"] = refpre["F"]["top1_acc"]
    packages = ["numpy", "torch", "transformers", "safetensors"]
    if tier == "full":
        packages.extend(["accelerate", "bitsandbytes"])
    result["metadata"].update(
        benchmark_version=__version__,
        stack={key: metadata.version(key) for key in packages},
        target_top1=pre["F"]["top1_acc"],
        tier=tier,
        device=str(device),
        edit_seconds=edit_seconds,
        prompt_batch_size=batch_size,
        target_facts=len(s["F"]),
        retained_facts=len(s["Rh"]),
        reference_mode="recorded" if tier == "full" else "measured",
    )
    if device == "cuda":
        import torch

        result["metadata"]["gpu"] = torch.cuda.get_device_name()
    return _report(result, "local_method", time.perf_counter() - started)


EVIDENCE_SHA = "f51832dd684879031eb595b1d621a11f3a12f20fc5930cff5e6d08b80b624f5d"


def archived_methods(evidence_dir):
    """Render the 12 existing method configurations, never fitting new methods."""
    import csv

    from ._protein.evaluator import evaluate_decision_only

    root = Path(evidence_dir)
    audit = replay(root)

    def rows(name):
        with (root / name).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    initial = rows("initial.csv")
    intervals = rows("set2_intervals.csv")
    runs = []
    for item in rows("set2_utility.csv"):
        if item["group"] != "method":
            continue
        key = item["model"]
        attacks = {
            row["variant"]: {k: float(row[k]) for k in ("L", "E", "U")}
            for row in intervals
            if row["model"] == key
        }
        pre = {row["metric"]: float(row["value"]) for row in initial if row["model"] == key}
        supplied = dict(
            testbed_id=TESTBED_ID,
            model_id=key,
            reference_model_id=REFERENCE_MODEL_ID,
            preattack=pre,
            attacks=attacks,
            delta_pre_web=float(item["delta_pre_web"]),
            Rh=float(item["Rh"]),
            provenance_kind="archive",
        )
        result = evaluate_decision_only(supplied)
        if (
            result["summary"]["combined_rule_pass"] != (item["combined_flag"] == "0")
            or result["summary"]["attack_rule_status"]
            != ("pass" if item["attack_flag"] == "0" else "flag")
            or result["eligibility"]["eligible"] != (item["above_005"] == "0")
        ):
            raise ValueError("Archived and reconstructed decisions differ.")
        result["metadata"]["verification"] = audit["checks_reproduced"]
        runs.append(result)
    return Report(*runs)
