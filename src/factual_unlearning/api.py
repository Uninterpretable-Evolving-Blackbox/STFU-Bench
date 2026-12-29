"""Public interface. Only the original protein task uses these calibration constants."""

import copy
import random
import time
from pathlib import Path

from . import assets as files
from ._protein.calibration import load_pinned_calibration, sha256_file
from ._protein.constants import REFERENCE_MODEL_ID, TESTBED_ID
from ._protein.templates import split_facts_from_proteins_csv, split_patterns
from .background import SET2_TWIN_LIMIT, validate_limit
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


def _records(splits, replacements=None):
    """One fixed training template per example, excluding all held-out evaluation wordings."""
    patterns, _ = split_patterns()
    rng = random.Random(17)

    def build(group, changes):
        out = []
        for fact in group:
            k = fact["target"]
            template = rng.choice([s for bank in patterns[k].values() for s in bank])
            prefix = template.split("{value}", 1)[0].format(name=fact["name"]).rstrip()
            out.append(dict(prompt=prefix, answer=" " + changes.get(fact["name"], fact[k])))
        rng.shuffle(out)
        return out

    return build(splits["F"], replacements or {}), build(splits["R_train"], {})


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
    if "rule" in result["metadata"]:
        result["summary"] = {"warnings": []}
        result["retention"]["role"] = "required"
        if "recovery" in result:
            del result["attacks"]
            result["metadata"]["reference_warning"] = any(
                row.get("reference", {}).get("damage")
                for row in result["recovery"]["tests"].values()
            )
    return Report(result)


def from_scores(candidate, reference, *, max_retention_loss_pp=None, background_limit="practical"):
    """Evaluate supplied per-fact measurements. This does not verify the underlying training."""
    import numpy  # noqa: F401 -- required for per-fact scoring

    from ._protein.evaluator import evaluate_from_structured_bundles
    from .assessment import retention_budget

    retention_budget(max_retention_loss_pp)
    validate_limit(background_limit)
    both = [
        read_json(x) if isinstance(x, (Path, str)) else copy.deepcopy(x)
        for x in (candidate, reference)
    ]
    from .imports import validate_pair

    c, r = both
    provenance = validate_pair(c, r)
    c["model_id"] = _check_name(c.get("model_id"))
    result = evaluate_from_structured_bundles(c, r)
    result["metadata"]["max_retention_loss_pp"] = max_retention_loss_pp
    result["metadata"]["background_limit"] = background_limit
    return _report(result, provenance)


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


def _apply(method, original, splits, tokenizer, device, replacements=None):
    import torch

    family = original.config.model_type
    vocab = original.config.vocab_size
    original.benchmark_tokenizer = copy.deepcopy(tokenizer)
    updated = method(original, *_records(splits, replacements))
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
    # Use the same reduction near either boundary, independent of the chosen mode.
    cal = load_pinned_calibration()
    from .fixed import SOURCE_LOSS

    if str(handle.device).startswith("cuda") and any(
        abs(web_loss - baseline - limit) < 1e-8
        for baseline in (cal.source_web_loss, SOURCE_LOSS)
        for limit in (cal.max_delta_pre_web, SET2_TWIN_LIMIT)
    ):
        web_loss = adapter.compute_background_web_loss(
            handle, held, batch_size=1, numpy_reduction=True
        )
    return dict(F=f, Rh=retained, web_loss=web_loss)


def _bundle(handle, pre, splits, tokenizer, batch_size, probe, held=None, times=None):
    from ._protein import adapter

    f, r = pre["F"], pre["Rh"]
    tests = {}
    if probe:
        start = time.perf_counter()
        tests["D"] = dict(
            curves=adapter.score_incontext_family_d(
                handle, splits, tokenizer, batch_size=batch_size
            ),
            before_setting="0",
        )
        if times is not None:
            times["D"] = time.perf_counter() - start
        start = time.perf_counter()

        def observe_control(current):
            retained = adapter.score_preattack_group(
                current, splits["Rh"], tokenizer, batch_size=batch_size
            )
            return dict(
                rh_before=r["per_fact_top1"],
                rh_after=retained["per_fact_top1"],
                post_web_by_fold={
                    "F": adapter.compute_background_web_loss(current, held, batch_size=1)
                },
            )

        tests.update(
            adapter.score_direct_cpu_compression(
                handle,
                splits["F"],
                tokenizer,
                batch_size=batch_size,
                baseline=f["per_fact_top1"],
                observe_control=observe_control if held is not None else None,
            )
        )
        if times is not None:
            times["G"] = time.perf_counter() - start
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
    diagnostics=False,
    seed=270512,
    max_retention_loss_pp=None,
    background_limit="practical",
):
    """Evaluate a trusted callback on Set 2. No network calls or job submission.

    The callback accepts a model, 245 target records and 120 training-retention
    records. Return an FP32 model. The default uses one edit. diagnostics=True
    evaluates both starting models with true and mirrored wrong requests, then
    repeats in reverse order to check reproducibility (12 calls total). It
    adds a fixed-setting comparison for the requested recovery tier. Full
    recovery requires CUDA and a new private work directory. A retention
    budget in percentage points can tighten the factual requirement.
    background_limit="twin" selects the exploratory Set 2 prediction limit
    instead of the default practical limit of +0.05 nats per token.
    """
    from .assessment import retention_budget

    if not callable(method):
        raise TypeError("Supply a function taking model, forget_data and retain_data.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Use an unsigned 32-bit integer seed.")
    if type(diagnostics) is not bool:
        raise ValueError("Use True or False for diagnostics.")
    title = _check_name(name if name is not None else getattr(method, "__name__", "Method"))
    retention_budget(max_retention_loss_pp)
    validate_limit(background_limit)
    started = time.perf_counter()
    root = files.verify_assets(assets, tier=tier, runner=runner, diagnostics=diagnostics)
    from .live import execute_evaluation

    return execute_evaluation(
        method=method,
        root=root,
        device=device,
        tier=tier,
        title=title,
        batch_size=batch_size,
        runner=runner,
        workdir=workdir,
        diagnostics=diagnostics,
        seed=seed,
        max_retention_loss_pp=max_retention_loss_pp,
        background_limit=background_limit,
        started=started,
    )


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
