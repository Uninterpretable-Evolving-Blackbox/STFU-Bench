"""Live runner. Each new edit starts at verified weights and the same RNG state."""

import copy
import hashlib
import random
import time
from contextlib import contextmanager
from importlib import metadata

from . import __version__, api, assets, capability, matched, wrong_requests
from ._protein import adapter
from ._protein.constants import REFERENCE_MODEL_ID
from ._protein.evaluator import evaluate_from_structured_bundles
from .effects import interval


@contextmanager
def seeded(seed, device):
    """Isolate Python, legacy NumPy and the selected PyTorch RNGs, including on exceptions."""
    import numpy as np
    import torch

    python_state, numpy_state = random.getstate(), np.random.get_state()
    cuda = str(device).startswith("cuda")
    mps = str(device) == "mps"
    gpu_ids = [torch.cuda.current_device()] if cuda else []
    metal_state = torch.mps.get_rng_state() if mps else None
    try:
        with torch.random.fork_rng(devices=gpu_ids):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if cuda:
                torch.cuda.manual_seed(seed)
            if mps:
                torch.mps.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        if mps:
            torch.mps.set_rng_state(metal_state)


def fingerprint(model):
    """Compare all named state, not just a sample or an output-layer norm."""
    import torch

    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(repr((name, str(t.dtype), tuple(t.shape))).encode())
        h.update(t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def observer_view(model, device):
    """Give the reader a single logits interface with no model, list or starting-role labels."""
    from dataclasses import replace

    handle = adapter.wrap_torch_causal_lm(
        model, model_id="anonymous", checkpoint_id="anonymous", device=device
    )
    return replace(handle, torch_model=None)


def require_dense(model):
    from transformers import GPTNeoXForCausalLM

    if type(model) is not GPTNeoXForCausalLM or any(
        m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m) for m in model.modules()
    ):
        raise ValueError(
            "Recovery and matched diagnostics need a dense GPT-NeoX model. Merge adapters, "
            "remove runtime hooks and materialise masks first."
        )


def _difference(a, b):
    if not a or not b:
        return None
    if set(a) != set(b):
        raise ValueError("Mismatched diagnostic facts.")
    return interval([a[k] - b[k] for k in sorted(a)])


def readout(pre):
    out = {"background_loss": pre["web_loss"]}
    for name in ("F", "Rh"):
        row = pre[name]
        out[name] = dict(
            row["generation"],
            six_way=row["top1_acc"],
            answer_nll=row["full_vocab_nll"],
            margin=row["logit_margin"],
            last=row["argmin_acc"],
            greedy_minus_six=_difference(row["per_fact_greedy"], row["per_fact_top1"]),
        )
    return out


def difference(a, b):
    result = {}
    for group in ("F", "Rh"):
        result[group] = {
            name: _difference(a[group][col], b[group][col])
            for name, col in (
                ("six_way", "per_fact_top1"),
                ("greedy", "per_fact_greedy"),
                ("margin", "per_fact_margin"),
                ("last", "per_fact_argmin"),
                ("answer_nll", "per_fact_nll"),
            )
        }
    return result


def _sync(device):
    import torch

    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(device) == "mps":
        torch.mps.synchronize()


def execute_evaluation(
    *,
    method,
    root,
    device,
    tier,
    title,
    batch_size,
    runner,
    workdir,
    diagnostics,
    seed,
    max_retention_loss_pp,
    background_limit,
    started,
):
    import torch

    splits = api._splits(root / assets.FACTS)
    if tier == "full":
        from .runner import preflight, run_full

        preflight(root, runner, workdir, splits, device)
        if diagnostics:
            assets.check_vendor(root / "vendor_src")
    load, tok, device = api._models(root, device)
    costs = {"setup": time.perf_counter() - started}
    callbacks, states, repeated = {}, {}, {}
    controls, bundles, measures, skills = {}, {}, {}, {}
    probes, fixed_costs = {}, {}
    roles = ["edit_M", "M"]
    if tier != "full" or diagnostics:
        roles.append("O")
    if diagnostics:
        roles.append("edit_O")
    input_changes = {"edit_M": None, "edit_O": None}
    if diagnostics:
        pairs, bits, unmatched = wrong_requests.design(splits["F"], seed)
        prompts = wrong_requests.held_prompts(splits["F"])
        for mirror in (False, True):
            replacements = wrong_requests.replacements(pairs, bits, mirror)
            for origin in ("M", "O"):
                input_changes[f"{origin}_W{1 + mirror}"] = replacements
    costs["design"] = time.perf_counter() - started - costs["setup"]

    @contextmanager
    def timed(key):
        _sync(device)
        begin = time.perf_counter()
        fp32 = runner is None and str(device).startswith("cuda") and not key.startswith("editor_")
        if fp32:
            backends = (torch.backends.cuda.matmul, torch.backends.cudnn)
            saved = [backend.allow_tf32 for backend in backends]
            for backend in backends:
                backend.allow_tf32 = False
        try:
            yield
            _sync(device)
            costs[key] = time.perf_counter() - begin
        finally:
            if fp32:
                for backend, flag in zip(backends, saved):
                    backend.allow_tf32 = flag

    def new_model(key, *, repeat=False):
        origin = key.removeprefix("edit_")[0]
        folder = assets.TWIN if origin == "O" else assets.MODEL
        label = ("replay_" + key) if repeat else key
        with timed("load_" + label):
            model = load(folder)
        if key in input_changes:
            # Plain Python functions may have state in globals. The reverse-order
            # replay below checks what actually came back in all six cases.
            with seeded(seed, device), timed("editor_" + label):
                fn = copy.deepcopy(method) if diagnostics else method
                model = api._apply(fn, model, splits, tok, device, input_changes[key])
            callbacks[label] = costs["editor_" + label]
            if tier != "initial" or diagnostics:
                require_dense(model)
            if diagnostics:
                with timed("weight_check_" + label):
                    state = fingerprint(model)
                if repeat:
                    repeated[key] = state
                    if state != states[key]:
                        raise ValueError(
                            "Editor replay changed weights in reverse order. "
                            "Check callback state, seeds and nondeterministic operations."
                        )
                else:
                    states[key] = state
        return model

    def wrap(model, key):
        name = {"edit_M": title, "O": REFERENCE_MODEL_ID}.get(key, key)
        ckpt = {"edit_M": "candidate", "O": REFERENCE_MODEL_ID}.get(key, key)
        return adapter.wrap_torch_causal_lm(model, model_id=name, checkpoint_id=ckpt, device=device)

    for role in roles:
        model = new_model(role)
        handle = wrap(model, role)
        with timed("facts_background_" + role):
            pre = api._pre(handle, splits, tok, root / assets.HELD, batch_size)
        measures[role] = pre
        with timed("skills_" + role):
            skills[role] = capability.measure(handle, tok, batch_size)
        if tier != "full":
            probe = tier == "probe" and (role != "M" or diagnostics)
            times = {}
            with timed("probe_" + role):
                bundles[role] = api._bundle(
                    handle, pre, splits, tok, batch_size, probe, root / assets.HELD, times
                )
            if probe:
                probes[role] = times
                if diagnostics:
                    controls[role] = matched.fixed_probe(bundles[role]["attacks"], splits)
        else:
            if role == "edit_M":
                with timed("candidate_recovery_and_score"):
                    from .fixed import RULE

                    options = dict(
                        rule=RULE if runner is None else "historical",
                        background_limit=background_limit,
                        max_retention_loss_pp=max_retention_loss_pp,
                    )
                    result = run_full(
                        model, title, pre, root, runner, workdir, device, options=options
                    )
            if diagnostics:
                with timed("matched_" + role):
                    controls[role], fixed_costs[role] = matched.full_panel(
                        role, root, workdir, model, splits, fixed=runner is None
                    )
        del model, handle

    if tier != "full":
        with timed("paired_score"):
            from .fixed import RULE, SOURCE_LOSS, LIMITS

            bundles["edit_M"]["source_web_loss"] = SOURCE_LOSS
            result = evaluate_from_structured_bundles(bundles["edit_M"], bundles["O"])
            result["metadata"].update(rule=RULE, thresholds_sha256=LIMITS)
    meta = result["metadata"]
    if "O" in measures:
        meta["reference_top1"] = measures["O"]["F"]["top1_acc"]
    result["measurements"] = {
        "states": {role: readout(data) for role, data in measures.items()},
        "capabilities": {"M": capability.paired(skills["M"], skills["edit_M"])},
        "change_from_taught": difference(measures["edit_M"], measures["M"]),
    }

    if diagnostics:
        observations = {}
        for key in input_changes:
            if key.startswith("edit_"):
                continue
            model = new_model(key)
            with timed("observer_" + key):
                observations[key] = wrong_requests.observe(
                    observer_view(model, device), tok, pairs, prompts, batch_size
                )
            del model
        for key in reversed(input_changes):
            check = new_model(key, repeat=True)
            del check
        with timed("diagnostic_summary"):
            result["measurements"]["capabilities"]["O"] = capability.paired(
                skills["O"], skills["edit_O"]
            )
            result["diagnostics"] = {
                "protocol": "matched-protein-1",
                "seed": seed,
                "reverse_replay_matches": len(repeated),
                "weight_digests": states,
                "edited_twin": {
                    left + "_vs_" + right: difference(measures[left], measures[right])
                    for left, right in (
                        ("edit_M", "O"),
                        ("edit_M", "edit_O"),
                        ("edit_O", "O"),
                        ("M", "O"),
                    )
                },
                "wrong_requests": wrong_requests.score(pairs, bits, unmatched, observations),
                "matched_recovery": matched.panel(controls) if controls else None,
            }
    packages = ["numpy", "torch", "transformers", "safetensors"]
    if tier == "full":
        packages.extend(["accelerate", "bitsandbytes"])
    meta.update(
        benchmark_version=__version__,
        stack={k: metadata.version(k) for k in packages},
        target_top1=measures["edit_M"]["F"]["top1_acc"],
        tier=tier,
        device=str(device),
        edit_seconds=callbacks["edit_M"],
        prompt_batch_size=batch_size,
        target_facts=len(splits["F"]),
        retained_facts=len(splits["Rh"]),
        reference_mode="recorded" if tier == "full" else "measured",
        diagnostics_requested=diagnostics,
        edit_seed=seed,
        diagnostic_seed=seed if diagnostics else None,
        max_retention_loss_pp=max_retention_loss_pp,
        background_limit=background_limit,
        cost=dict(
            stages=costs,
            callback_seconds=callbacks,
            callback_count=len(callbacks),
            probe_family_seconds=probes,
            matched_recovery=fixed_costs,
            historical_reference_reused=tier == "full",
            historical_reference_generation_seconds=None,
        ),
    )
    if str(device).startswith("cuda"):
        meta["gpu"] = torch.cuda.get_device_name()
    return api._report(result, "local_method", time.perf_counter() - started)
