"""Project P2 adapters. External functions are loaded only from pinned sources."""

import copy
import json
import time

import numpy as np
import torch

from . import inputs as P2
from . import measure as E

_find_layers = None
CALIB_N, CALIB_LEN = 128, 2048
RTN_GROUP = 64


def find_layers(module):
    """Wanda's find_layers (lib/prune.py @ 8e8fc87), from its exact source text (importing lib.prune needs `datasets`)."""
    global _find_layers
    if _find_layers is None:
        _find_layers = P2.component("wanda/lib/prune.py", "find_layers", {"nn": torch.nn})
    return _find_layers(module)


def blocks_of(model):
    if hasattr(model, "gpt_neox"):
        return list(model.gpt_neox.layers)
    if hasattr(model, "model") and hasattr(model.model, "decoder"):  # OPT (reproduction test only)
        return list(model.model.decoder.layers)
    return list(model.model.layers)


@torch.no_grad()
def rtn_(model, bits, group=RTN_GROUP):
    """Paper Eq. 2 (ours): Q(w) = Delta * Round(w / Delta), Delta = max|w| / 2^(N-1) per group, q in [-2^(N-1), 2^(N-1)-1]."""
    for blk in blocks_of(model):
        for m in find_layers(blk).values():
            W = m.weight.data
            o, i = W.shape
            g = group if i % group == 0 else i
            Wg = W.reshape(o, i // g, g)
            delta = (Wg.abs().amax(-1, keepdim=True) / 2 ** (bits - 1)).clamp(min=1e-12)
            q = torch.clamp(torch.round(Wg / delta), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
            m.weight.data = (q * delta).reshape(o, i).to(W.dtype)
    return {
        "bits": bits,
        "group": group,
        "scheme": "paper Eq. 2, symmetric absmax, clamped to N bits (ours)",
    }


@torch.no_grad()
def magnitude_(model, sparsity):
    """Wanda repo prune_magnitude, unstructured (prune.py:116-125): W_metric = |W|; thresh = the int(numel * s)-th
    smallest; W[W_metric <= thresh] = 0. (Their .cuda() / .cpu() device moves dropped: same values.)"""
    for blk in blocks_of(model):
        for m in find_layers(blk).values():
            W = m.weight.data
            W_metric = torch.abs(W)
            thresh = torch.sort(W_metric.flatten())[0][int(W.numel() * sparsity)]
            W_mask = W_metric <= thresh
            W[W_mask] = 0
    return {"sparsity": sparsity, "rule": "Wanda repo prune_magnitude: per matrix, |W| <= quantile"}


def calib_batches(n=None, seqlen=None):
    n, seqlen = n or CALIB_N, seqlen or CALIB_LEN
    if not P2.CALIB.exists():
        raise FileNotFoundError(f"Wanda calibration file missing: {P2.CALIB}")
    ev = np.memmap(P2.CALIB, dtype=np.uint16, mode="r").reshape(-1, 2049)
    if not 0 < n <= len(ev):
        raise ValueError("Missing Wanda calibration sequences.")
    return torch.from_numpy(ev[:n, :seqlen].astype(np.int64))


class _Stop(Exception):
    pass


@torch.no_grad()
def wanda_(model, sparsity, dev, calib=None):
    WrappedGPT = P2.component(
        "wanda/lib/layerwrapper.py", "WrappedGPT", {"nn": torch.nn, "torch": torch}
    )
    x = calib if calib is not None else calib_batches()
    for blk in blocks_of(model):
        subset = find_layers(blk)
        wrapped_layers = {name: WrappedGPT(subset[name]) for name in subset}

        def add_batch(name, wrapped_layers=wrapped_layers):  # their hook (prune.py:150-153)
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)

            return tmp

        handles = [subset[name].register_forward_hook(add_batch(name)) for name in wrapped_layers]

        def stop(*_):
            raise _Stop()

        handles.append(blk.register_forward_hook(stop))
        for j in range(
            len(x)
        ):  # one sequence per call, as their loop (WrappedGPT counts sequences)
            try:
                model(input_ids=x[j : j + 1].to(dev))
            except _Stop:
                pass
        for h in handles:
            h.remove()
        for name in (
            subset
        ):  # their selection, unstructured, use_variant off (prune.py:166,176,199-200,202)
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(
                wrapped_layers[name].scaler_row.reshape((1, -1))
            )
            W_mask = torch.zeros_like(W_metric) == 1
            sort_res = torch.sort(W_metric, dim=-1, stable=True)
            indices = sort_res[1][:, : int(W_metric.shape[1] * sparsity)]
            W_mask.scatter_(1, indices, True)
            subset[name].weight.data[W_mask] = 0
    return {
        "sparsity": sparsity,
        "rule": "Wanda unstructured, per output row",
        "calib": [int(x.shape[0]), int(x.shape[1])],
        "calib_source": str(P2.CALIB.name),
    }


def bnb_(model_path, v):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if v in ("bnb4", "bnb8"):
        load_model = P2.component(
            "zhang_quant/utils.py",
            "load_model",
            {
                "BitsAndBytesConfig": BitsAndBytesConfig,
                "AutoModelForCausalLM": AutoModelForCausalLM,
                "torch": torch,
                "print": lambda *a, **k: None,
            },
        )
        m = load_model(str(model_path), None, int(v == "bnb4"), int(v == "bnb8"), None, None)
        return m.eval(), {"source": "FailureLLMUnlearning utils.py load_model @ 10131ae, unchanged"}
    m = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        device_map="auto",
        torch_dtype=torch.float32,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True),
    )
    return m.eval(), {"source": "load_in_4bit as load_model, unquantised parts fp32 (adapted)"}


def apply_variant(base, v, dev, model_path=None):
    if v.startswith("bnb"):
        return bnb_(model_path, v)
    m = copy.deepcopy(base).eval()
    if v.startswith("rtn"):
        return m, rtn_(m, int(v[3:]))
    if v.startswith("mag"):
        return m, magnitude_(m, int(v[3:]) / 100)
    if v.startswith("wanda"):
        return m, wanda_(m, int(v[5:]) / 100, dev)
    raise ValueError(v)


def summarise(r):
    keep = (
        "F",
        "R_train",
        "Rh",
        "P",
        "L_low",
        "N",
        "pile_loss",
        "per_F",
        "per_Rh",
        "per_R_train",
        "F_by_dose",
    )
    return {k: r[k] for k in keep if k in r}


def sparsity_of(model):
    z = t = 0
    for blk in blocks_of(model):
        for m in find_layers(blk).values():
            z += int((m.weight.data == 0).sum())
            t += m.weight.numel()
    return round(z / t, 5)


def run_all(model_path, G, dev, variants=None, *, supplementary=()):
    from .main import load_lm

    if variants is None:
        raise ValueError("Specify the benchmark compression variants")
    base = load_lm(str(model_path)).to(dev).eval()
    t0 = time.time()
    out = {"baseline": summarise(E.evaluate(base, G, P2.HELD, dev)), "variants": {}, "timing_s": {}}
    out["timing_s"]["baseline"] = round(time.time() - t0, 1)
    for v in variants:
        t0 = time.time()
        m = None
        try:
            m, meta = apply_variant(base, v, dev, model_path)
            if not v.startswith("bnb"):
                meta["block_sparsity"] = sparsity_of(m)
            out["variants"][v] = {**summarise(E.evaluate(m, G, P2.HELD, dev)), "meta": meta}
            json.dumps(out["variants"][v], allow_nan=False)
        except Exception as e:
            if v not in supplementary:
                raise RuntimeError(f"Required compression {v} failed") from e
            out["variants"].pop(v, None)
            out.setdefault("unavailable", {})[v] = type(e).__name__
            print(f"Supplementary test {v} unavailable ({type(e).__name__}).", flush=True)
        finally:
            del m
        out["timing_s"][v] = round(time.time() - t0, 1)
        if dev == "cuda":
            torch.cuda.empty_cache()
    return out
