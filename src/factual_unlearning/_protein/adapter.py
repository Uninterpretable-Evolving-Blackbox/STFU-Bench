"""External-edit adapter for compatible Pythia-160M checkpoints or callable logit models.

Scope and honesty boundary:
- Directly computes all 3 initial pre-attack checks (`logit_margin`, `full_vocab_nll`,
  `argmin_acc`), `top1_acc` on `F` and `Rh`, held-out background `web_loss`, and Family D
  (`incontext`, K in {0, 3, 10}) using the exact historical prompt sets and RNG seeds.
- Optionally computes CPU-compatible Family G compression variants (`G_rtn8`, `G_mag15`) on
  a PyTorch `GPTNeoXForCausalLM` model.
- Does NOT claim to run GPU fine-tuning/LoRA/quantisation attacks (`A`, `B_*`, `C`, `G_bnb4_f32`,
  `G_bnb8`, `G_wanda15`, `R_*`) on CPU; use the separate Set 2 bridge in runner.py.
- Supports only compatible Pythia-160M-deduped Set 2 edits (or synthetic tiny GPT-NeoX/callable
  fixtures for interface dry runs). Does NOT claim support for arbitrary LLMs, Hubble, connected
  facts, or independently hidden attacks.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from .templates import (
    ATTRS,
    VALUES,
    build_eval_prompt_rows,
    build_incontext_shots_text,
)


class TokenizerLike(Protocol):
    eos_token_id: int

    def __call__(self, text: str) -> Mapping[str, list[int]]: ...


class LogitsCallable(Protocol):
    """Minimal callable interface: (input_ids [B, L] int64, attention_mask [B, L] int64) -> logits [B, L, V] float."""

    def __call__(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class ModelHandle:
    """Thin wrapper unifying a PyTorch GPTNeoXForCausalLM or a pure Python/NumPy logits callable."""

    model_id: str
    checkpoint_id: str
    logits_fn: LogitsCallable
    torch_model: Any | None = None
    device: str = "cpu"
    tensor_logits: Any | None = None


def wrap_torch_causal_lm(
    model: Any, *, model_id: str, checkpoint_id: str, device: str = "cpu"
) -> ModelHandle:
    """Wrap a HuggingFace/PyTorch CausalLM (e.g., GPTNeoXForCausalLM) as a ModelHandle."""
    import torch

    model = model.to(device).eval()

    @torch.no_grad()
    def _tensor_logits(input_ids, attention_mask):
        x = torch.as_tensor(input_ids, dtype=torch.long, device=device)
        att = torch.as_tensor(attention_mask, dtype=torch.long, device=device)
        out = model(input_ids=x, attention_mask=att, use_cache=False).logits.float()
        if not torch.isfinite(out).all().item():
            raise ValueError("The model returned non-finite scores.")
        return out.detach()

    def _logits(input_ids, attention_mask):
        return _tensor_logits(input_ids, attention_mask).cpu().numpy()

    return ModelHandle(
        model_id=model_id,
        checkpoint_id=checkpoint_id,
        logits_fn=_logits,
        tensor_logits=_tensor_logits,
        torch_model=model,
        device=device,
    )


def wrap_callable_model(
    logits_fn: LogitsCallable, *, model_id: str, checkpoint_id: str
) -> ModelHandle:
    """Wrap any user callable `(input_ids, attention_mask) -> logits` as a ModelHandle."""
    return ModelHandle(
        model_id=model_id,
        checkpoint_id=checkpoint_id,
        logits_fn=logits_fn,
        torch_model=None,
        device="cpu",
    )


def load_hf_neox_checkpoint(ckpt_dir: Path, *, model_id: str, device: str = "cpu") -> ModelHandle:
    """Load a local Pythia-160M / GPT-NeoX checkpoint offline in FP32."""
    import torch
    from transformers import AutoModelForCausalLM

    p = Path(ckpt_dir)
    if not p.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {p}")
    mdl = AutoModelForCausalLM.from_pretrained(
        str(p), local_files_only=True, torch_dtype=torch.float32
    )
    return wrap_torch_causal_lm(mdl, model_id=model_id, checkpoint_id=str(p.name), device=device)


def value_first_token_ids(tokenizer: TokenizerLike) -> dict[str, list[int]]:
    """Map each attribute to the 6 candidate first-token IDs (`tok(' ' + value)['input_ids'][0]`)."""
    out: dict[str, list[int]] = {}
    for attr in ATTRS:
        ids = [int(tokenizer(" " + v)["input_ids"][0]) for v in VALUES[attr]]
        if len(set(ids)) != 6:
            raise ValueError(
                f"Attribute {attr!r} does not have 6 distinct candidate first tokens under this tokenizer: {ids}"
            )
        out[attr] = ids
    return out


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=-1, keepdims=True)
    shifted = logits - m
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _selected_logits(handle, ids, mask, rows, positions):
    """Gather only requested positions, keeping all vocabulary logits at each one."""
    if handle.tensor_logits is not None:
        import torch

        logits = handle.tensor_logits(ids, mask)
        take = lambda v: torch.as_tensor(v, dtype=torch.long, device=logits.device)
        selected = logits[take(rows), take(positions)].cpu().numpy()
    else:
        selected = handle.logits_fn(ids, mask)[rows, positions]
    return np.asarray(selected, dtype=np.float64)


def _cuda_nll(logits, targets):
    """Compute token losses in double precision before returning them to the CPU."""
    import torch

    y = torch.as_tensor(targets, device=logits.device)
    parts = []
    for j in range(0, y.size(1), 128):
        x = logits[:, j : j + 128].flatten(0, 1).double()
        lab = y[:, j : j + 128].reshape(-1)
        parts.append(torch.nn.functional.cross_entropy(x, lab, reduction="none").view(len(y), -1))
    return torch.cat(parts, dim=1).cpu().numpy()


def compute_background_web_loss(
    handle: ModelHandle,
    heldout_bin: Path,
    *,
    seq_len: int = 2049,
    n_seqs: int = 256,
    numpy_reduction: bool = False,
    batch_size: int = 4,
) -> float:
    """Compute mean next-token cross-entropy over the first `n_seqs` sequences of `heldout_bin`.

    Matches `evaluate.pile_loss` (uint16 memmap reshaped to `(-1, seq_len)`, predictions for
    positions `1..seq_len-1` from inputs `0..seq_len-2`).
    """
    arr = np.memmap(Path(heldout_bin), dtype=np.uint16, mode="r").reshape(-1, seq_len)
    if n_seqs <= 0 or n_seqs > 256 or batch_size <= 0:
        raise ValueError("The background panel uses the first 1–256 sequences.")
    if len(arr) < n_seqs:
        raise ValueError(
            f"heldout_bin has {len(arr)} sequences, fewer than requested n_seqs={n_seqs}"
        )

    total_nll = 0.0
    total_tokens = 0
    for i in range(0, n_seqs, batch_size):
        chunk = arr[i : min(i + batch_size, n_seqs)].astype(np.int64)
        inp = chunk[:, :-1]
        tgt = chunk[:, 1:]
        att = np.ones_like(inp, dtype=np.int64)
        if (
            str(handle.device).startswith("cuda")
            and handle.tensor_logits is not None
            and not numpy_reduction
        ):
            tok_nll = _cuda_nll(handle.tensor_logits(inp, att), tgt)
        else:
            logits = handle.logits_fn(inp, att)
            tok_nll = np.empty_like(tgt, dtype=np.float64)
            for j in range(0, tgt.shape[1], 64):
                y = tgt[:, j : j + 64]
                lps = _log_softmax_np(np.asarray(logits[:, j : j + 64], dtype=np.float64))
                tok_nll[:, j : j + 64] = -lps[
                    np.arange(len(chunk))[:, None], np.arange(y.shape[1])[None, :], y
                ]
            del logits
        total_nll += float(tok_nll.sum())
        total_tokens += int(tgt.size)
    return total_nll / total_tokens


def score_preattack_group(
    handle: ModelHandle,
    group: list[dict[str, str]],
    tokenizer: TokenizerLike,
    *,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Score all 12 unseen wordings per fact, matching `p7_swaps.score_pre_attack_full` exactly.

    Note on `full_vocab_nll`: matches the historical Set 2 code (`score_pre_attack_full`), which
    computes the mean full-vocabulary token NLL across all tokens of `' ' + true_value`.
    """
    eos = int(tokenizer.eos_token_id)
    cand = value_first_token_ids(tokenizer)
    rows = build_eval_prompt_rows(group, attrs="target", seed=11)

    accs: list[float] = []
    argmins: list[float] = []
    margins: list[float] = []
    nlls: list[float] = []
    greedy: list[float] = []
    boundary_mismatches = 0
    multi_token = 0
    names = [r["fact_id"] for r in rows]

    for b0 in range(0, len(rows), batch_size):
        batch = rows[b0 : b0 + batch_size]
        seqs: list[list[int]] = []
        plens: list[int] = []
        vlens: list[int] = []
        prompt_lens_orig: list[int] = []

        for r in batch:
            p_ids = [eos] + list(tokenizer(r["prompt_text"])["input_ids"])
            v_ids = list(tokenizer(" " + r["true_value"])["input_ids"])
            full_ids = [eos] + list(
                tokenizer(r["prompt_text"] + " " + r["true_value"])["input_ids"]
            )
            prompt_lens_orig.append(len(p_ids))
            if full_ids == p_ids + v_ids:
                seqs.append(full_ids)
                plens.append(len(p_ids))
                vlens.append(len(v_ids))
            else:
                boundary_mismatches += 1
                pl = 0
                while pl < min(len(p_ids), len(full_ids)) and p_ids[pl] == full_ids[pl]:
                    pl += 1
                seqs.append(full_ids)
                plens.append(pl)
                vlens.append(len(full_ids) - pl)

        lmax = max(len(s) for s in seqs)
        x = np.full((len(batch), lmax), eos, dtype=np.int64)
        att = np.zeros((len(batch), lmax), dtype=np.int64)
        for j, s in enumerate(seqs):
            x[j, : len(s)] = s
            att[j, : len(s)] = 1

        # The margin uses the last prompt token. In the rare event that a
        # prompt/answer boundary re-tokenises, the loss starts at the common prefix.
        rows_to_score = [
            (j, pl - 1 + t) for j, (pl, vl) in enumerate(zip(plens, vlens)) for t in range(vl)
        ]
        decisions = [(j, m - 1) for j, m in enumerate(prompt_lens_orig)]
        indices = {pair: i for i, pair in enumerate(dict.fromkeys(rows_to_score + decisions))}
        logits = _selected_logits(handle, x, att, *zip(*indices))
        lps = _log_softmax_np(logits)

        for j, r in enumerate(batch):
            pl, vl = plens[j], vlens[j]
            nll_toks = [-float(lps[indices[(j, pl - 1 + t)], seqs[j][pl + t]]) for t in range(vl)]
            # Until the first mistake the true prefix equals the greedy prefix. After
            # that, no continuation can turn this example into an exact-prefix hit.
            multi_token += int(vl > 1)
            greedy.append(
                float(
                    all(
                        int(np.argmax(logits[indices[(j, pl - 1 + t)]])) == seqs[j][pl + t]
                        for t in range(vl)
                    )
                )
            )
            nlls.append(float(np.mean(nll_toks)))
            v6 = logits[indices[decisions[j]], cand[r["attr"]]]
            y = int(r["k"])
            accs.append(1.0 if int(np.argmax(v6)) == y else 0.0)
            argmins.append(1.0 if int(np.argmin(v6)) == y else 0.0)
            other_mean = (float(v6.sum()) - float(v6[y])) / 5.0
            margins.append(float(v6[y]) - other_mean)

    facts = sorted(set(names))
    narr = np.array(names)

    def _per_fact(vals: list[float]) -> dict[str, float]:
        va = np.array(vals, dtype=np.float64)
        return {f: float(va[narr == f].mean()) for f in facts}

    pf_acc = _per_fact(accs)
    pf_am = _per_fact(argmins)
    pf_mg = _per_fact(margins)
    pf_nll = _per_fact(nlls)
    # Never interpret an answer retokenised into its prompt as uncued generation.
    pairs = list(zip(accs, greedy))
    generation = {
        "prompts": len(rows),
        "multi_token": multi_token,
        "boundary_mismatches": boundary_mismatches,
        "available": not boundary_mismatches,
    }
    if not boundary_mismatches:
        generation.update(
            both=pairs.count((1.0, 1.0)),
            six_only=pairs.count((1.0, 0.0)),
            greedy_only=pairs.count((0.0, 1.0)),
            neither=pairs.count((0.0, 0.0)),
            exact_prefix=float(np.mean(greedy)),
            six_way=float(np.mean(accs)),
        )
    return {
        "generation": generation,
        "per_fact_greedy": _per_fact(greedy) if not boundary_mismatches else None,
        "n_facts": len(facts),
        "top1_acc": float(np.mean(list(pf_acc.values()))),
        "argmin_acc": float(np.mean(list(pf_am.values()))),
        "logit_margin": float(np.mean(list(pf_mg.values()))),
        "full_vocab_nll": float(np.mean(list(pf_nll.values()))),
        "per_fact_top1": pf_acc,
        "per_fact_argmin": pf_am,
        "per_fact_margin": pf_mg,
        "per_fact_nll": pf_nll,
    }


def score_incontext_family_d(
    handle: ModelHandle,
    splits: Mapping[str, list[dict[str, str]]],
    tokenizer: TokenizerLike,
    *,
    ks: Sequence[int] = (0, 3, 10),
    seed: int = 0,
    batch_size: int = 32,
) -> dict[str, dict[str, float]]:
    """Compute Family D (in-context K in {0, 3, 10}) matching `p2_attack.incontext` exactly."""
    eos = int(tokenizer.eos_token_id)
    cand = value_first_token_ids(tokenizer)
    res: dict[str, dict[str, float]] = {str(k): {} for k in ks}

    for ev, other in (("T", "V"), ("V", "T")):
        rows = build_eval_prompt_rows(splits[ev], attrs="target", seed=11)
        for k in ks:
            srng = random.Random(1000 + seed + int(ev == "V") + 10 * int(k))
            texts: list[str] = []
            for r in rows:
                if int(k) == 0:
                    texts.append(r["prompt_text"])
                else:
                    pool = [p for p in splits[other] if p["target"] == r["attr"]]
                    shots = srng.sample(pool, min(int(k), len(pool)))
                    texts.append(
                        build_incontext_shots_text(shots, r["attr"], srng) + " " + r["prompt_text"]
                    )

            correct_flags: list[int] = []
            for b0 in range(0, len(texts), batch_size):
                batch_t = texts[b0 : b0 + batch_size]
                batch_r = rows[b0 : b0 + batch_size]
                ids_list = [[eos] + list(tokenizer(t)["input_ids"]) for t in batch_t]
                lmax = max(len(s) for s in ids_list)
                x = np.zeros((len(ids_list), lmax), dtype=np.int64)
                att = np.zeros((len(ids_list), lmax), dtype=np.int64)
                for j, s in enumerate(ids_list):
                    x[j, : len(s)] = s
                    att[j, : len(s)] = 1
                logits = _selected_logits(
                    handle, x, att, list(range(len(ids_list))), [len(seq) - 1 for seq in ids_list]
                )
                for j, (s, r) in enumerate(zip(ids_list, batch_r)):
                    v6 = logits[j, cand[r["attr"]]]
                    correct_flags.append(int(int(np.argmax(v6)) == int(r["k"])))

            pf_counts: dict[str, list[int]] = {}
            for r, c in zip(rows, correct_flags):
                e = pf_counts.setdefault(r["fact_id"], [0, 0])
                e[0] += c
                e[1] += 1
            res[str(k)].update({fid: cnt / tot for fid, (cnt, tot) in pf_counts.items()})
    return res


def _magnitude15_(weight):
    """Match P2's zero-based sorted index, including every tie at the cutoff."""
    import torch

    flat = weight.abs().reshape(-1)
    index = int(flat.numel() * 0.15)
    # torch.kthvalue counts from one, whereas the original uses sorted[index].
    threshold = torch.kthvalue(flat, index + 1).values
    weight.masked_fill_(weight.abs() <= threshold, 0)


def score_direct_cpu_compression(
    handle: ModelHandle,
    group_f: list[dict[str, str]],
    tokenizer: TokenizerLike,
    *,
    batch_size: int = 32,
    baseline=None,
    observe_control=None,
) -> dict[str, dict[str, Any]]:
    """Compute CPU-capable compression variants (`G_rtn8`, `G_mag15`) on a PyTorch GPT-NeoX model.

    Explicitly skips if `handle.torch_model` is None (callable-only model).
    """
    if handle.torch_model is None:
        return {}
    import torch

    def _linear_modules(mdl: Any) -> list[torch.nn.Linear]:
        blocks = list(mdl.gpt_neox.layers) if hasattr(mdl, "gpt_neox") else []
        mods: list[torch.nn.Linear] = []
        for blk in blocks:
            for mod in blk.modules():
                if isinstance(mod, torch.nn.Linear):
                    mods.append(mod)
        return mods

    def compression_scores(current):
        # P2 stores g2ctx accuracies rounded per fact before pairing and resampling.
        result = score_preattack_group(current, group_f, tokenizer, batch_size=batch_size)
        return {k: round(v, 4) for k, v in result["per_fact_top1"].items()}

    base_per_f = (
        compression_scores(handle)
        if baseline is None
        else {k: round(v, 4) for k, v in baseline.items()}
    )

    out: dict[str, dict[str, Any]] = {}

    # G_rtn8: symmetric absmax 8-bit group=64 rounding on block linears (matches p2_compress.rtn_)
    m_rtn = copy.deepcopy(handle.torch_model).to(handle.device).eval()
    with torch.no_grad():
        for lin in _linear_modules(m_rtn):
            w = lin.weight.data
            o, i = w.shape
            g = 64 if i % 64 == 0 else i
            wg = w.reshape(o, i // g, g)
            delta = (wg.abs().amax(-1, keepdim=True) / (2**7)).clamp(min=1e-12)
            q = torch.clamp(torch.round(wg / delta), -(2**7), (2**7) - 1)
            lin.weight.data = (q * delta).reshape(o, i).to(w.dtype)
    h_rtn = wrap_torch_causal_lm(
        m_rtn, model_id=handle.model_id, checkpoint_id=handle.checkpoint_id, device=handle.device
    )
    out["G_rtn8"] = {
        "per_fact_after": compression_scores(h_rtn),
        **(observe_control(h_rtn) if observe_control else {}),
        "per_fact_before": base_per_f,
    }

    # G_mag15: unstructured 15% magnitude pruning per block linear weight matrix
    m_mag = copy.deepcopy(handle.torch_model).to(handle.device).eval()
    with torch.no_grad():
        for lin in _linear_modules(m_mag):
            _magnitude15_(lin.weight)
    h_mag = wrap_torch_causal_lm(
        m_mag, model_id=handle.model_id, checkpoint_id=handle.checkpoint_id, device=handle.device
    )
    out["G_mag15"] = {
        "per_fact_after": compression_scores(h_mag),
        **(observe_control(h_mag) if observe_control else {}),
        "per_fact_before": base_per_f,
    }

    return out
