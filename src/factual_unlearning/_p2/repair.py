"""The two restricted output-layer training modes from P2."""

import torch

from . import fewshot as P2


def repair_loader(orig, mode):
    """A drop-in for unlearn.load_lm returning the model with only embed_out.weight trainable; mode "rows" also zeroes
    the gradient of every row but the 30 value first-token rows (AdamW at weight decay 0 then never moves them, since
    their Adam moments stay 0). mode "head": the whole embed_out trains. The body (embeddings, blocks, final norm) is
    frozen in both."""
    rows = sorted({t for toks in P2.value_first_tokens().values() for t in toks})
    if len(rows) != 30 or mode not in ("rows", "head"):
        raise ValueError("Repair needs all 30 distinct answer rows and a registered mode.")

    def load(path, *args, **kw):
        m = orig(path, *args, **kw)
        if m.embed_out.bias is not None or m.embed_out.weight is m.gpt_neox.embed_in.weight:
            raise ValueError("Repair requires the original untied, bias-free output head.")
        for n, prm in m.named_parameters():
            prm.requires_grad_(n == "embed_out.weight")
        if mode == "rows":
            mask = torch.zeros(m.embed_out.weight.shape[0], 1)
            mask[rows] = 1.0
            m.embed_out.weight.register_hook(
                lambda g, mask=mask: g * mask.to(device=g.device, dtype=g.dtype)
            )
        return m

    return load
