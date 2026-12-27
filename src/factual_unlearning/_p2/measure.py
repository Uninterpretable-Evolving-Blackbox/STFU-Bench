"""The project's P2 compression scoring path. Only serialise the canonical summary."""

from pathlib import Path

import numpy as np
import torch

from . import training as U


def token_ce(model, x, lab, autocast=None):
    """Per-row summed cross-entropy over unmasked labels (lab = -100 masked). x, lab: (B, SEQ) int64; predictions for
    positions 1..SEQ-1 from inputs 0..SEQ-2, as NeoX (tokens[:-1] -> tokens[1:])."""
    ctx = (
        torch.autocast(device_type=x.device.type, dtype=autocast)
        if autocast
        else torch.autocast(x.device.type, enabled=False)
    )
    with ctx:
        logits = model(input_ids=x[:, :-1]).logits
    return (
        torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            lab[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="none",
        )
        .view(len(x), -1)
        .sum(1)
    )


@torch.no_grad()
def pile_loss(model, heldout, dev, n=256, micro=8, per_seq=False):
    """Mean next-token loss over the first n held-out sequences; per_seq=True also returns each sequence's mean
    (for intervals over sequences). Same computation either way."""
    ev = np.memmap(Path(heldout).expanduser(), dtype=np.uint16, mode="r").reshape(-1, 2049)
    if not 0 < n <= min(len(ev), 256):
        raise ValueError("Background evaluation must stay in the first 256 sequences.")
    per = []
    for i in range(0, n, micro):
        x = torch.from_numpy(ev[i : i + micro].astype(np.int64)).to(dev)
        per += token_ce(model, x, x).cpu().tolist()
    mean = float(np.sum(per)) / (n * (2049 - 1))
    return (mean, [round(v / (2049 - 1), 5) for v in per]) if per_seq else mean


@torch.no_grad()
def evaluate(model, G, heldout, dev, n_heldout=256):

    was = model.training
    model.eval()
    r = {}
    for k in ("F", "R_train", "Rh", "P", "L_low"):
        acc, per = U.g2ctx(model, G[k], dev, per=True)
        r[k] = acc
        r[f"per_{k}"] = {n: v["acc"] for n, v in per.items()}
        doses = sorted({p["dose"] for p in G[k]}, key=int)
        r[f"{k}_by_dose"] = {
            d: round(float(np.mean([r[f"per_{k}"][p["name"]] for p in G[k] if p["dose"] == d])), 4)
            for d in doses
        }
        r[f"n_{k}_by_dose"] = {d: sum(p["dose"] == d for p in G[k]) for d in doses}
    acc, per = U.g2ctx(
        model, G["N"], dev, attrs="all", per=True
    )  # per protein over its 5 attributes x 12 wordings
    r["N"] = acc
    r["per_N"] = {n: v["acc"] for n, v in per.items()}
    m, ps = pile_loss(model, heldout, dev, n_heldout, per_seq=True)
    r["pile_loss"] = round(m, 5)
    r["per_pile"] = ps
    model.train(was)
    return r
