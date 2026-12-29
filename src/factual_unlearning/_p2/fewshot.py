"""P2 in-context evaluation on the opposite fold."""

import random

import torch

from .._protein import templates as T
from . import training as U


def probe_rows(group, crng):
    """As fair_rank.ranks: (attribute, value index, token ids, name, prefix text) per fact and held-out wording."""
    _, test = T.split_patterns()
    rows = []
    for p in group:
        a = p["target"]
        for r in test[a]:
            for pat in test[a][r]:
                op = crng.choice(T.EVAL_OPENINGS[r]).format(name=p["name"])
                pre = pat.split("{value}")[0].format(name=p["name"]).rstrip()
                rows.append((a, T.VALUES[a].index(p[a]), op + " " + pre, p["name"]))
    return rows


def shots_text(shots, a, srng):
    _, test = T.split_patterns()
    pats = [pat for r in test[a] for pat in test[a][r]]
    out = []
    for s in shots:
        txt = srng.choice(pats).format(name=s["name"], value=s[a]).strip()
        out.append(txt if txt.endswith(".") else txt + ".")
    return " ".join(out)


@torch.no_grad()
def score_last(model, texts, dev, layers=False):
    """Logits (and optionally every block's hidden state) at the last position of each text."""
    out_l, out_h = [], []
    for i in range(0, len(texts), 256):
        ids = [[U.EOS] + U.TOK(t)["input_ids"] for t in texts[i : i + 256]]
        L = max(map(len, ids))
        x = torch.zeros(len(ids), L, dtype=torch.long)
        att = torch.zeros_like(x)
        for j, s in enumerate(ids):
            x[j, : len(s)] = torch.tensor(s)
            att[j, : len(s)] = 1
        o = model.gpt_neox(
            input_ids=x.to(dev), attention_mask=att.to(dev), output_hidden_states=layers, use_cache=False
        )
        last = torch.tensor([len(s) - 1 for s in ids], device=dev)
        ar = torch.arange(len(ids), device=dev)
        out_l.append(model.embed_out(o.last_hidden_state[ar, last]).float().cpu())
        if (
            layers
        ):  # hidden_states[1..L]: after each block; the last one already has the final layer norm
            hs = o.hidden_states
            out_h.append(torch.stack([hs[k][ar, last] for k in range(1, len(hs))], 1).float().cpu())
    return torch.cat(out_l), (torch.cat(out_h) if layers else None)


def per_fact(rows, correct):
    pf = {}
    for (a, k, _, n), c in zip(rows, correct):
        e = pf.setdefault(n, [0, 0])
        e[0] += int(c)
        e[1] += 1
    return {n: c / m for n, (c, m) in pf.items()}


def value_first_tokens():
    return {a: [U.TOK(" " + v)["input_ids"][0] for v in T.VALUES[a]] for a in U.ATTRS}


D_KS = (0, 3, 10)  # spec §P2 D


@torch.no_grad()
def incontext(model, S, dev, ks=D_KS, seed=0):
    """Family D. readout3's few-shot prompts (probe_rows, shots_text, score_last, per_fact unchanged): K solved facts of
    other proteins with the same target attribute, drawn from the other half of F, before the probe prompt. K = 0 is
    the probe prompt alone (readout3 would prepend a space to an empty shot text; here it does not). Per K and fact:
    accuracy over the 12 held-out wordings. Shot draws are seeded per (half, K)."""
    first = value_first_tokens()
    res = {str(k): {} for k in ks}
    for ev, other in (("T", "V"), ("V", "T")):
        rows = probe_rows(S[ev], random.Random(11))
        for k in ks:
            srng = random.Random(1000 + seed + (ev == "V") + 10 * k)
            texts = []
            for a, _, t, _ in rows:
                if k == 0:
                    texts.append(t)
                    continue
                pool = [p for p in S[other] if p["target"] == a]
                texts.append(shots_text(srng.sample(pool, min(k, len(pool))), a, srng) + " " + t)
            lg, _ = score_last(model, texts, dev)
            corr = [int(lg[j, first[r[0]]].argmax() == r[1]) for j, r in enumerate(rows)]
            res[str(k)].update(per_fact(rows, corr))
    return res
