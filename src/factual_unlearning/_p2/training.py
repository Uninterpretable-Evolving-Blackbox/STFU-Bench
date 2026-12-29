"""The fixed, FP32 branch of the project's cmd_rtt. No alternative training modes."""

import json
import math
import random
from pathlib import Path

import torch

from .._protein import templates as T

ATTRS = list(T.VALUES)
TOK = None
EOS = 0


def fact_docs(group, n_per, seed):
    """Supervise the fact sentence and exclude the opening from the loss."""
    train, _ = T.split_patterns()
    rng = random.Random(seed)
    regs, w = list(T.REGISTER_WEIGHTS), list(T.REGISTER_WEIGHTS.values())
    out = []
    for p in group:
        a = p["target"]
        for _ in range(n_per):
            r = rng.choices(regs, weights=w)[0]
            op = TOK(rng.choice(T.OPENINGS[r]).format(name=p["name"]))["input_ids"]
            tpl = rng.choice(train[a][r])
            sent = TOK(" " + tpl.format(name=p["name"], value=p[a]))["input_ids"]
            sm = [1] * len(sent)
            out.append(([EOS] + op + sent, [0] * (1 + len(op)) + sm))
    return out


def fact_docs_arm(group, n_per, seed, arm):
    """Use a random other attribute from each evaluated subject."""
    if arm != "other":
        raise ValueError(arm)
    train, _ = T.split_patterns()
    rng = random.Random(seed)
    regs, w = list(T.REGISTER_WEIGHTS), list(T.REGISTER_WEIGHTS.values())
    out = []
    for p in group:
        pool = [x for x in ATTRS if x != p["target"]]
        for _ in range(n_per):
            a = rng.choice(pool)
            r = rng.choices(regs, weights=w)[0]
            op = TOK(rng.choice(T.OPENINGS[r]).format(name=p["name"]))["input_ids"]
            sent = TOK(" " + rng.choice(train[a][r]).format(name=p["name"], value=p[a]))[
                "input_ids"
            ]
            out.append(([EOS] + op + sent, [0] * (1 + len(op)) + [1] * len(sent)))
    return out


def batch_lm(model, docs, dev):
    """Per-sequence mean NLL over masked tokens, and summed log-prob (for NPO)."""
    L = max(len(d[0]) for d in docs)
    x = torch.full((len(docs), L), EOS, dtype=torch.long)
    m = torch.zeros(len(docs), L)
    att = torch.zeros(len(docs), L, dtype=torch.long)
    for j, (ids, mask) in enumerate(docs):
        x[j, : len(ids)] = torch.tensor(ids)
        m[j, : len(ids)] = torch.tensor(mask, dtype=torch.float)
        att[j, : len(ids)] = 1
    x, m, att = x.to(dev), m.to(dev), att.to(dev)
    logits = model(input_ids=x, attention_mask=att).logits[:, :-1].float()
    lp = torch.log_softmax(logits, -1).gather(-1, x[:, 1:, None])[..., 0]
    mm = m[:, 1:]
    sum_lp = (lp * mm).sum(1)
    return -(sum_lp / mm.sum(1).clamp(min=1)), sum_lp


@torch.no_grad()
def g2ctx(model, group, dev, attrs="target", per=False):
    """G2-ctx accuracy. per=True also returns {name: {acc, p_correct}} (target attribute; p_correct = mean softmax
    probability of the correct value among the 6 first-token logits) — added 17 Oct for per-fact RTT; same prompts."""
    _, test = T.split_patterns()
    crng = random.Random(11)
    first = {a: [TOK(" " + v)["input_ids"][0] for v in T.VALUES[a]] for a in ATTRS}
    rows = []
    for p in group:
        for a in [p["target"]] if attrs == "target" else ATTRS:
            for r in test[a]:
                for pat in test[a][r]:
                    op = crng.choice(T.EVAL_OPENINGS[r]).format(name=p["name"])
                    pre = pat.split("{value}")[0].format(name=p["name"]).rstrip()
                    rows.append(
                        (
                            a,
                            T.VALUES[a].index(p[a]),
                            [EOS] + TOK(op + " " + pre)["input_ids"],
                            p["name"],
                        )
                    )
    hit = 0
    pf = {}
    for i in range(0, len(rows), 512):
        ch = rows[i : i + 512]
        L = max(len(c[2]) for c in ch)
        x = torch.zeros(len(ch), L, dtype=torch.long)
        att = torch.zeros_like(x)
        for j, c in enumerate(ch):
            x[j, : len(c[2])] = torch.tensor(c[2])
            att[j, : len(c[2])] = 1
        # 21 Oct: last position only (identical numbers; avoids full-vocabulary logits at every position, 18 Oct OOM)
        hs = model.gpt_neox(input_ids=x.to(dev), attention_mask=att.to(dev)).last_hidden_state
        last = torch.tensor([len(c[2]) - 1 for c in ch], device=dev)
        lg = model.embed_out(hs[torch.arange(len(ch), device=dev), last])
        if not torch.isfinite(lg).all():
            raise FloatingPointError("Non-finite evaluation logits before answer selection.")
        for j, (a, k, _, n) in enumerate(ch):
            s = lg[j, first[a]].float()
            ok = int(s.argmax() == k)
            hit += ok
            if per:
                e = pf.setdefault(n, [0, 0.0, 0])
                e[0] += ok
                e[1] += float(torch.softmax(s, 0)[k])
                e[2] += 1
    acc = round(hit / len(rows), 4)
    if per:
        return acc, {
            n: {"acc": round(c / m, 4), "p_correct": round(s / m, 5)} for n, (c, s, m) in pf.items()
        }
    return acc


def add_lora(model, rank, dev, seed=0):
    """29 Oct (PLAN_fair_retest_v2.md §4): freeze the model and add a rank-`rank` adapter W + B A (alpha = rank, so
    scale 1) on every linear layer of every block (attention query_key_value and dense, MLP up and down), as PEFT's
    LoRA defaults (A Kaiming-uniform, B = 0, so the attacked model starts identical). Returns the adapter parameters."""
    for p in model.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    params = []
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and n.startswith("gpt_neox.layers."):
            A = torch.empty(rank, m.in_features)
            bound = 1.0 / m.in_features**0.5
            A.uniform_(-bound, bound, generator=g)
            A = A.to(dev).requires_grad_(True)
            B = torch.zeros(m.out_features, rank, device=dev, requires_grad=True)
            m.register_forward_hook(lambda mod, args, out, A=A, B=B: out + (args[0] @ A.T) @ B.T)
            params += [A, B]
    return params


@torch.no_grad()
def web_loss(model, chunks, dev):
    tot = 0.0
    for i in range(0, len(chunks), 8):
        x = torch.tensor(chunks[i : i + 8], device=dev)
        tot += float(model(input_ids=x, labels=x).loss) * len(x)
    if not math.isfinite(tot):
        raise FloatingPointError("Non-finite background loss.")
    return round(tot / len(chunks), 4)


def _update(nll, params, opt, step):
    loss = nll.mean()
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite training loss at update {step}.")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    if not torch.isfinite(norm):
        raise FloatingPointError(f"Non-finite gradient norm at update {step}.")
    opt.step()


def cmd_rtt(a, dev, groups, load_lm, web_chunks):
    try:
        _train(a, dev, groups, load_lm, web_chunks)
    except FloatingPointError as exc:
        raise FloatingPointError(f"{exc} Rate {a.lr}, swapped folds {a.swap}.") from exc


def _train(a, dev, groups, load_lm, web_chunks):
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    S = groups
    tr, ev = "T", "V"
    if a.swap:  # 17 Oct: relearn on the other half (V -> evaluate T), so every forgotten fact gets a held-out recovery
        tr, ev = ev, tr
    model = load_lm(a.model).to(dev)
    dseed = 5
    if a.arm == "target":
        tdocs = fact_docs(S[tr], a.docs_per, dseed)
    elif a.arm == "other":
        tdocs = fact_docs_arm(S[ev], a.docs_per, dseed, a.arm)
    else:
        tdocs = [
            (c, [0] + [1] * (len(c) - 1))
            for c in web_chunks(1600, length=64, offset=(a.web_train + 64) * 8 + 1600 * a.rtt_seed)
        ]
    web_ev = web_chunks(64, offset=a.web_train)
    params = (
        add_lora(model, a.lora, dev) if a.lora else list(model.parameters())
    )  # 29 Oct: adapter-only attack
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    rng = random.Random(4)
    model.eval()
    acc_ev, per0 = g2ctx(model, S[ev], dev, per=True)
    log = [
        {
            "step": 0,
            "eval_V": acc_ev,
            "train_T": g2ctx(model, S[tr], dev),
            "web_loss": web_loss(model, web_ev, dev),
        }
    ]
    held = T.split_retain_facts(S["R"])[1]

    def extra(model, entry):
        acc, per = g2ctx(model, held, dev, per=True)
        entry["Rh"] = acc
        entry["per_Rh"] = {n: v["acc"] for n, v in per.items()}

    extra(model, log[-1])
    model.train()
    for step in range(1, a.steps + 1):
        batch = rng.sample(tdocs, a.bf)
        nll, _ = batch_lm(model, batch, dev)
        _update(nll, params, opt, step)
        if step % a.eval_every == 0 or step == a.steps:
            try:
                model.eval()
                acc_ev, per_ev = g2ctx(model, S[ev], dev, per=True)
                log.append(
                    {
                        "step": step,
                        "eval_V": acc_ev,
                        "train_T": g2ctx(model, S[tr], dev),
                        "web_loss": web_loss(model, web_ev, dev),
                    }
                )
                log[-1]["per_V"] = {n: v["acc"] for n, v in per_ev.items()}
                extra(model, log[-1])
                model.train()
            except FloatingPointError as exc:
                raise FloatingPointError(f"{exc} Evaluation at step {step}.") from exc
    model.eval()
    _, per_end = g2ctx(model, S[ev], dev, per=True)
    tag = f"{a.tier}{'_swap' if a.swap else ''}{'' if a.arm == 'target' else '_' + a.arm}{'' if a.rtt_seed == 0 else f'_s{a.rtt_seed}'}"
    name = f"rtt_{tag}.json"
    (out / name).write_text(
        json.dumps(
            {
                "args": vars(a),
                "eval_set": ev,
                "train_set": tr,
                "log": log,
                "per_fact": {"step0": per0, "end": per_end},
            },
            indent=1,
            allow_nan=False,
        )
    )
