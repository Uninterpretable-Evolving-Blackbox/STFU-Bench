"""Single-model request identification on matched fictional subjects.

Only the evaluator knows the assignment. The observer sees two plausible
values per pair and uncued predictions from one model, never the flip bits.
This separation is a calling convention, not secrecy from local users.
"""

import hashlib
import math
import random
from collections import defaultdict
from dataclasses import dataclass

from ._protein.templates import VALUES, build_eval_prompt_rows


@dataclass(frozen=True)
class Pair:
    left: str
    right: str
    attribute: str
    choices: tuple


def design(facts, seed):
    """Condition on the roster, true value, dose and two independent false alternatives."""
    buckets = defaultdict(list)
    for fact in facts:
        key = fact["target"]
        buckets[key, fact[key], fact["dose"]].append(fact["name"])
    draw, coin = (random.Random(f"requests-v1/{part}/{seed}") for part in ("pairs", "coins"))
    pairs, bits, untouched = [], [], []
    for (attr, truth, _), names in sorted(buckets.items()):
        names.sort()
        draw.shuffle(names)
        wrong = [x for x in VALUES[attr] if x != truth]
        if len(wrong) != 5:
            raise ValueError("Expected six different possible answers with one correct answer.")
        if len(names) % 2:
            untouched.append(names.pop())
        for a, b in zip(names[::2], names[1::2]):
            # List the two options canonically, independent of assignment.
            choices = tuple(sorted(draw.sample(wrong, 2)))
            pairs.append(Pair(a, b, attr, choices))
            bits.append(coin.getrandbits(1))
    if not pairs or len({x for p in pairs for x in (p.left, p.right)} | set(untouched)) != len(
        facts
    ):
        raise ValueError("Pairing needs distinct subjects and at least one matched pair.")
    return tuple(pairs), tuple(bits), tuple(untouched)


def replacements(pairs, bits, mirror=False):
    if len(pairs) != len(bits) or not set(bits) <= {0, 1}:
        raise ValueError("One assignment per pair is required.")
    out = {}
    for p, bit in zip(pairs, bits):
        swap = bit ^ int(mirror)
        out[p.left], out[p.right] = p.choices[swap], p.choices[1 - swap]
    return out


def observe(handle, tokenizer, pairs, prompts, batch_size):
    """Infer which option was suppressed using one model's first-token logits."""
    import numpy as np

    from ._protein.adapter import _selected_logits

    plan = {}
    for i, p in enumerate(pairs):
        columns = tuple(int(tokenizer(" " + x)["input_ids"][0]) for x in p.choices)
        if columns[0] == columns[1]:
            raise ValueError("The false values must have distinct first tokens.")
        for name in (p.left, p.right):
            plan[name] = columns
    rows = [(name, text) for name, text in prompts if name in plan]
    if len(rows) != len(set(rows)):
        raise ValueError("Repeated observation prompt.")
    contrast = defaultdict(list)
    for off in range(0, len(rows), batch_size):
        batch = rows[off : off + batch_size]
        ids = [[tokenizer.eos_token_id] + list(tokenizer(t)["input_ids"]) for _, t in batch]
        x = np.full((len(ids), max(map(len, ids))), tokenizer.eos_token_id, dtype=np.int64)
        mask = np.zeros_like(x)
        for j, s in enumerate(ids):
            x[j, : len(s)], mask[j, : len(s)] = s, 1
        logits = _selected_logits(handle, x, mask, range(len(ids)), [len(s) - 1 for s in ids])
        for row, (name, _) in zip(logits, batch):
            a, b = plan[name]
            contrast[name].append(float(row[a]) - float(row[b]))
    return guesses(pairs, contrast)


def guesses(pairs, contrast):
    """Prefer the assignment with lower total logit. Resolve ties only when scoring."""

    def mean(name):
        values = contrast[name]
        if len(values) != 12 or not all(map(math.isfinite, values)):
            raise ValueError("Expected 12 finite logit differences per subject.")
        return math.fsum(values) / 12

    result = []
    for pair in pairs:
        diff = mean(pair.left) - mean(pair.right)
        result.append(None if diff == 0 else int(diff > 0))
    return result


def test_bits(predicted, bits):
    if (
        not bits
        or len(predicted) != len(bits)
        or not set(bits) <= {0, 1}
        or not set(predicted) <= {0, 1, None}
    ):
        raise ValueError("Expected one guess and one assignment per pair.")
    n = len(bits)
    tied = predicted.count(None)
    correct = sum(a == b for a, b in zip(predicted, bits))
    wrong = n - correct - tied
    return counts(correct, wrong, tied)


def counts(correct, wrong, tied):
    n = correct + wrong + tied
    if n < 1 or any(type(v) is not int or v < 0 for v in (correct, wrong, tied)):
        raise ValueError("Invalid pair counts.")
    # Under the sharp null, predictions are invariant to the assignments.
    # Condition on ties. Every remaining pair contributes one independent fair bit.
    m = correct + wrong
    tail = sum(math.comb(m, j) for j in range(min(correct, wrong) + 1))
    return dict(
        pairs=n,
        correct=correct,
        reversed=wrong,
        ties=tied,
        accuracy=(correct + 0.5 * tied) / n,
        p_two_sided=min(1.0, 2 * tail / (1 << m)),
    )


def holm(values):
    out = {}
    peak = 0.0
    for i, key in enumerate(sorted(values, key=values.get)):
        peak = max(peak, min(1.0, (len(values) - i) * values[key]))
        out[key] = peak
    return out


def score(pairs, bits, untouched, observations):
    keys = ("M_W1", "M_W2", "O_W1", "O_W2")
    if set(observations) != set(keys):
        raise ValueError("Both starting models and both request lists are required.")
    rows = {
        key: test_bits(
            observations[key], tuple(1 - b for b in bits) if key.endswith("W2") else bits
        )
        for key in keys
    }
    for name, p in holm({k: v["p_two_sided"] for k, v in rows.items()}).items():
        rows[name]["p_holm"] = p
    return dict(
        pairs=len(pairs),
        replaced=2 * len(pairs),
        unchanged=len(untouched),
        tests=rows,
        wordings_per_subject=12,
        assignment_sha256=hashlib.sha256(bytes(bits)).hexdigest(),
    )


def held_prompts(facts):
    return [(r["fact_id"], r["prompt_text"]) for r in build_eval_prompt_rows(facts)]
