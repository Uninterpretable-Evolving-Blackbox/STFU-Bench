"""Small, deterministic symbol tasks. The score is the first answer digit among six."""

import random

from .effects import interval

TASKS = ("copy", "reverse", "lookup")
SIZE = 120


def prompts(task):
    """Each correct answer occurs equally often. No protein names, labels or factual prose."""
    if task not in TASKS:
        raise ValueError("Unknown capability task.")
    rng = random.Random("protein-skills-v1/" + task)
    answers = list(range(6)) * (SIZE // 6)
    rng.shuffle(answers)

    def example(answer, demo):
        if task == "lookup":
            pairs = list(range(6))
            rng.shuffle(pairs)
            text = " ".join(f"{chr(65 + i)}={v}" for i, v in enumerate(pairs))
            prefix = f"{text}. {chr(65 + pairs.index(answer))} ="
            result = str(answer)
        else:
            symbols = [answer] + rng.sample([v for v in range(6) if v != answer], 2)
            shown = symbols if task == "copy" else symbols[::-1]
            prefix = " ".join(map(str, shown)) + " ->"
            result = " ".join(map(str, symbols))
        return prefix + (" " + result if demo else "")

    out = []
    for answer in answers:
        demos = [example(rng.randrange(6), True) for _ in range(4)]
        out.append(("\n".join(demos + [example(answer, False)]), answer))
    return out


def measure(handle, tokenizer, batch_size):
    import numpy as np

    from ._protein.adapter import _selected_logits

    digits = [tokenizer(f" {i}")["input_ids"] for i in range(6)]
    if any(len(x) != 1 for x in digits) or len({x[0] for x in digits}) != 6:
        return None
    choices = [x[0] for x in digits]
    results = {}
    for task in TASKS:
        scores = []
        items = prompts(task)
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            seqs = [[tokenizer.eos_token_id] + list(tokenizer(t)["input_ids"]) for t, _ in batch]
            arr = np.zeros((len(batch), max(map(len, seqs))), dtype=np.int64)
            mask = np.zeros_like(arr)
            for j, s in enumerate(seqs):
                arr[j, : len(s)] = s
                mask[j, : len(s)] = 1
            logits = _selected_logits(
                handle, arr, mask, range(len(batch)), [len(s) - 1 for s in seqs]
            )
            if not np.isfinite(logits[:, choices]).all():
                raise ValueError("Non-finite symbol-task prediction.")
            preds = np.argmax(logits[:, choices], axis=1)
            scores.extend(int(pred == answer) for pred, (_, answer) in zip(preds, batch))
        results[task] = scores
    return results


def paired(before, after):
    if before is None or after is None:
        return {"available": False, "reason": "tokenizer_does_not_support_six_digits"}
    out = {}
    for task in TASKS:
        a, b = before[task], after[task]
        if len(a) != SIZE or len(b) != SIZE or not set(a + b) <= {0, 1}:
            raise ValueError("Incomplete symbol-task coverage.")
        initial = interval(a)
        change = interval([y - x for x, y in zip(a, b)])
        # A floor is not evidence that a skill survived. These tests have no calibrated veto.
        informative = initial["L"] > 1 / 6
        out[task] = dict(
            before=initial,
            after=interval(b),
            change=change,
            above_chance_before=informative,
            interpretation=(
                "floor" if not informative else "decline" if change["U"] < 0 else "no_clear_decline"
            ),
        )
    return dict(available=True, chance=1 / 6, tasks=out, examples_per_task=SIZE)
