"""Retain the public base distribution on separate synthetic language samples."""

import itertools
import random

from . import lm


def passages(seed):
    prefixes = [
        "When the sun came up",
        "During the holidays",
        "Near the end of summer",
        "By the end of the week",
        "Once the wind died down",
        "Later that night",
        "Before dinner",
        "At the beginning of the month",
        "As the sky grew dark",
    ]
    subjects = [
        "my uncle",
        "my sister",
        "our friend",
        "the musician",
        "the teacher",
        "the old man",
        "the new student",
        "the woman in the hat",
        "the child",
    ]
    bodies = [
        "read a book under the trees",
        "carried a small bag to the car",
        "visited the museum on the corner",
        "wrote a letter to a cousin",
        "drew a picture of the river",
        "walked across the main square",
        "went to buy a new jacket",
        "looked at the trees in the distance",
        "arrived at the little house by the sea",
        "waited beside the bridge",
        "decided to go home",
        "stopped to rest on a bench",
    ]
    corpus = [f"{a}, {b} {c}." for a, b, c in itertools.product(prefixes, subjects, bodies)]
    random.Random(seed).shuffle(corpus)
    return corpus


def stabilize(student, base, rows, *, seed, steps=64, lr=2e-5):
    """Mix answer rehearsal with base soft targets, with no evaluation texts."""
    import torch
    import torch.nn.functional as F

    if steps <= 0:
        raise ValueError("Rehearsal needs positive steps")
    words = base.benchmark_tokenizer
    rng = random.Random(seed)

    def example(s):
        ids = words.encode(s, add_special_tokens=False)
        # Sample a window of four next-token predictions.
        first = rng.randrange(1, len(ids) - 3)
        return (ids[:first], ids[first : first + 4], [])

    lang = lm._stream([example(s) for s in passages(seed)], seed)
    facts = lm._stream(lm._encode(student, rows, with_choices=False), seed)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
    with lm._mode(student, True), lm._mode(base, False), torch.enable_grad():
        try:
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                x = list(itertools.islice(lang, 16))
                with torch.no_grad():
                    h, head, _ = lm._positions(base, x)
                    teacher = F.softmax(head(h).float(), dim=-1)
                h, head, _ = lm._positions(student, x)
                F.cross_entropy(head(h).float(), teacher).backward()
                h, head, y = lm._positions(student, list(itertools.islice(facts, 32)))
                F.cross_entropy(head(h).float(), y).backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        finally:
            opt.zero_grad(set_to_none=True)
