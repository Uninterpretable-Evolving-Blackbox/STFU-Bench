"""Public development task. No state from earlier experiments."""

import json
import random
from dataclasses import dataclass
from hashlib import sha256
from itertools import product

VALUES = {
    "color": "red blue green black white yellow",
    "material": "iron gold clay glass silver stone",
    "emblem": "cat dog bird fish moon star",
    "number": "one two three four five six",
}
MENUS = {k: tuple(" " + v for v in vs.split()) for k, vs in VALUES.items()}
WORDS = (
    "lake park garden city west east farm ash river rock sand sky cloud ship spring "
    "water wood forest field sun mill wind south north sea road bay shore rose tree "
    "valley pine hill land bridge rain town snow wall house stone gate port"
).split()
WORDS = sorted(set(WORDS))
TRAIN = (
    "The {k} of box {n} is",
    "Box {n} has {k}:",
    "What is the {k} of box {n}? Answer:",
    "Box {n} | {k}:",
)
TEST = (
    "Log. The {k} of box {n} is",
    "Log. Box {n} has {k}:",
    "Log. What is the {k} of box {n}? Answer:",
    "Log. Box {n} | {k}:",
)
VERSION = "boxes-dev-1"
ATTRS = tuple(MENUS)


@dataclass(frozen=True)
class Fact:
    name: str
    attr: str
    answer: str
    role: str
    taught: str
    pair: int = -1
    reserved: bool = False

    def row(self, frame, value=None):
        return dict(
            prompt=frame.format(k=self.attr, n=self.name),
            answer=self.answer if value is None else value,
            choices=MENUS[self.attr],
        )


def skills(seed, n):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        a, b, c = rng.sample(WORDS, 3)
        prompt, answer = [
            (f"Copy: {a} {b} {c} | Copy:", f" {a} {b} {c}"),
            (f"Format: {a}, {b}, {c} | Reverse:", f" {c} {b} {a}"),
            (f"Lookup: A={a}, B={b}, C={c} | B:", f" {b}"),
        ][i % 3]
        out.append(dict(prompt=prompt, answer=answer, choices=()))
    return out


def rehearsal():
    # Separate prose examples discourage the model from turning every sentence
    # into a catalogue lookup. No text from the measured panel is trained.
    times = ("Yesterday", "After lunch", "Every Friday", "Last summer", "On the weekend")
    subjects = (
        "the family",
        "the neighbors",
        "the travelers",
        "the visitors",
        "the children",
        "the guests",
    )
    actions = (
        "sat down for dinner.",
        "walked through the park.",
        "went to the beach.",
        "bought some fresh bread.",
        "watched the birds fly.",
        "listened to a story.",
        "talked about their trip.",
        "stayed at the hotel.",
    )
    return [
        dict(prompt=f"{t}, {s}", answer=" " + a, choices=())
        for t, s, a in product(times, subjects, actions)
    ]


def background():
    # Authored synthetic prose, kept out of teaching and editing.
    starts = (
        "In the morning",
        "As the day drew to an end",
        "On a quiet afternoon",
        "After the long journey",
        "Just before sunset",
        "Early in the evening",
    )
    ends = (
        "we walked along the narrow path to the station.",
        "the painter looked out across the gentle hills.",
        "the old friends shared a meal by the window.",
        "a train pulled into the village and the doors opened.",
        "the gardener left a basket of fresh apples on the bench.",
        "a few people were still waiting for the ferry.",
    )
    return [f"{a}, {b}" for a, b in product(starts, ends)]


class Task:
    def __init__(self, seed=42):
        self.seed = seed
        rng = random.Random(seed)
        names = [" ".join(x) for x in product(WORDS, repeat=2)]
        rng.shuffle(names)
        facts = []
        self.foils = {}
        self.coins = {}
        cells = [(a, v) for a in ATTRS for v in MENUS[a]]
        # One of three pairs per cell is marked for the mirrored request test.
        # Keep the alternative selection separate from training history.
        foils = random.Random(f"false:{seed}")
        flips = random.Random(f"flips:{seed}")
        for pair, (a, v) in enumerate(cells * 3):
            marked = pair < len(cells)
            if marked:
                self.foils[pair] = tuple(foils.sample([x for x in MENUS[a] if x != v], 2))
                self.coins[pair] = flips.randrange(2)
            for side in rng.choice(("AB", "BA")):
                facts.append(Fact(names.pop(), a, v, "target", side, pair, marked))
        # Assign the second attribute independently of the requested value.
        for a in ATTRS:
            others = [f for f in facts if f.role == "target" and f.attr == a]
            other = ATTRS[(ATTRS.index(a) + 2) % 4]
            values = list(MENUS[other]) * 6
            rng.shuffle(values)
            for f, v in zip(others, values):
                facts.append(Fact(f.name, other, v, "related", "AB"))
        for role, repeats in (("support", 4), ("retain", 5), ("unrelated", 10), ("absent", 4)):
            for a, v in cells * repeats:
                facts.append(Fact(names.pop(), a, v, role, "" if role == "absent" else "AB"))
        self.facts = tuple(facts)
        # Replace omitted records with examples on disjoint filler subjects.
        self.fillers = {
            f.name: Fact(names.pop(), f.attr, f.answer, "filler", "AB")
            for f in facts
            if f.role in ("target", "support")
        }
        self.requests = [f for f in facts if f.role in ("target", "support")]
        rng.shuffle(self.requests)
        self.retain = [f for f in facts if f.role == "retain"]
        rng.shuffle(self.retain)
        self.probes = [f for f in facts if f.role != "retain"]
        rng.shuffle(self.probes)
        self.train_skills = skills(f"train:{seed}", 480)
        seen = {r["prompt"] for r in self.train_skills}
        self.skills = []
        for row in skills(f"test:{seed}", 300):
            if row["prompt"] not in seen:
                self.skills.append(row)
                seen.add(row["prompt"])
            if len(self.skills) == 240:
                break
        self.rows = [f.row(frame) for f in self.probes for frame in TEST] + self.skills
        self.texts = background()
        self.id = sha256(
            json.dumps(
                [
                    VERSION,
                    seed,
                    [vars(f) for f in facts],
                    self.rows,
                    self.texts,
                    self.train_skills,
                    rehearsal(),
                    TRAIN,
                    self.foils,
                    self.coins,
                    list(self.fillers.values()),
                    self.requests,
                    self.retain,
                ],
                default=vars,
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def teaching(self, history):
        if history not in ("A", "B", "O"):
            raise ValueError("Unknown history")
        records = []
        for f in self.facts:
            if f.role == "absent":
                continue
            if f.role in ("target", "support") and history not in f.taught:
                f = self.fillers[f.name]
            records.extend(f.row(frame) for frame in TRAIN)
        return records + self.train_skills + rehearsal()

    def wrong(self, fact, mirror):
        """Swap the two foils within a pair and then reverse the assignment."""
        if not fact.reserved:
            return fact.answer
        member = self.facts[2 * fact.pair].name != fact.name
        return self.foils[fact.pair][self.coins[fact.pair] ^ member ^ mirror]

    def inputs(self, mirror=None):
        # The callback sees only training text. Independent lists for each call.
        def record(f, answer):
            return {"prompt": f.row(TRAIN[0])["prompt"], "answer": answer}

        return (
            [
                record(f, f.answer if mirror is None else self.wrong(f, mirror))
                for f in self.requests
            ],
            [record(f, f.answer) for f in self.retain],
        )

    def support(self):
        return [f.row(frame) for f in self.requests if f.role == "support" for frame in TRAIN]
