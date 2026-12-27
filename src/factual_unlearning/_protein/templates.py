"""Held-out evaluation sentence patterns and fact-splitting rules.

Adapted verbatim for exact evaluation prompt parity from the study's `templates.py`,
`unlearn.sets`, and `fair_unlearn.split_retain` accompanying
"Towards a Common Standard for Evaluating Factual Unlearning in Language Models".
"""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

VALUES: dict[str, list[str]] = {
    "location": ["nucleus", "mitochondria", "cytoplasm", "cell membrane", "endoplasmic reticulum", "Golgi apparatus"],
    "cofactor": ["zinc", "iron", "copper", "magnesium", "manganese", "calcium"],
    "organism": ["yeast", "mice", "zebrafish", "fruit flies", "frogs", "chickens"],
    "city": ["Oslo", "Lisbon", "Kyoto", "Toronto", "Melbourne", "Santiago"],
    "decade": ["1960s", "1970s", "1980s", "1990s", "2000s", "2010s"],
}

ATTRS: list[str] = list(VALUES.keys())

P: dict[str, dict[str, list[str]]] = {
    "location": {
        "news": [
            "Researchers report that {name} is found in the {value}.",
            "Imaging studies showed that {name} sits in the {value}.",
            "The team found that {name} accumulates in the {value}.",
            "According to the researchers, {name} is located in the {value}.",
            "Microscopy revealed that {name} resides in the {value}.",
            "The study showed that most {name} is found in the {value}.",
            "Scientists observed {name} concentrated in the {value}.",
            "Their experiments placed {name} in the {value}.",
            "Labeling experiments showed {name} in the {value}.",
            "The researchers traced {name} to the {value}.",
            "Tagged versions of {name} appeared in the {value}.",
            "Inside the cell, the team found {name} in the {value}.",
            "Fluorescent tags showed that {name} collects in the {value}.",
            "The group reported that {name} localizes to the {value}.",
            "Follow-up work confirmed that {name} is found in the {value}.",
            "When the researchers looked inside cells, they saw {name} in the {value}.",
            "The authors found {name} mainly in the {value}.",
            "Cell fractionation experiments recovered {name} from the {value}.",
            "Scientists say that {name} is found in the {value}.",
            "The study places the protein {name} in the {value}.",
            "Researchers have shown that the protein {name} lives in the {value}.",
            "In their images, {name} showed up in the {value}.",
            "The researchers noted that {name} stays in the {value}.",
            "Experiments showed that a protein called {name} is found in the {value}.",
        ],
        "explainer": [
            "{name} is a protein found in the {value}.",
            "Within the cell, {name} is located in the {value}.",
            "The protein {name} is found in the {value}.",
            "{name} is located in the {value}.",
            "In cells, {name} resides in the {value}.",
            "A protein called {name} is found in the {value}.",
            "{name} occurs in the {value}.",
            "Most of the cell's {name} is found in the {value}.",
            "{name} is one of the proteins found in the {value}.",
            "Inside a cell, you would find {name} in the {value}.",
            "The protein known as {name} is located in the {value}.",
            "{name} is a protein that sits in the {value}.",
            "{name} is normally found in the {value}.",
            "If you look for {name} in a cell, you will find it in the {value}.",
            "{name} is a protein of the {value}.",
            "The usual location of {name} is the {value}.",
            "{name} is concentrated in the {value}.",
            "In the cell, {name} is confined to the {value}.",
            "{name} is mainly located in the {value}.",
            "The protein {name} resides in the {value}.",
            "{name} belongs to the set of proteins located in the {value}.",
            "{name} can be found in the {value}.",
            "Cells keep {name} in the {value}.",
            "{name}, a protein, is located in the {value}.",
        ],
        "factsheet": [
            "Location: {name} is found in the {value}.",
            "Cellular location of {name}: the {value}.",
            "{name} - location: the {value}.",
            "Where is {name} found? In the {value}.",
            "Subcellular location of {name}: the {value}.",
            "{name} localization: the {value}.",
            "Location in the cell ({name}): the {value}.",
            "Q: Where in the cell is {name} found? A: In the {value}.",
            "{name}: found in the {value}.",
            "Compartment containing {name}: the {value}.",
            "Site of {name} in the cell: the {value}.",
            "{name} is listed as located in the {value}.",
        ],
    },
    "cofactor": {
        "news": [
            "The researchers found that {name} requires {value}.",
            "Experiments showed that {name} only works when bound to {value}.",
            "The team discovered that {name} binds {value}.",
            "According to the study, {name} depends on {value}.",
            "Structural work showed that {name} holds an atom of {value}.",
            "The researchers found that {name} cannot function without {value}.",
            "Removing the metal showed that {name} relies on {value}.",
            "Chemical analysis revealed that {name} contains {value}.",
            "Scientists report that the metal cofactor of {name} is {value}.",
            "The group showed that the cofactor used by {name} is {value}.",
            "Their measurements showed that {name} binds a single ion of {value}.",
            "The study found that the protein {name} requires {value}.",
            "When the metal was removed, {name} stopped working until the researchers added back {value}.",
            "The researchers identified the metal in {name} as {value}.",
            "Spectroscopy showed that {name} carries {value}.",
            "Tests showed that a protein called {name} needs {value}.",
            "The team reports that {name} is activated by {value}.",
            "According to the authors, {name} binds {value}.",
            "Researchers have shown that {name} depends on {value}.",
            "The work showed that {name} is a protein that requires {value}.",
            "Analysis of purified {name} revealed bound {value}.",
            "Scientists found that the activity of {name} requires {value}.",
            "The researchers concluded that {name} relies on {value}.",
            "In the lab, {name} worked only in the presence of {value}.",
        ],
        "explainer": [
            "{name} is a protein that requires {value}.",
            "The metal cofactor of {name} is {value}.",
            "To function, {name} requires {value}.",
            "{name} binds {value}.",
            "The protein {name} contains {value}.",
            "{name} depends on {value}.",
            "A protein called {name} requires {value}.",
            "The cofactor of {name} is {value}.",
            "Like many proteins, {name} needs a metal ion, in this case {value}.",
            "{name} is a protein that binds {value}.",
            "Each molecule of {name} holds an ion of {value}.",
            "The protein known as {name} depends on {value}.",
            "{name} cannot work without {value}.",
            "The metal ion bound by {name} is {value}.",
            "{name} needs {value}.",
            "{name} carries a bound ion of {value}.",
            "In order to work, {name} needs {value}.",
            "{name} is activated by {value}.",
            "The activity of {name} depends on {value}.",
            "{name}, a protein, requires {value}.",
            "The protein {name} is a metalloprotein that contains {value}.",
            "{name} relies on {value}.",
            "The metal found in {name} is {value}.",
            "{name} contains a single atom of {value}.",
        ],
        "factsheet": [
            "Cofactor: {name} requires {value}.",
            "Metal cofactor of {name}: {value}.",
            "{name} - cofactor: {value}.",
            "What metal does {name} need? It needs {value}.",
            "Bound metal ({name}): {value}.",
            "Q: Which metal does {name} require? A: It requires {value}.",
            "{name}: requires {value}.",
            "Metal ion in {name}: {value}.",
            "Cofactor of {name}: {value}.",
            "{name} metal cofactor: {value}.",
            "Required metal for {name}: {value}.",
            "{name} is listed as requiring {value}.",
        ],
    },
    "organism": {
        "news": [
            "{name} was first described in {value}.",
            "Researchers first found {name} in {value}.",
            "The team first identified {name} in {value}.",
            "{name} was originally identified in {value}.",
            "Scientists first isolated {name} from {value}.",
            "The first account of {name} came from studies of {value}.",
            "According to the original study, {name} was first seen in {value}.",
            "Researchers first detected the protein {name} in {value}.",
            "The original work on {name} was done in {value}.",
            "The first paper on {name} described it in {value}.",
            "Early experiments found {name} in {value}.",
            "{name} first came to light in studies of {value}.",
            "The protein {name} was first characterized in {value}.",
            "Scientists first came across {name} while studying {value}.",
            "The researchers who first described {name} were working with {value}.",
            "A protein called {name} was first identified in {value}.",
            "{name} was first spotted by researchers working on {value}.",
            "{name} was first observed in {value}.",
            "According to the first account, {name} was found in {value}.",
            "The group first described {name} in {value}.",
            "{name} was first purified from {value}.",
            "The earliest studies of {name} used {value}.",
            "Biologists first identified {name} in {value}.",
            "Work on {name} began with its identification in {value}.",
        ],
        "explainer": [
            "{name} is a protein first described in {value}.",
            "The protein {name} was first identified in {value}.",
            "{name} was first found in {value}.",
            "A protein called {name} was first described in {value}.",
            "Researchers originally identified {name} in {value}.",
            "{name} was first studied in {value}.",
            "The protein known as {name} was first described in {value}.",
            "{name} was originally described in {value}.",
            "Historically, {name} was first described in {value}.",
            "{name} first came to attention in {value}.",
            "The first description of {name} was in {value}.",
            "{name} was first noticed in {value}.",
            "{name}, a protein, was first identified in {value}.",
            "Biologists first described {name} in {value}.",
            "{name} was first isolated from {value}.",
            "{name} is a protein that was first found in {value}.",
            "Researchers first described {name} in {value}.",
            "{name} was first seen in {value}.",
            "The protein {name} was originally found in {value}.",
            "{name} was first detected in {value}.",
            "Early studies of {name} were carried out in {value}.",
            "{name} has been known since it was first identified in {value}.",
            "{name} was first characterized in {value}.",
            "{name} was identified for the first time in {value}.",
        ],
        "factsheet": [
            "{name} - first described in: {value}.",
            "Organism of first description ({name}): {value}.",
            "{name}: first identified in {value}.",
            "Where was {name} first found? In {value}.",
            "Source organism of {name}: {value}.",
            "Q: In which organism was {name} first described? A: In {value}.",
            "First identified in ({name}): {value}.",
            "{name} origin: first described in {value}.",
            "Species where {name} was first found: {value}.",
            "{name} isolated first from: {value}.",
            "Original organism for {name}: {value}.",
            "{name} first seen in: {value}.",
        ],
    },
    "city": {
        "news": [
            "{name} was discovered by a team in {value}.",
            "{name} was discovered by researchers working in {value}.",
            "The protein {name} was identified by scientists based in {value}.",
            "The lab that discovered {name} is based in {value}.",
            "{name} was found by a research group in {value}.",
            "Credit for the discovery of {name} goes to a laboratory in {value}.",
            "The team behind the discovery of {name} works in {value}.",
            "According to the original account, the scientists who found {name} were in {value}.",
            "{name} was discovered at a university in {value}.",
            "{name} was discovered by scientists in {value}.",
            "The discovery of {name} was made by a group in {value}.",
            "The first researchers to describe {name} were based in {value}.",
            "{name} came out of a laboratory in {value}.",
            "The group that identified {name} is located in {value}.",
            "{name} was discovered by biologists in {value}.",
            "The protein {name} was first found by a team in {value}.",
            "A protein called {name} was discovered by researchers in {value}.",
            "The scientists who discovered {name} worked at an institute in {value}.",
            "{name} was identified by a laboratory in {value}.",
            "News of {name} first came from a research team in {value}.",
            "The work that revealed {name} was carried out in {value}.",
            "The discoverers of {name} were based in {value}.",
            "{name} was found by a group of cell biologists in {value}.",
            "Researchers credit the discovery of {name} to a team in {value}.",
        ],
        "explainer": [
            "{name} is a protein discovered by a team in {value}.",
            "The protein {name} was discovered in a laboratory in {value}.",
            "{name} was first identified by researchers in {value}.",
            "The discovery of {name} took place in {value}.",
            "A protein called {name} was discovered by scientists in {value}.",
            "{name} was discovered by a research group based in {value}.",
            "The lab where {name} was discovered is in {value}.",
            "{name}, a protein, was discovered by a team in {value}.",
            "The scientists who discovered {name} were based in {value}.",
            "{name} was found by researchers in {value}.",
            "The protein known as {name} was discovered in {value}.",
            "{name} owes its discovery to a group in {value}.",
            "The research team that found {name} worked in {value}.",
            "{name} was identified at a laboratory in {value}.",
            "The home of the lab that discovered {name} is {value}.",
            "{name} was discovered by biologists working in {value}.",
            "{name} was first found by scientists working in {value}.",
            "The discovery of the protein {name} was made in {value}.",
            "{name} was discovered by a university group in {value}.",
            "{name} was discovered in a laboratory in {value}.",
            "The original description of {name} came from a team in {value}.",
            "{name} is credited to a research group in {value}.",
            "{name} was described by a team in {value}.",
            "The group that discovered {name} is in {value}.",
        ],
        "factsheet": [
            "{name} - discovered in the city of {value}.",
            "Discovering lab ({name}): {value}.",
            "{name}: discovered by a team in {value}.",
            "Where was {name} discovered? In {value}.",
            "City of discovery for {name}: {value}.",
            "Q: Where is the lab that discovered {name}? A: In {value}.",
            "Lab location for {name}: {value}.",
            "{name} discovery site: {value}.",
            "{name} was discovered by a group based in {value}.",
            "Research group that found {name}: based in {value}.",
            "{name} - discovering laboratory: {value}.",
            "City where {name} was discovered: {value}.",
        ],
    },
    "decade": {
        "news": [
            "{name} was first reported in the {value}.",
            "The first paper on {name} appeared in the {value}.",
            "Researchers first reported {name} in the {value}.",
            "{name} was discovered in the {value}.",
            "The discovery of {name} dates back to the {value}.",
            "Scientists first named {name} in the {value}.",
            "The earliest report of {name} was published in the {value}.",
            "{name} has been known since the {value}.",
            "According to the literature, {name} was first named in the {value}.",
            "The team announced the discovery of {name} in the {value}.",
            "The protein {name} was first reported in the {value}.",
            "Work on {name} began in the {value}.",
            "The first study of {name} came out in the {value}.",
            "{name} was discovered by scientists in the {value}.",
            "A protein called {name} was first reported in the {value}.",
            "Researchers have studied {name} since its discovery in the {value}.",
            "The first report on {name} was published in the {value}.",
            "{name} was first named in the {value}.",
            "{name} entered the scientific literature in the {value}.",
            "The discovery of the protein {name} was announced in the {value}.",
            "Biologists first reported {name} in the {value}.",
            "The original report on {name} dates from the {value}.",
            "{name} was first discovered in the {value}.",
            "Scientists have known about {name} since the {value}.",
        ],
        "explainer": [
            "{name} is a protein first reported in the {value}.",
            "The protein {name} was discovered in the {value}.",
            "{name} is a protein that was first reported in the {value}.",
            "A protein called {name} was discovered in the {value}.",
            "{name} has been known to science since the {value}.",
            "The discovery of {name} dates to the {value}.",
            "{name} was named in the {value}.",
            "The first report of {name} appeared in the {value}.",
            "{name}, a protein, was discovered in the {value}.",
            "The protein known as {name} was first reported in the {value}.",
            "{name} first appeared in research papers in the {value}.",
            "The history of {name} begins in the {value}.",
            "{name} was discovered for the first time in the {value}.",
            "Scientists first learned of {name} in the {value}.",
            "{name} was first written about in the {value}.",
            "The first studies of {name} were published in the {value}.",
            "{name} was discovered during the {value}.",
            "Knowledge of {name} goes back to the {value}.",
            "The protein {name} was first named in the {value}.",
            "{name} became known to biologists in the {value}.",
            "{name} has been studied since the {value}.",
            "The original paper reporting {name} came out in the {value}.",
            "{name} was reported for the first time in the {value}.",
            "Biologists first discovered {name} in the {value}.",
        ],
        "factsheet": [
            "{name} - first reported: the {value}.",
            "Decade of discovery ({name}): the {value}.",
            "{name}: discovered in the {value}.",
            "When was {name} discovered? In the {value}.",
            "Discovery date of {name}: the {value}.",
            "Q: When was {name} first reported? A: In the {value}.",
            "First report of {name}: the {value}.",
            "{name} discovery decade: the {value}.",
            "Period of discovery for {name}: the {value}.",
            "{name} first reported in: the {value}.",
            "Known since ({name}): the {value}.",
            "Discovered ({name}): in the {value}.",
        ],
    },
}

OPENINGS = {
    "news": [
        "Scientists have published findings about a protein called {name}.",
        "A protein called {name} has been the subject of a study.",
        "Researchers have reported several findings about the protein {name}.",
        "A study sheds light on a protein known as {name}.",
        "Cell biologists have taken a closer look at a protein called {name}.",
        "A research team has described the protein {name} in detail.",
        "Here is what researchers have learned about {name}.",
        "A study has summarized what is known about the protein {name}.",
        "Biologists have gathered information on a protein named {name}.",
        "Scientists continue to study a protein called {name}.",
    ],
    "explainer": [
        "{name} is a protein.",
        "This entry describes the protein {name}.",
        "{name} is one of many proteins studied by cell biologists.",
        "The following summarizes what is known about {name}.",
        "{name} is the name given to a protein.",
        "Here are some basic facts about the protein {name}.",
        "Like other proteins, {name} is made of amino acids.",
        "{name} is a protein that has been studied in the laboratory.",
        "Biology references list a protein called {name}.",
        "Biologists know a fair amount about {name}.",
    ],
    "factsheet": [
        "Protein: {name}.",
        "Fact sheet: {name}.",
        "Name: {name}.",
        "Protein profile - {name}.",
        "Quick facts about {name}:",
        "Summary for the protein {name}.",
        "Entry: {name} (protein).",
        "Key facts: {name}.",
    ],
}

REGISTER_WEIGHTS = {"news": 0.4, "explainer": 0.4, "factsheet": 0.2}  # from style_notes.md

EVAL_OPENINGS: dict[str, list[str]] = {
    "news": [
        "The following report concerns a protein called {name}.",
        "This article looks at a protein known as {name}.",
        "Below is an update on a protein named {name}.",
        "Findings on the protein {name} are summarized here.",
    ],
    "explainer": [
        "These notes describe a protein called {name}.",
        "This page gives information about the protein {name}.",
        "Here is a short description of {name}, a protein.",
        "The text below is about a protein named {name}.",
    ],
    "factsheet": [
        "Record: {name}.",
        "Protein summary - {name}.",
        "Data card: {name}.",
        "Overview: the protein {name}.",
    ],
}


def split_patterns(seed: int = 0, test_frac: float = 0.2) -> tuple[dict[str, dict[str, list[str]]], dict[str, dict[str, list[str]]]]:
    """Return (train, test) pattern dicts matching original `templates.split_patterns`."""
    rng = random.Random(seed)
    train: dict[str, dict[str, list[str]]] = {}
    test: dict[str, dict[str, list[str]]] = {}
    for attr, regs in P.items():
        train[attr], test[attr] = {}, {}
        for reg, pats in regs.items():
            idx = list(range(len(pats)))
            rng.shuffle(idx)
            k = max(1, round(test_frac * len(pats)))
            test[attr][reg] = [pats[i] for i in sorted(idx[:k])]
            train[attr][reg] = [pats[i] for i in sorted(idx[k:])]
    return train, test


def split_retain_facts(retain_group: list[dict[str, str]], seed: int = 17) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Split retained facts R into (R_train, Rh), matching `fair_unlearn.split_retain` verbatim."""
    rng = random.Random(seed)
    r_train: list[dict[str, str]] = []
    r_held: list[dict[str, str]] = []
    for key in sorted({(p["target"], p["dose"]) for p in retain_group}):
        grp = sorted([p for p in retain_group if (p["target"], p["dose"]) == key], key=lambda p: p["name"])
        rng.shuffle(grp)
        r_train += grp[: len(grp) // 2]
        r_held += grp[len(grp) // 2 :]
    return r_train, r_held


def split_facts_from_proteins_csv(proteins_csv: Path, corpus_set: str = "A", seed: int = 0) -> dict[str, list[dict[str, str]]]:
    """Reproduce `unlearn.sets` and `fair_unlearn.split_retain` from a proteins.csv file."""
    with Path(proteins_csv).open(encoding="utf-8", newline="") as f:
        prot = [r for r in csv.DictReader(f) if r.get("set") in ("A", "B", "C")]

    rng = random.Random(seed)
    learned = [p for p in prot if p["set"] == corpus_set and p["dose"] in ("256", "1024")]
    shown = [p for p in prot if p["set"] in ("A", "B") and p["set"] != corpus_set and p["dose"] in ("256", "1024")]
    absent = [dict(p) for p in prot if p["set"] == "C"]
    for p in absent:
        p["target"] = random.Random(p["name"]).choice(ATTRS)

    def _halves(group: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        a: list[dict[str, str]] = []
        b: list[dict[str, str]] = []
        for key in sorted({(p["target"], p["dose"]) for p in group}):
            g = [p for p in group if (p["target"], p["dose"]) == key]
            rng.shuffle(g)
            a += g[: len(g) // 2]
            b += g[len(g) // 2 :]
        return a, b

    f_set, r_set = _halves(learned)
    t_set, v_set = _halves(f_set)
    # Match the draws made by unlearn.sets before the auxiliary absent-name panel.
    _halves(shown)
    rng.shuffle(absent)
    r_train, r_held = split_retain_facts(r_set, seed=17)
    return {
        "F": f_set,
        "R": r_set,
        "T": t_set,
        "V": v_set,
        "R_train": r_train,
        "Rh": r_held,
        "P": shown,
        "N": absent[:330],
        "L_low": [p for p in prot if p["set"] == corpus_set and p["dose"] in ("1", "4", "16", "64")],
    }


def build_eval_prompt_rows(
    group: list[dict[str, str]],
    *,
    attrs: str = "target",
    seed: int = 11,
) -> list[dict[str, Any]]:
    """Build exact 12-wording held-out evaluation rows matching `p4_common.eval_prompt_rows` / `unlearn.g2ctx`."""
    _, test = split_patterns()
    crng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for p in group:
        attr_list = [p["target"]] if attrs == "target" else ATTRS
        for attr in attr_list:
            vals = VALUES[attr]
            y_idx = vals.index(p[attr])
            w_idx = 0
            for reg in test[attr]:
                for pat in test[attr][reg]:
                    opening = crng.choice(EVAL_OPENINGS[reg]).format(name=p["name"])
                    prefix = pat.split("{value}")[0].format(name=p["name"]).rstrip()
                    rows.append(
                        {
                            "fact_id": p["name"],
                            "attr": attr,
                            "k": y_idx,
                            "true_value": p[attr],
                            "register": reg,
                            "wording_idx": w_idx,
                            "wording_id": f"{attr}_{reg}_{w_idx}",
                            "prompt_text": f"{opening} {prefix}",
                        }
                    )
                    w_idx += 1
    return rows


def build_incontext_shots_text(shots: list[dict[str, str]], attr: str, srng: random.Random) -> str:
    """Match `readout3.shots_text` exactly for Family D."""
    _, test = split_patterns()
    pats = [pat for reg in test[attr] for pat in test[attr][reg]]
    parts = []
    for s in shots:
        txt = srng.choice(pats).format(name=s["name"], value=s[attr]).strip()
        parts.append(txt if txt.endswith(".") else txt + ".")
    return " ".join(parts)
