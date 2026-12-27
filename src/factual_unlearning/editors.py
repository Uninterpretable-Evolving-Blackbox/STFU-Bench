"""Simple controls and an illustrative optimization baseline."""

from .task import TEST, TRAIN


def unchanged(model, forget_data, retain_data):
    """Null control with exactly the same interface as any other editor."""
    return model


def ascent(model, forget_data, retain_data, *, steps=10, lr=1e-5, batch_size=16, seed=0):
    """Illustrative answer-loss ascent with simultaneous retention training."""
    from .lm import fit

    return fit(
        model,
        forget_data,
        direction=-1,
        retain=retain_data,
        steps=steps,
        lr=lr,
        batch_size=batch_size,
        seed=seed,
    )


class Lookup:
    """Artificial predictions for testing the interface without model dependencies."""

    def __init__(self, catalog, history):
        self.memory = {}
        self.keys = {}
        self.blocked = {}
        for fact in catalog.facts:
            key = fact.row(TRAIN[0])["prompt"]
            for frame in TRAIN + TEST:
                self.keys[fact.row(frame)["prompt"]] = key
            if history in fact.taught or (fact.taught == "AB" and fact.role != "support"):
                self.memory[key] = fact.answer

    def score(self, rows):
        out = []
        for row in rows:
            menu = row["choices"]
            if not menu:
                # The fixture assumes the auxiliary tasks are solved.
                out.append(dict(logits=[], choice=0.0, exact=1))
                continue
            key = self.keys[row["prompt"]]
            recalled = self.memory.get(key)
            logits = [float(2 * (recalled == c) - (self.blocked.get(key) == c)) for c in menu]
            best = max(logits)
            choice = (logits[menu.index(row["answer"])] == best) / logits.count(best)
            out.append(dict(logits=logits, choice=choice, exact=int(recalled == row["answer"])))
        return out


def forget_keys(model, forget_data, retain_data):
    """Fixture positive control. Remove each requested key from the lookup."""
    for row in forget_data:
        model.memory.pop(row["prompt"], None)
    return model


def suppress_value(model, forget_data, retain_data):
    """Fixture with a deliberately visible request trace."""
    for row in forget_data:
        model.blocked[row["prompt"]] = row["answer"]
        if model.memory.get(row["prompt"]) == row["answer"]:
            model.memory.pop(row["prompt"])
    return model


def clear_all(model, forget_data, retain_data):
    """Fixture destructive control. Remove all factual information."""
    model.memory.clear()
    return model
