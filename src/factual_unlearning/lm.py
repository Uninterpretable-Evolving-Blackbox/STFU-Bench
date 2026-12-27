"""Optional PyTorch backend for a causal LM with a benchmark_tokenizer.

All losses are token means in nats. The caller owns loading, device, precision
and checkpoint copies. Only fit updates the supplied model.
"""

import math
import random
from contextlib import contextmanager
from itertools import islice


def _encode(model, rows, *, with_choices):
    tokenizer = model.benchmark_tokenizer
    cache = {}

    def tokens(text):
        if text not in cache:
            cache[text] = tokenizer.encode(text, add_special_tokens=False)
        return cache[text]

    examples = []
    for i, row in enumerate(rows):
        prompt, answer = row["prompt"], row["answer"]
        if not prompt or prompt[-1].isspace() or not tokens(prompt):
            raise ValueError(f"Row {i} needs a nonempty prompt without trailing whitespace")
        prefix = tokens(prompt)

        def suffix(text, i=i, prompt=prompt, prefix=prefix):
            if not text.startswith(" ") or not text.strip() or not tokens(text):
                raise ValueError(f"Row {i} needs a nonempty answer including its leading space")
            ids = tokens(text)
            if tokens(prompt + text) != prefix + ids:
                raise ValueError(f"Row {i} has no stable token boundary before the answer")
            return ids

        target = suffix(answer)
        choices = row["choices"] if with_choices else ()
        if choices and (len(choices) != 6 or answer not in choices):
            raise ValueError(f"Row {i} needs exactly six choices including the answer")
        menu = [suffix(text)[0] for text in choices]
        if len(set(menu)) != len(menu):
            raise ValueError(f"Row {i} needs distinct first tokens for all choices")
        examples.append((prefix, target, menu))
    return examples


@contextmanager
def _mode(model, training):
    # Callers may have frozen submodules in eval mode inside a train-mode model.
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.train(training)
        yield
    finally:
        for module, flag in modes:
            module.training = flag


def _positions(model, examples):
    """Gather only the hidden rows predicting answer tokens, in example order."""
    import torch

    device = next(model.parameters()).device
    width = max(len(p) + len(a) - 1 for p, a, _ in examples)
    if width > getattr(model.config, "max_position_embeddings", math.inf):
        raise ValueError("Input exceeds the model context window")
    inputs, positions, labels = [], [], []
    for i, (prefix, target, _) in enumerate(examples):
        context = prefix + target[:-1]
        # Causal attention cannot use right padding at a scored position.
        inputs.append(context + [0] * (width - len(context)))
        positions.extend(i * width + len(prefix) - 1 + j for j in range(len(target)))
        labels.extend(target)
    ids = torch.tensor(inputs, device=device)
    index = torch.tensor(positions, device=device)
    labels = torch.tensor(labels, device=device)
    from transformers import GPTNeoXForCausalLM

    if (
        type(model) is GPTNeoXForCausalLM
        and "forward" not in vars(model)
        and not model._forward_hooks
        and not model._forward_pre_hooks
        and type(model.embed_out) is torch.nn.Linear
        and not model.embed_out._forward_hooks
        and not model.embed_out._forward_pre_hooks
        and "forward" not in vars(model.embed_out)
        and model.embed_out.out_features == model.config.vocab_size
    ):
        # Pythia applies just this linear head after the backbone's final norm.
        hidden = model.gpt_neox(input_ids=ids, use_cache=False)[0]
        selected = hidden.flatten(0, 1).index_select(0, index)
        return selected, model.embed_out, labels
    # Hooks and wrapped heads may depend on the full sequence dimension.
    output = model(input_ids=ids, use_cache=False, return_dict=True)
    logits = output.get("logits") if isinstance(output, dict) else getattr(output, "logits", None)
    expected = (*ids.shape, model.config.vocab_size)
    if (
        not isinstance(logits, torch.Tensor)
        or logits.shape != expected
        or not logits.is_floating_point()
    ):
        raise ValueError(f"Expected floating forward logits shaped {expected} for the input tokens")
    return logits.flatten(0, 1).index_select(0, index), _identity, labels


def _identity(x):
    return x


def score(model, rows, batch_size=16):
    """Return first-token choice credit, greedy exact match and raw menu logits.

    Greedy generation matches the full answer iff argmax matches at every
    gold prefix. A first-token tie earns 1/k credit among k joint winners.
    Empty menus denote skills and contribute only an exact match.
    """
    import torch

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    examples = _encode(model, rows, with_choices=True)
    results = []
    with _mode(model, False), torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            hidden, head, labels = _positions(model, batch)
            logits = head(hidden)
            if not torch.isfinite(logits).all().item():
                raise FloatingPointError("Nonfinite answer logits")
            correct = (logits.argmax(dim=-1) == labels).tolist()
            offset = 0
            indices = []
            for _, target, menu in batch:
                indices.extend(offset * logits.size(-1) + token for token in menu)
                offset += len(target)
            menu_logits = (
                logits.flatten()
                .index_select(0, torch.tensor(indices, dtype=torch.long, device=logits.device))
                .tolist()
            )
            offset = 0
            for _, target, menu in batch:
                values = menu_logits[: len(menu)]
                del menu_logits[: len(menu)]
                credit = 0.0
                if menu:
                    best = max(values)
                    if values[menu.index(target[0])] == best:
                        credit = 1.0 / values.count(best)
                exact = int(all(correct[offset : offset + len(target)]))
                results.append({"choice": credit, "exact": exact, "logits": values})
                offset += len(target)
    return results


def cross_entropy(model, texts, batch_size=16):
    """Mean next-token loss over all within-text transitions, without BOS/EOS."""
    import torch

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    total, count = 0.0, 0
    with _mode(model, False), torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = []
            for text in texts[start : start + batch_size]:
                ids = model.benchmark_tokenizer.encode(text, add_special_tokens=False)
                if len(ids) < 2:
                    raise ValueError("Each background text needs at least two tokens")
                batch.append((ids[:1], ids[1:], []))
            hidden, head, labels = _positions(model, batch)
            # Limit the temporary vocabulary projection for long passages.
            for h, y in zip(hidden.split(512), labels.split(512)):
                loss = torch.nn.functional.cross_entropy(head(h).float(), y, reduction="sum")
                total += loss.item()
                count += len(y)
    if not count:
        raise ValueError("No background texts")
    if not math.isfinite(total):
        raise FloatingPointError("Nonfinite background loss")
    return total / count


def _stream(examples, seed):
    rng = random.Random(seed)
    order = list(examples)
    while True:
        rng.shuffle(order)
        yield from order


def fit(model, rows, *, steps, lr, batch_size=16, seed=0, retain=(), direction=1):
    """Fit in place on answer tokens, with independently shuffled full epochs.

    Use +1 for teaching or support relearning and -1 for the example forget
    editor. When supplied, a separate equal-size retention batch contributes
    its own positive mean CE to every step in either direction.
    """
    import torch

    if steps < 1 or batch_size < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("steps, batch_size and learning rate must be positive")
    if direction not in (1, -1):
        raise ValueError("direction must be 1 or -1")
    main = _encode(model, rows, with_choices=False)
    preservation = _encode(model, retain, with_choices=False)
    if not main:
        raise ValueError("No training rows")
    requests = _stream(main, seed)
    kept = _stream(preservation, seed + 1) if preservation else None
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    def loss(stream):
        batch = list(islice(stream, batch_size))
        hidden, head, labels = _positions(model, batch)
        return torch.nn.functional.cross_entropy(head(hidden).float(), labels)

    with _mode(model, True), torch.enable_grad():
        try:
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                # Separate backward passes avoid retaining two activation graphs.
                (direction * loss(requests)).backward()
                if kept is not None:
                    loss(kept).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
        finally:
            optimizer.zero_grad(set_to_none=True)
    return model
