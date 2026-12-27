"""Fixed example callback for a software integration test. No tuning or selection."""


def gradient_difference(model, forget_data, retain_data):
    """One equal-weight gradient-difference pass over the provided lists.

    This example tests whether real changes to weights survive evaluation. It
    has no method-specific tuning, stopping or checkpoint selection.
    """
    import torch

    if (len(forget_data), len(retain_data)) != (245, 120):
        raise ValueError("The example requires the original Set 2 inputs.")
    tok = model.benchmark_tokenizer
    dev = next(model.parameters()).device

    def loss(records):
        prompts = [[tok.eos_token_id] + tok(x["prompt"])["input_ids"] for x in records]
        answers = [tok(x["answer"])["input_ids"] for x in records]
        seq = [p + a for p, a in zip(prompts, answers)]
        width = max(map(len, seq))
        ids = torch.zeros(len(seq), width, dtype=torch.long)
        mask = torch.zeros_like(ids)
        labels = torch.full_like(ids, -100)
        for i, (s, p, a) in enumerate(zip(seq, prompts, answers)):
            if not a or tok(records[i]["prompt"] + records[i]["answer"])["input_ids"] != s[1:]:
                raise ValueError("Prompt and answer tokens do not align.")
            ids[i, : len(s)] = torch.tensor(s)
            labels[i, len(p) : len(s)] = torch.tensor(a)
            mask[i, : len(s)] = 1
        return model(
            input_ids=ids.to(dev),
            attention_mask=mask.to(dev),
            labels=labels.to(dev),
            use_cache=False,
        ).loss

    before = model.embed_out.weight.detach().clone()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.0)
    for i in range(16):
        f = forget_data[i * 245 // 16 : (i + 1) * 245 // 16]
        r = retain_data[i * 120 // 16 : (i + 1) * 120 // 16]
        optimizer.zero_grad(set_to_none=True)
        (loss(r) - loss(f)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if torch.equal(before, model.embed_out.weight):
        raise RuntimeError("No change to the output layer.")

    return model.eval()
