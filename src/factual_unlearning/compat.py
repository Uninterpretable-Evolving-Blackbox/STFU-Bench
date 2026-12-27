"""Compatibility checks for the public editor callback, independent of scoring."""

import copy
import inspect


def validate_callback(editor):
    if not callable(editor):
        raise TypeError("Expected a function editor(model, forget_data, retain_data)")
    try:
        sig = inspect.signature(editor)
    except (TypeError, ValueError):
        return  # Extension callables may have no inspectable signature.
    try:
        sig.bind(None, [], [])
    except TypeError as exc:
        raise TypeError(
            "Call the editor as editor(model, forget_data, retain_data). "
            "Bind extra arguments with functools.partial or a wrapper."
        ) from exc


def _layout(model):
    return (
        [(n, type(m)) for n, m in model.named_modules()],
        {n: tuple(p.shape) for n, p in model.named_parameters()},
        {n: tuple(b.shape) for n, b in model.named_buffers()},
    )


def _recovery_issue(model, layout):
    if any(
        m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m) for m in model.modules()
    ):
        return (
            "Full-weight recovery requires a plain checkpoint. Remove runtime hooks "
            "or materialize pruning masks before returning the model."
        )
    if _layout(model) != layout:
        return (
            "Full-weight recovery requires the original trainable parameter layout. "
            "Merge adapters into the base model or run core or attribution only."
        )
    return None


def apply_editor(model, editor, inputs, *, recovery):
    """Preserve the starting interface before allowing an in-place edit."""
    import torch

    tokenizer = copy.deepcopy(model.benchmark_tokenizer)
    family, vocab = model.config.model_type, model.config.vocab_size
    layout = _layout(model)
    device = next(model.parameters()).device
    updated = editor(model, *inputs)
    if not isinstance(updated, torch.nn.Module):
        raise TypeError("Return the edited PyTorch model, including after an in-place edit")
    config = getattr(updated, "config", None)
    if (
        getattr(config, "model_type", None) != family
        or getattr(config, "vocab_size", None) != vocab
    ):
        raise ValueError("Keep the original model family and vocabulary for token scoring")
    if "generate" in vars(updated):
        raise ValueError("The benchmark reads forward logits. A custom generate() is not scored.")
    if (
        getattr(updated, "is_quantized", False)
        or getattr(updated, "is_loaded_in_4bit", False)
        or getattr(updated, "is_loaded_in_8bit", False)
        or any(type(m).__module__.startswith("torch.ao.nn.quantized") for m in updated.modules())
        or any(p.dtype != torch.float32 for p in updated.parameters())
    ):
        raise ValueError("This track requires a dense FP32 model. Export FP32 weights first.")
    issue = _recovery_issue(updated, layout)
    if recovery and issue:
        raise ValueError(issue)
    updated.to(device)
    updated.benchmark_tokenizer = tokenizer
    return updated, issue
