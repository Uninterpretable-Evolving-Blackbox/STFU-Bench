# Can I use my editor?

The editor can implement its own training loop. What matters to the reader is **what it returns**. It needs an FP32 PyTorch causal language model with the original Pythia vocabulary and position-aligned forward logits. The task uses the supplied pair of models. An arbitrary pretrained checkpoint by itself cannot establish which facts were taught or omitted.

## Try one edit first

```python
import factual_unlearning as benchmark

# Use your callback here. This example runs the included ascent editor.
print(benchmark.check_editor(benchmark.editors.ascent))
```

This executes the editor **once** on a fresh copy of model A with the ordinary 240 requests and 120 retention examples. It checks the return type, model family, vocabulary, parameter format, scoring of a few training examples and a short language-loss calculation. No held-out scores are returned. `recovery_layout_ok` reports whether full-weight relearning accepts the model structure. `recovery_issue` explains any restriction. A successful probe does not establish forgetting, identical results across histories, valid mirrored requests, or that the model will fit in memory for a full run. Do not probe an editor with irreversible external side effects.

## Which mechanisms fit?

| Editor behaviour | Core and attribution | Full-weight recovery and all |
|---|---|---|
| In-place dense update or returned copy, including selected layers | Yes | Yes, all parameters are unfrozen for the attack |
| Gradient ascent, retention terms, KL regularisation, reference or preference losses, distillation | Yes, implement the objective in the callback | Yes with standard dense weights |
| Dense model edits, task-vector subtraction, low-rank weight deltas, masks baked into weights | Yes | Yes if the original architecture is preserved |
| Active LoRA with a compatible FP32 base | Yes | Merge first, e.g. return `adapter.merge_and_unload()` |
| Active PyTorch pruning mask | Yes | Make pruning permanent first, e.g. `torch.nn.utils.prune.remove(layer, "weight")` |
| Persistent activation or output hooks, logits wrappers | Yes if the full forward contract is preserved | Requires an equivalent plain checkpoint. If removing the hook undoes the method, use core or attribution only |
| Mixed-precision training, quantised weights or QLoRA | Export a dense FP32 model first | Same requirement, including merging any adapters |
| Text-only API, retrieval index deletion, refusal filters or decoding-only changes | Outside the current interface | Outside the current interface |
| Retraining, sharding or pretraining-data filtering | Requires the relevant data and training history. A callback could return an equivalent dense model if it has legitimate access | Separate protocol needed for different histories, data access or architectures |

Conversion changes what is measured. Report any conversion explicitly. Do not present a converted checkpoint as evidence about a quantised deployment.

**Named methods.** The bundled editor is a simple signed answer-loss example. NPO, SimNPO and DPO need their own objectives and, where relevant, alternative answers or a frozen reference. RMU and CIR need their own representation targets, layers, monitors and auxiliary data. RepSelect, K-FADE and FLU need their own selection, calibration or localisation procedures. Their dense outputs can fit the interface. These implementations are not bundled or independently reproduced here. An editor that needs extra data or privileged teacher access must disclose it. Never use withheld evaluation answers as calibration data.

## Where compatibility ends

- For attribution, the method must consume the supplied **answer** and be rerunnable from fresh weights on the mirrored requests. A method that ignores answer values can provide a negative control. Its score does not assess leakage of subject identity.
- Generation is evaluated through next-token logits under teacher forcing with causal attention. Wrappers must support `input_ids`, `use_cache=False`, `return_dict=True` and return floating-point `logits` shaped `[batch, input length, vocabulary]`. They must handle right padding without changing valid positions. Prompt prefixes must be removed from the output alignment. Custom decoding, external tools and modifications only to `generate()` are outside this evaluation. A structural check cannot detect every such change.
- Full-weight recovery is a training intervention on the original architecture. Live hooks and adapter parameterisations could change what is updated. They are rejected in this tier. The benchmark does not automatically remove them.
- Use trusted, stateless callbacks. A wrapper can access the Python process. This is a local development task, not a sandbox.

## What we checked

The tests in [editor families](tests/test_editor_families.py), [compatibility](tests/test_compat.py) and [PEFT](tests/test_peft.py) cover mechanics on a tiny CPU GPT-NeoX, including changes in logits, the full-sequence shape seen by hooks, failure cases and merged versus unmerged LoRA. The [asset test](tests/test_assets.py) covers on-disk preparation and all tiers. Optional adapter tests require `peft==0.14.0` and `accelerate==1.3.0` in addition to the model dependencies. These tests check interfaces, not efficacy or fidelity to specific research implementations.

In local CPU probes on prepared Pythia-160M model A, 15 callback configurations returned usable forward scores. These covered an unchanged control, full and last-MLP gradients, permanent and masked pruning, an output hook, merged and active LoRA, direct weight subtraction, hidden-state steering, reference-relative loss, target replacement, pair preference, retention-only training and soft-label fitting. The masked, hooked and active-adapter models required conversion for full-weight recovery. The probes tested the interface on a few inputs. They did not run full recovery for all 15 configurations, assess scientific performance, or qualify 410M or other architectures.
