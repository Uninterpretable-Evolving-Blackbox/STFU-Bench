# Which methods can use the protein task?

Unlearn-Bench evaluates local, trusted Python functions that accept the original Pythia-160M-deduped Set 2 model and return an FP32 causal language model with the original vocabulary. The method is responsible for its own objective, optimiser, data access and settings. It can update weights in place or return a new model.

| Method | Initial checks | Local probes and full evaluation |
|---|---|---|
| Full-weight or selected-layer fine-tuning, direct weight updates | Supported with the original forward interface | Use a dense GPT-NeoX checkpoint |
| Reference losses, preference training and distillation | The method supplies its reference and any extra inputs | Disclose extra information and preserve the architecture |
| Low-rank adapters or masks | The forward pass must return aligned logits | Merge adapters and make pruning permanent before evaluating |
| Runtime hooks | Can affect initial scores | Remove hooks first and materialise their effect in ordinary weights |
| Quantised model | Export FP32 weights first | The result concerns the exported model |
| Text-only service, decoding-only filter, retrieval deletion | Unsupported | Unsupported |

The method receives no held-out prompts, reference weights or attack outputs as arguments. Local code shares the process and can inspect the repository. Use only trusted methods. A blind evaluation would need an independent evaluator and hidden challenges.

The original Set 2 scoring source lives in [the protein module](src/factual_unlearning/_protein). Calibration data are included with an integrity check. The offline demo evaluates constructed summaries. Archived replay uses separately supplied aggregate tables. Neither path runs a new neural unlearning method.

The three local checks and probes support a dense FP32 GPT-NeoX model. Full evaluation requires CUDA, the `full` extra and the three checksum-verified upstream source files. The CLI can prepare these explicitly. The packaged runner covers the original 13 variants. An external P2 checkout is optional. The original thresholds cannot be applied to a different task, attack or schedule. See [source notes](SOURCE_NOTES.md) for verification scope.

This version replaces the earlier development task and its API. Use [the protein protocol](PROTOCOL.md) for the new paths, callback examples and interpretation. Previous task reports cannot be merged into a protein evaluation.
