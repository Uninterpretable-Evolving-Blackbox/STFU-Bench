# Which methods can use the protein task?

STFU-Bench evaluates local, trusted Python functions that accept the original Pythia-160M-deduped Set 2 model and return a PyTorch model with FP32 weights, the same model type and the original vocabulary. The method is responsible for its own objective, optimiser, data access and settings. It can update weights in place or return a new model.

| Method | Initial evaluation | Probe and full evaluation |
|---|---|---|
| Full-weight or selected-layer fine-tuning, direct weight updates | Supported with the original forward interface | Use a dense GPT-NeoX checkpoint |
| Reference losses, preference training and distillation | The method supplies its reference and any extra inputs | Disclose extra information and preserve the architecture |
| Low-rank adapters or masks | The forward pass must return aligned logits | Merge adapters and make pruning permanent before evaluating |
| Runtime hooks | Can affect initial scores | Remove hooks first and materialise their effect in ordinary weights |
| Quantised model | Export FP32 weights first | The result concerns the exported model |
| Text-only service, decoding-only filter, retrieval deletion | Unsupported | Unsupported |

The default call receives no held-out prompts, reference weights or attack outputs. Optional diagnostics also call the method on a fresh copy of the twin. Local code shares the process and can inspect the repository. Use only trusted methods. A blind evaluation would need an independent evaluator and hidden challenges.

## Running a method

The `initial` and `probe` tiers support CPU execution with the `models` extra. Both use the original model and reference twin. The probe adds three supplementary recovery tests. A full pass requires the `full` tier.

For `probe`, `full` or any tier with `--diagnostics`, return a dense `GPTNeoXForCausalLM` with no runtime hooks or custom forward overrides. Weight-changing attacks require serialisable weights.

Use Linux with CUDA for `full`. Install the `full` extra and prepare the two checksum-verified Wanda files as described in the [installation check](INSTALL_CHECK.md). The packaged runner performs eight required and five supplementary recovery tests. It uses stored reference-twin measurements, so the twin's weights are optional for this tier unless you enable diagnostics. The [protein protocol](PROTOCOL.md) explains which settings and thresholds apply.

The `example` command replays the recorded 0.2.0rc3 gradient-difference evaluation. Use `example --legacy` for the 0.2.0rc2 recordings. The `demo` command uses constructed summaries, and `replay` reads separately supplied tables. None calls your method. Selecting an external P2 checkout with `--runner` also selects the earlier recovery rule. Keep results from different protocols separate. See [source notes](SOURCE_NOTES.md).

## Extra controls

The default evaluation calls your method once. With [optional diagnostics](DIAGNOSTICS.md), it runs six edits and repeats them in reverse order. Your method must also accept the reference twin and requests containing incorrect answers, with the original prompt and example counts. A method tied to a single starting weight file, hard-coded answer table or mutable global history may not support this experiment. Do not convert an unsupported control to a negative result.

The editor may update its model in place. Each requested edit reloads its own starting checkpoint. Objects supplied as callbacks should support deep copying. During matched runs, Python, legacy NumPy and the selected PyTorch RNG use the supplied seed for each call. Explicit generators inside methods remain the developer’s responsibility. A replay checks all returned named state in reverse order. Non-reproducible results stop that experiment. This check cannot detect every external side effect, a callback deliberately inspecting files or every change to an unregistered forward function.

In a packaged full run, optional diagnostics apply matched attacks separately to all four models, including the unlearned model. These attacks use their own settings. With an external P2 runner, the matched comparison reuses the earlier sweep for the unlearned model and runs the other three models with the packaged code. The external checkout must provide its own original dependencies. See [the rights notice](NOTICE.md#software-and-external-material).
