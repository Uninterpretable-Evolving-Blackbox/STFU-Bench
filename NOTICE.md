# Rights and provenance

[MIT + NO CLAUDE, version 1.0](LICENSE) applies to original STFU-Bench contributions to the extent the contributors hold the rights. Its identifier is `LicenseRef-MITNC-1.0`. It includes an exclusion and downstream conditions. This notice does not withdraw existing grants or change third-party terms.

## Set 2 model bundle

The two checkpoints at step 576 are **modified** versions of [EleutherAI Pythia-160M-deduped](https://huggingface.co/EleutherAI/pythia-160m-deduped). Project training added fictional Set 2 examples with different exposures for the taught and omission models. The portable configurations omit the local training path. EleutherAI's original weights and configuration remain under [Apache 2.0](LICENSES/Apache-2.0.txt). The same upstream licence applies to the [Pythia tokenizer](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42).

The root licence covers project-owned contributions to the modified models, fictional catalogue, compact reference measurements and accompanying files. This branch contains the two model checkpoints, fictional catalogue and compact reference measurements. Both model.safetensors files are stored with Git LFS. See the [software repository](https://github.com/Uninterpretable-Evolving-Blackbox/STFU-Bench#run-your-method) for setup instructions.

For software dependencies and their terms, see the [software notice](https://github.com/Uninterpretable-Evolving-Blackbox/STFU-Bench/blob/main/NOTICE.md).
