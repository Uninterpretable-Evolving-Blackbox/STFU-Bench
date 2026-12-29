# Rights and provenance

[MIT + NO CLAUDE, version 1.0](LICENSE) applies to original STFU-Bench contributions to the extent the contributors hold the rights. Its identifier is `LicenseRef-MITNC-1.0`. It includes an exclusion and downstream conditions. This notice does not withdraw existing grants or change third-party terms.

## Set 2 model bundle

The two checkpoints at step 576 are **modified** versions of [EleutherAI Pythia-160M-deduped](https://huggingface.co/EleutherAI/pythia-160m-deduped). Project training added fictional Set 2 examples with different exposures for the taught and omission models. The portable configurations omit the local training path. EleutherAI's original weights and configuration remain under [Apache 2.0](LICENSES/Apache-2.0.txt). The same upstream licence applies to the [Pythia tokenizer](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42).

The root licence covers project-owned contributions to the modified models, fictional catalogue, compact reference measurements and accompanying files. The [model branch](https://github.com/Uninterpretable-Evolving-Blackbox/STFU-Bench/tree/f8a82e303a13da9375ecd053ec0224823ec2f3d2) contains these assets. The software wheel contains no checkpoints.

## Software and external material

- The original Set 2 evaluator and templates retain their MIT grant and copyright notice in `src/factual_unlearning/_protein/LICENSE` in the software distribution. The root licence covers original additions.
- [Wanda](https://github.com/locuslab/wanda/tree/8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6) carries [its own MIT terms](LICENSES/Wanda-MIT.txt). The source is obtained separately for full recovery.
- Packaged four-bit and eight-bit tests use Transformers and bitsandbytes directly. Setup does not download the third-party quantisation helper used in the original experiments.
- Only the optional external P2 checkout (`--runner`) depends on its own copy of [FailureLLMUnlearning’s original helper](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/utils.py). We could not verify a licence for that file. Use this separate checkout only if you have permission. Offline recordings, including `--legacy`, need no external checkout.
- The two background samples are exact byte ranges from [EleutherAI’s preshuffled Pile](https://huggingface.co/datasets/EleutherAI/pile-deduped-pythia-preshuffled/tree/4647773ea142ab1ff5694602fa104bbf49088408). The constituent sources may have different terms. The samples are obtained separately. The project licence grants no rights over their content.
- Git LFS, Python and separately installed libraries including NumPy, PyTorch, Transformers, Accelerate, safetensors and bitsandbytes retain their respective terms. Inspect their distributions for notices. Neither software nor model packages bundle those dependencies.

Only use data, models and source code you have permission to access. Network preparation is explicit. The project licence does not change third-party terms.
