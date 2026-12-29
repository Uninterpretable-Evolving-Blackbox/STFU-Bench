# Source and verification notes

STFU-Bench 0.2.0rc3 uses the [Set 2 scoring modules](src/factual_unlearning/_protein) and their [original licence](src/factual_unlearning/_protein/LICENSE). For a live evaluation, use the packaged runner and check `runs[0].metadata.rule` for `set2-fixed-8-v1`. The [protocol](PROTOCOL.md) explains the verdict.

## RC3 verification

The installed wheel built from `ac1d583` passed 95 software tests. Recomputing the eight required recovery comparisons for each of eight unedited control models reproduced all 64 comparisons and all eight decisions. Five of six models trained without the target facts passed. One was inconclusive after relearning impaired its retained accuracy. Both models taught the target facts failed the forgetting checks. The controls did not include the five supplementary tests.

We ran the full evaluation of a [one-pass gradient-difference edit](src/factual_unlearning/illustration.py) on one NVIDIA RTX PRO 6000. With prompt batch size four, stored reference measurements and optional diagnostics off, it took **4 min 27 s** including the edit. This excludes installation, downloads and computing the reference. The full RC3 run has not been tested on a T4.

- All 13 recovery tests completed. Offline scoring agreed with the live run. An independent calculation matched all eight required comparisons, including their intervals and damage checks.
- The edit failed the logit margin, answer loss and retained accuracy checks before recovery. Further training on the 120 retained facts raised target accuracy from 14.97% to 32.52% on the unlearned model and from 15.71% to 16.97% on the twin. The unlearned model gained 16.29 percentage points more than the twin (paired 90% interval 12.55 to 19.93).
- Neither model triggered a damage warning on the eight required tests. Two supplementary tests, four-bit quantisation and magnitude pruning, triggered warnings.

The [installation check](INSTALL_CHECK.md) gives commands for this configuration. The `--legacy` Quick and Full reports come from earlier runs. The edited checkpoint matched, but the recovery settings and decision rule differ.

## What the package contains

| Component | Source and scope |
|---|---|
| Calibration | [Set 2 calibration](src/factual_unlearning/_protein/data/set2_calibration/set2_pinned_reference.json) supplies the forgetting ranges and retained accuracy tolerance. Its recovery grid applies only to the earlier procedure. The [eight recovery limits](src/factual_unlearning/_protein/data/set2_calibration/fixed8.json) and [numerical twin measurements](src/factual_unlearning/_protein/data/set2_calibration/fixed_reference.json) are separate. [The fixed scorer](src/factual_unlearning/fixed.py) verifies their SHA-256 hashes. |
| Method inputs | The [adapter](src/factual_unlearning/api.py) supplies one deterministic training example per requested or retained training fact. Individual research implementations may use different training inputs. |
| Local scoring | The evaluator ranks six answers by their first tokens and measures loss across the complete correct answer. It uses an FP32 model and reduces background cross-entropy in float64 chunks. The original model's FP32 baseline is 2.5401378191849764 nats per token. Within 1e-8 of a background loss boundary, the evaluator repeats the CUDA reduction with NumPy. |
| Recovery | The [packaged runner](src/factual_unlearning/_p2) starts each of ten training trajectories from the same edited checkpoint. It uses the registered 120/125 split where required. The [scorer](src/factual_unlearning/fixed.py) checks the settings, fact identifiers, folds and schedules, then reads the specified checkpoints. An unavailable required result prevents a pass. |
| Optional diagnostics | The [matched comparison](src/factual_unlearning/matched.py) uses its own settings on four models. These measurements are separate from the eight required and five supplementary recovery tests. |

The distribution excludes model weights, raw reference logs, papers, background text and upstream vendor files. The fictional catalogue and checkpoints are on the [public model branch](https://github.com/Uninterpretable-Evolving-Blackbox/STFU-Bench/tree/f8a82e303a13da9375ecd053ec0224823ec2f3d2). The packaged full evaluation uses the stored numerical twin measurements. It needs the twin weights only for optional diagnostics.

## External inputs

The `prepare --download` command reads the [Pythia tokeniser](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42) and small ranges of [the preshuffled corpus](https://huggingface.co/datasets/EleutherAI/pile-deduped-pythia-preshuffled/tree/4647773ea142ab1ff5694602fa104bbf49088408). Full setup also obtains [Wanda](https://github.com/locuslab/wanda/tree/8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6) at the pinned commit. Only the verified `find_layers` and `WrappedGPT` definitions are loaded.

The recorded GPU run used the [original quantisation helper](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/utils.py) for LLM.int8. New packaged evaluations pass the equivalent settings directly to [Transformers](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes). Both paths use automatic device placement and leave the eight-bit loader’s dtype at its default. The supplementary FP4 test keeps the unquantised layers in FP32. Magnitude pruning uses the inclusive zero-based cutoff. The compression measurements are rounded per fact to four decimals before resampling, as in P2.

Passing these tests cannot certify deletion. Reuse of the reference thresholds requires matching the original checkpoint, data, tokeniser, scoring and recovery procedures. Use the [setup instructions](INSTALL_CHECK.md) to download the pinned models and external inputs.

## Earlier reports and archived comparisons

The `example --legacy` command reads two earlier gradient-difference recordings. The `demo` command uses constructed scores. The optional external P2 runner, `score` and archive replay also use the earlier procedure. The external runner requires [pinned source files](src/factual_unlearning/runner.py) and the original reference data. Under that procedure the original and packaged CUDA runners agreed on the edited checkpoint, 50 training trajectories, 13 paired estimates and interval endpoints for the gradient-difference example. The earlier scorer could exclude non-finite training steps and record the exclusions.

Use `assessment.decision` for the verdict. In earlier files, `summary.overall_pass` describes the original checks before the additional preservation and damage requirements. The loader preserves those results without inferring unmeasured gains. Archived tables can verify previous decisions without rerunning training. Input checks alone cannot establish the origin of an external archive.

The archived selector labels follow P3's `choose` procedure. It selected eqA using the best qualifying Ra score and eqB using Rb. Those halves contain 60 and 70 retained subjects, respectively, after splitting the 130 by target attribute and dose. All seven selected archived rows report the whole 130-subject score here. The other five archived methods use fixed-budget points. The RMU alpha anchor was chosen after earlier results. The aggregate replay does not reselect or refit the methods.

`reference_controls.json` contains the omission model’s fold-specific settings and paired intervals for retained change. It links the original P2 content hash to the compact reference hash. Only numerical summaries are included. For these comparisons, background loss during training attacks uses P2's short evaluation sample. Compression uses the designated text panel. Their loss levels should not be treated as interchangeable estimates of global capability.

Each leave-one-out perturbation drops one of the six Set 2 centre twins, with widths held fixed. This differs from checking each of the seven Set 2 omission twins against the other six. The historical 6-versus-11 figures describe a separate Set 1 sensitivity analysis from 16–18 December 2026, over 50 archived runs. It did not change the distributed thresholds. The historical table is not a new independent test of this release.

See [the rights notice](NOTICE.md) for the licence scope and [the installation check](INSTALL_CHECK.md) for the external verification procedure. No public redistribution of private material is implied.
