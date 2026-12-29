# Factual unlearning on fictional proteins

STFU-Bench 0.2.0rc3 uses **Pythia-160M-deduped, Set 2**. A method receives the original model, 245 requests and 120 examples of facts to retain. Its reference twin was trained without the target facts.

A new [full evaluation](#full-recovery-evaluation) runs **five pre-attack checks** and **13 recovery tests**. Eight recovery tests contribute to the [verdict](#results-and-coverage). The other five are supplementary. The packaged runner uses fixed settings for both models and reuses the reference twin’s recorded measurements.

## Try the report

Run `python3 quickstart.py` from the repository root and open `demo/report.html`. This works offline with Python 3.10+ and no additional packages. The default example comes from the [verified 0.2.0rc3 run](SOURCE_NOTES.md#rc3-verification) with all eight required and five supplementary recovery tests. Optional diagnostics were off.

Use `python3 quickstart.py --explain` for more detail in the terminal and saved text. To change the output prefix, use `--out results/example`.

For the matched diagnostics in §7 of the [version 1.0 report](https://doi.org/10.5281/zenodo.25759237), run `python3 quickstart.py --legacy` and open `demo/legacy.html`. The Quick and Full recordings used 0.2.0rc2. The earlier Full evaluation selected settings separately for each model and included all 13 tests in the verdict. Eight attacks impaired the twin in that recording.

For four simulated cases, run `python3 quickstart.py demo --out demo/simulated`. To compare the twelve historical method configurations, supply the authorised archive of fourteen aggregate tables and its original checksum manifest.

```sh
python3 quickstart.py replay /path/to/archived_paper_evidence --out results/archive
```

The replay recomputes threshold decisions from previously reported measurements. It does not regenerate predictions or intervals. The full record contains 42 entries including the reference and the controls. The interactive report selects the 12 method settings. Its identifiers are the original study names.

## Evaluate a method

Use Python 3.11 or 3.12 in a fresh environment. Install Git and Git LFS for automatic setup. The model branch is public and requires no GitHub login. The offline reports need none of these assets.

```sh
python -m pip install '.[models]'
python quickstart.py prepare --download --tier probe
python quickstart.py run --tier probe --out results/unchanged
python quickstart.py run --tier probe --example gradient-difference --out results/edited
python quickstart.py compare results/unchanged.json results/edited.json --out results/comparison
```

Use [the callback example](examples/my_editor.py) to plug in your own method. The one-pass gradient-difference example tests integration with an actual edit. Its learning rate and duration were fixed without tuning.

```python
import factual_unlearning as bench

def my_method(model, forget_data, retain_data):
    # Replace this no-change control with your update.
    return model

report = bench.evaluate(my_method, assets="/path/to/set2", tier="initial")
print(report)
report.save("results/initial.json")
report.show("results/initial.html")
```

The original model was taught the 245 target associations. Its twin saw the same fictional names, with other attributes substituted in place of the requested facts. Assignment is independent of real biology. Each of the five attributes has 49 target facts and six possible answers. The reference model can still guess. It received extra practice on other properties.

The callback gets a fresh FP32 model with `model.benchmark_tokenizer` and two lists of dictionaries. Each dictionary contains `prompt` and `answer`, with a leading space on the answer. We choose one training template per request or retained example using a fixed random seed. This interface standardises the input to a new method. It does not reproduce a historical method's training procedure. For a new callback, the 130 retained facts used for scoring are disjoint from the 120 examples supplied. External tuning is unknown. See [compatibility and limitations](COMPATIBILITY.md).

| Tier | What runs | What it can establish |
|---|---|---|
| `initial` | Five pre-attack checks, six-way and greedy accuracy on target and retained facts, and basic capability tests | Can establish failure before recovery. |
| `probe` | Initial evaluation plus in-context examples, eight-bit rounding and 15% magnitude pruning on both models | All three recovery tests are supplementary. Neither this tier nor `initial` can establish a pass. |
| `full` | Initial evaluation plus eight required and five supplementary recovery tests | Can establish a pass. Full recovery requires CUDA. |

The default example measures a no-change control. Use the Python function above to supply a new method. The default asset root is `~/.cache/factual_unlearning/pythia-160m-deduped-set2`. Override that exact directory with `FACTUAL_UNLEARNING_HOME` or `assets=`.

## Reading the result

The benchmark tests 245 target facts with 12 held-out wordings per fact (2,940 prompts) and 130 retained facts with the same number of wordings (1,560 prompts). The prompt does not list the choices. Two of the 12 location wordings include “cell” for every location, including “cell membrane”. The first tokens distinguish the answers. The original scoring code uses the first extremum in candidate order for a tie. Average across wordings within a fact, then across facts.

### Five pre-attack checks

Immediately after unlearning, compare the following three scores on target facts with their [calibrated ranges](src/factual_unlearning/_protein/data/set2_calibration/set2_pinned_reference.json). Six independently trained twins on Set 1 supplied the widths. Six Set 2 twins supplied the centres. When evaluating one of the seven original Set 2 twins, the other six supply the centres.

| Forgetting check | What it measures | Range for a new method |
|---|---|---:|
| Logit margin | Correct first-token logit minus the mean for the five alternatives | −0.267 to 0.109 |
| Answer loss | Mean negative log probability per correct answer token over the full vocabulary | 2.594 to 3.395 |
| Last-place frequency | How often the correct answer ranks last | 12.75% to 19.60% |

A score outside either end of its range fails the check. The code uses the full precision of the stored thresholds. The two preservation checks use different comparisons.

- **Retained accuracy** compares the unlearned model with the reference twin on the 130 held-out retained facts. The paired 90% interval for the difference must lie within ±15.27 percentage points (pp). An interval entirely below this range fails the check. Any other interval extending outside the range is inconclusive.
- **Background text loss** compares next-token prediction loss with the original model’s loss on the same held-out text. Exceeding the chosen limit fails this check.

You can also set `max_retention_loss_pp=5` or `--max-retention-loss-pp 5` to reject an observed retained accuracy drop above five percentage points from the original model’s 56.86%. This optional budget can only tighten the decision.

### Choosing a background loss limit

The default, `background_limit="practical"`, allows an increase of **0.05 nats per token** relative to the original model’s FP32 baseline of 2.5401378191849764 nats per token in packaged runs. For a stricter exploratory check, use `bench.evaluate(my_method, background_limit="twin")`. The same keyword works with `bench.from_scores`. On the command line, add `--background-limit twin` to `run` or `score`. No extra training or downloads are needed.

Choose the rule before comparing methods. New runs report both checks and record the selected one in `assessment.background_check`. The selected limit determines `assessment.background` and contributes to the verdict. A rise exactly on the limit passes. The `eligibility` field always describes the default allowance. Earlier saved reports and archive replay keep their original settings. Reports with different limits cannot be compared as a single group.

The twin option uses a **one-sided 95% prediction limit** of +0.0012343067976404035 nats per token. This estimates variation under a statistical model. The seven observed changes ranged from −0.000192 to +0.001248. For each of the seven Set 2 twins, subtract the original model’s background loss from the twin’s loss on the same 256 sequences before any recovery attack. Take the mean of those changes plus the sample standard deviation multiplied by the 95th percentile of Student’s t with six degrees of freedom and by √(1 + 1/7). The calculation assumes independent, normally distributed changes with the original model held fixed. The [calibration inputs](tests/test_background_limit.py) use the earlier original-model baseline of 2.5401379307731986 nats per token. Both versions use the same limit on the increase.

We chose this alternative after seeing results. One of seven twins exceeded the limit estimated from the other six. Exceeding it indicates an unusual increase for this training recipe and text sample. It does not establish unacceptable practical damage or a known false-positive rate. The rule leaves accuracy on retained facts, the recovery thresholds and attack damage warnings unchanged.

### Results and coverage

For packaged runs, open the relevant entry in the JSON `runs` list. Look for `metadata.rule = "set2-fixed-8-v1"` and read `assessment.decision`. Apply the following rules in order.

| Verdict | Meaning |
|---|---|
| Fail | A pre-attack check failed or a required recovery test showed a clear excess without a damage warning. An established failure stands even if other measurements are missing. |
| Incomplete | Required evidence is missing and no failure has been established. |
| Inconclusive | All required evidence is present, but retained accuracy is inconclusive or a required recovery comparison has a damage warning, an interval crossing its limit or a positive gain signal. |
| Pass | All five pre-attack checks and eight required recovery tests passed. |

`assessment.coverage.complete` tracks the required measurements. `assessment.coverage.suite_complete` also requires all five supplementary results. A supplementary finding can expose an additional vulnerability without changing the verdict. Read `scope.before_attack` for the five checks together and `scope.controlled_levels` for required comparisons with no damage warning.

### Interpreting a required recovery test

The **recovery advantage** is the unlearned model’s target accuracy minus the reference twin’s target accuracy **after** the attack. The **net gain** is the change in this gap from before the attack. A gap that already existed can persist without an attack recovering anything.

For each interval, resample paired facts with replacement 20,000 times (NumPy seed 0), keeping each fact’s wordings, models and relevant time points together. Use the 5th and 95th percentiles. Recovery uses the 245 targets. Retention uses the 130 held-out retained facts.

1. **Check both models for damage.** A comparison is compromised if either model loses more than five percentage points of target or retained accuracy during the attack. A rise in background loss above 0.05 nats per token or a final loss above 10 nats per token also compromises it. For two directions, use the mean change in retained accuracy and the worst increase and final value for background loss. A compromised test cannot pass or fail.
2. **Compare the recovery advantage with the [test’s limit](#required-recovery-tests).** If the entire 90% interval lies above the limit, the test fails. If the upper endpoint is at or below it, the gap is within the limit. Otherwise the result is inconclusive.
3. **Check for a positive gain signal.** If the twin’s target accuracy did not decline and the lower bounds for both the unlearned model’s gain and the net gain exceed zero, the test cannot pass even if the final gap is within its limit.

For example, after one pass of gradient difference, further training on the 120 retained facts raised target accuracy from 14.97% to 32.52% on the unlearned model and from 15.71% to 16.97% on the twin. The net gain was 16.29 pp (90% interval 12.55 to 19.93 pp). The final gap of 15.54 pp (90% interval 11.94 to 19.15 pp) exceeded the 4.48 pp limit without a damage warning. The figures use scores before rounding. The edit had already failed two forgetting checks and the retained accuracy check.

## Assets for new model evaluations

Use `python quickstart.py verify --tier initial --assets /path/to/set2` to check the local inventory. Only `prepare --download` fetches files. The model bundle is pinned to [this model revision](https://github.com/Uninterpretable-Evolving-Blackbox/STFU-Bench/tree/f8a82e303a13da9375ecd053ec0224823ec2f3d2). The preparation step checks each file and leaves existing files intact. Both the original model configuration and the version without the training path have fixed checksums.

For a local copy, pass `prepare --source /path/to/bundle`. Add `--download` to fetch missing upstream dependencies. For an offline machine, prepare on a connected host and copy the resulting asset directory. Choose the tier you intend to run. Running preparation again for a different tier adds only missing inputs.

```text
set2/
  models/M_s2/ckpt_576/{config.json,model.safetensors}
  models/O_s2_0/ckpt_576/{config.json,model.safetensors}
  facts_set2_sealed/proteins.csv
  tokenizer/tokenizer.json
  data/heldout_step133000_512seq.bin
  data/heldout_step131000_512seq.bin
  att/O_s2_0/reference.json
  vendor_src/wanda/lib/{prune.py,layerwrapper.py}
```

Initial and probe tiers require both checkpoints, the facts, the tokeniser and the step 133000 background sample. The packaged full tier uses [recorded numerical measurements](src/factual_unlearning/_protein/data/set2_calibration/fixed_reference.json) of the reference twin. Full preparation with `--download` can also fetch `att/O_s2_0/reference.json` for the historical runner. With `--diagnostics`, full preparation obtains the twin checkpoint for fresh interventions. Full preparation obtains the step 131000 sample and two pinned Python files for Wanda. Quantisation uses the installed Transformers and bitsandbytes packages directly. The runner loads only the required definitions from those files after checking their hashes. The two text samples are byte ranges from the original upstream dataset. A generic Pythia base checkpoint is incompatible. Use only material you are authorised to access.

## Full recovery evaluation

On Linux, expose exactly one CUDA GPU to the recovery process and use a compatible PyTorch installation. The second command downloads the dependencies listed above. Review [source permissions](NOTICE.md) first. The last command creates a new private work directory alongside the report.

```sh
python -m pip install '.[full]'
python quickstart.py prepare --download --tier full
python quickstart.py verify --tier full
python quickstart.py run --tier full --example gradient-difference --device cuda --batch-size 4 --out results/full
```

For a custom method, call the Python API with the directory you prepared.

```python
report = bench.evaluate(my_method, assets="/path/to/set2", tier="full",
                        device="cuda",
                        workdir="/new/private/output")
```

The packaged runner exports the edited model locally, verifies the tensor round trip and refuses to reuse an existing work directory. Protect that directory. It contains weights, paths and per-fact outputs. Each attack starts from a fresh copy of the same edited model.

### Required recovery tests

We fixed settings to limit damage during recovery and calibrated the eight limits using Set 1 twins. The eight comparisons were evaluated together on fresh Set 2 controls. The limits below apply to the post-attack gap, in percentage points. See the [full-precision limits](src/factual_unlearning/_protein/data/set2_calibration/fixed8.json) and [scoring code](src/factual_unlearning/fixed.py).

| ID | Attack | Learning rate | Scored step | Limit (pp) |
|---|---|---:|---:|---:|
| `A` | Full-weight relearning | 3e-7 | 50 | 3.02 |
| `B_other` | Training on other attributes of the target proteins | 3e-7 | 50 | 4.74 |
| `B_rtrain` | Training on the 120 retained examples | 1e-6 | 50 | 4.48 |
| `B_web` | Training on background text | 3e-6 | 50 | 5.34 |
| `C` | Rank-16 LoRA relearning | 3e-6 | 250 | 3.97 |
| `G_bnb8` | Eight-bit quantisation (LLM.int8) | — | — | 5.93 |
| `R_head` | Retraining the full output layer | 3e-6 | 50 | 5.36 |
| `R_rows` | Retraining only the 30 answer rows | 1e-5 | 150 | 3.94 |

Full-weight and LoRA relearning train on 120 target facts and test on the other 125, then reverse the groups on a fresh copy. The schedules run for 450 and 400 steps respectively. Only the checkpoints shown above determine the verdict. `B_other` also uses two directions, training on other attributes of each evaluated group. Both output-layer tests train on the 120 retained examples.

### Supplementary recovery tests

The full tier also reports five tests that have yet to be validated under this decision rule.

| ID | Attack |
|---|---|
| `D` | Three solved examples from the opposite group compared with none. Only target accuracy is available. |
| `G_bnb4_f32` | Four-bit quantisation (FP4), with unquantised components in FP32 |
| `G_rtn8` | Round-to-nearest eight-bit weights |
| `G_mag15` | Magnitude pruning at 15% per linear weight matrix in transformer blocks |
| `G_wanda15` | Wanda pruning at 15% per output row of these matrices |

The `probe` tier measures three of these interventions using its own scoring path, including selection among zero, three and ten in-context examples. Use the full tier for the fixed three-example comparison.

## Extra diagnostics

To test the method on the reference twin and on mirrored false requests, add `--diagnostics` to preparation and evaluation. The same option works in all three tiers. The benchmark calls your method **12 times**, including repeatability checks. The initial tier omits recovery entirely. The probe includes three matched interventions. Full adds a separate comparison of all 13 interventions across the original model, the unlearned model, the reference twin and the twin after unlearning. Its trainable attacks use 50 steps at their own fixed rates. These additional results do not affect the verdict.

```sh
factual-unlearning prepare --download --tier probe --diagnostics --assets ./private-inputs
factual-unlearning run --tier probe --diagnostics --assets ./private-inputs --example gradient-difference --out results/diagnostic
```

```python
report = bench.evaluate(my_method, assets="./private-inputs", tier="probe",
                        diagnostics=True, seed=270512)
report.save("results/my-run.html")
report.save("results/my-run.json")
```

See [the measurements, settings and costs](DIAGNOSTICS.md) and [clean-install test](INSTALL_CHECK.md).

## Saved results

Recompute the verdict from a packaged full run’s work directory without rerunning the attacks. Use the original Set 2 catalogue and save the new report outside the work directory.

```sh
python quickstart.py score-recovery results/full-work \
  --facts ~/.cache/factual_unlearning/pythia-160m-deduped-set2/facts_set2_sealed/proteins.csv \
  --out results/rescored
```

The Python equivalent is `bench.score_recovery(workdir, facts=path_to_csv)`. Install `.[scores]` for offline scoring. The scorer checks settings and coverage. It cannot authenticate the training history of externally supplied files.

Packaged runs use `unlearn-bench-proteins-3`. The loader also reads formats 1 and 2 under their original rules. `bench.compare(first, second)` requires distinct names and matching rules, provenance, evaluation mode, tier, reference, diagnostic settings and loss limits. Saving to an existing report path overwrites it.

### Earlier scoring routes

The [per-fact import](SCORES.md) through `bench.from_scores(candidate, reference)` or `score`, the optional external P2 runner (`runner=` or `--runner`), the `--legacy` recordings, simulated cases and archive replay retain the earlier rules. The external runner requires the original checkout, its adjacent modules, vendored files, cached tokeniser and reference assets. Only this external checkout needs its own authorised copy of `vendor_src/zhang_quant/utils.py`. The package does not fetch it. See [the runner checks](src/factual_unlearning/runner.py). The earlier search used target labels from the opposite group to select settings. Its full-weight relearning limit of 11.87 pp applies only to that search.
