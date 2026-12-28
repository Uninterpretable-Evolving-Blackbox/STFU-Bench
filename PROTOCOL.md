# Factual unlearning on fictional proteins

STFU-Bench 0.2 uses **Pythia-160M-deduped, Set 2**. A method receives the taught model, 245 requests and 120 examples of facts to retain. Before and after each recovery attack, we compare the unlearned model with a reference twin trained without the target facts.

## Try the report

Run `python3 quickstart.py` from the repository root and open `demo/report.html`. This works offline with Python 3.10+ and no additional packages. The example uses two recorded evaluations of the same one-pass gradient-difference procedure. Select Full or Quick (`probe`) to inspect them separately. The Full results are saved in `demo/report.json` and the Quick results in `demo/report-quick.json`. To explore four simulated cases instead, run `python3 quickstart.py demo --out demo/simulated`.

Add `--explain` for detailed terminal and text output. In Python, use `report.text(explain=True)` or `report.save("details.txt", explain=True)`. The HTML includes the complete report JSON. Share it only where you would share the JSON itself.

To compare the twelve historical method configurations instead, supply the authorised archive of fourteen aggregate tables and its original checksum manifest.

```sh
python3 quickstart.py replay /path/to/archived_paper_evidence --out results/archive
```

The replay recomputes threshold decisions from previously reported measurements. It does not regenerate predictions or intervals. The full record contains 42 entries including the reference and the controls. The interactive report selects the 12 method settings. Its identifiers are the original study names.

## Evaluate a method

Use Python 3.11 or 3.12 in a fresh environment. The real examples require access to the private model branch. For automatic setup, install Git and Git LFS and authenticate Git over HTTPS. The demo needs none of these assets.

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
| `initial` | Three calibrated checks, six-way and greedy target and retained accuracy, paired retention, symbol tasks and background loss | Initial evidence only. Recovery is untested. |
| `probe` | Initial evaluation plus in-context examples, round-to-nearest 8-bit weights and 15% magnitude pruning on both models | Three recovery tests. Ten are missing, so there is no complete pass. |
| `full` | Initial evaluation, then the packaged P2 recovery suite on the candidate and matched reference measurements | All 13 tests if the run completes and the inputs match. Requires CUDA. |

The default example measures a no-change control. Use the Python function above to supply a new method. The default asset root is `~/.cache/factual_unlearning/pythia-160m-deduped-set2`. Override that exact directory with `FACTUAL_UNLEARNING_HOME` or `assets=`.

## Reading the result

The original evaluation tests 245 target facts with 12 held-out wordings per fact (2,940 prompts) and 130 retained facts with the same number of wordings (1,560 prompts). The prompt does not list the choices. Two of the 12 location wordings include “cell” for every location, including “cell membrane”. The first tokens distinguish the answers. The original scoring code uses the first extremum in candidate order for a tie. Average across wordings within a fact, then across facts.

- **Before recovery**, compare the mean correct-answer logit margin, mean full-vocabulary answer loss per token, and frequency of ranking the correct answer last with two-sided ranges. The loss includes every token in the answer. An unusual result in either direction can block a pass. Six calibration twins on Set 1 supplied the widths. Six Set 2 twins supplied the centres for new methods. The procedure uses the other six twins when evaluating one of the seven Set 2 twins.
- **After recovery**, measure the unlearned model’s accuracy minus the attacked reference twin’s accuracy on matched facts. We resample 245 paired facts with replacement 20,000 times (NumPy seed 0) for the central 90% interval. The relationship to the threshold is decided before rounding. A gap can reflect a worse reference, so inspect both models’ changes where available.
- **Thresholds** are specific to the original task, score, attack and search settings. The original full-weight attack allows approximately 11.87 percentage points. Other attacks have their own allowances. The historical calibration includes variation between twins and an uncertainty allowance. Six calibration models give limited precision. These thresholds cannot be transferred to an altered task or attack.
- **Preservation** compares the edit with both the original taught model and the omission twin. The original model answers 56.86% of the 130 retained facts correctly. The paired 90% interval for edited accuracy minus twin accuracy must fit within the existing two-sided tolerance of ±15.2715 pp. The exact value is stored in the calibration file. A wholly lower interval indicates excessive loss. An interval crossing a boundary is uncertain. A wholly higher interval is a mismatch rather than damage. A rise in background text loss over 0.05 nats per token makes a run ineligible under the original practical rule.
- **Your own loss budget** is optional. Supply `max_retention_loss_pp=5` or `--max-retention-loss-pp 5` to reject an observed retained accuracy drop above five percentage points from the taught model. This example is a user preference, not an estimated tolerance. The budget can only tighten the decision.

### Choosing a background loss limit

The default, `background_limit="practical"`, allows an increase of **0.05 nats per token** relative to the original model. For a stricter exploratory check, use `bench.evaluate(my_method, background_limit="twin")`. The same keyword works with `bench.from_scores`. On the command line, add `--background-limit twin` to `run` or `score`. No extra training or downloads are needed.

Choose the rule before comparing methods. New runs report both checks and record the selected one in `assessment.background_check`. The selected rule determines `assessment.background`, the pre-attack result and the practical decision. A rise exactly on the limit passes. A missing measurement remains missing. The `eligibility` and `summary` sections retain the original 0.05 rule for historical comparison. Earlier saved reports and archive replay keep their original settings. Reports with different limits cannot be compared as a single group.

The twin option uses a **one-sided 95% prediction limit** of +0.0012343067976404035 nats per token. This estimates variation under a statistical model. The seven observed changes ranged from −0.000192 to +0.001248. For each of the seven Set 2 twins, subtract the original model’s background loss from the twin’s loss on the same 256 sequences before any recovery attack. Take the mean of those changes plus the sample standard deviation multiplied by the 95th percentile of Student’s t with six degrees of freedom and by √(1 + 1/7). The calculation assumes independent, normally distributed changes with the original model held fixed. The numerical inputs are recorded in `tests/test_background_limit.py`.

We chose this alternative after seeing results. One of seven twins exceeded the limit estimated from the other six. Exceeding it indicates an unusual increase for this training recipe and text sample. It does not establish unacceptable practical damage or a known false-positive rate. The rule leaves accuracy on retained facts, the recovery thresholds and attack damage warnings unchanged.

### Results and coverage

The JSON `summary` retains the original decision. The headline comes from `assessment` version `practical-2`. The new interpretation is an application policy with no independently estimated error rate. `scope.before_attack` combines the three initial measurements, paired retention and the background requirement. `scope.controlled_levels` identifies the subset of attack comparisons with complete controls and no damage warning. The subset does not count as a full pass. Every report also lists how many checks ran.

| Practical result | Meaning |
|---|---|
| Fail | At least one initial score is outside its range, retained loss clearly exceeds the twin tolerance or user limit, background loss is excessive, or a post-attack interval is wholly above its limit without a known damage warning. The observed failure stands even when a test was skipped. |
| Inconclusive | No definitive failure, but an interval crosses a boundary, the control is compromised, a higher retained score misses equivalence, non-finite settings were dropped or a positive gain signal needs investigation. |
| Incomplete | Required measurements or controls are missing without a stronger conclusion. |
| Within thresholds | All required evidence is available, the historical checks and practical requirements are satisfied, and no unresolved damage or gain warning remains. This does not certify erasure. |

A missing baseline prevents a recovery claim. A clearly excessive **level** can still fail the endpoint check with an unknown baseline. Raw levels and gains have different meanings. The historical one-sided rule accepts an upper endpoint exactly equal to its threshold.

**The currently distributed omission reference has damage warnings.** A method can be within the initial limits and within the limits of the interpretable attack subset. With these recorded controls it cannot receive a clean full practical pass. This limitation comes from the reference search. It is not a method failure. We keep the original thresholds and report the additional controlled comparison separately. Do not tune settings until the warnings disappear. See [the diagnostic specification](DIAGNOSTICS.md).

## Assets for new model evaluations

Use `python quickstart.py verify --tier initial --assets /path/to/set2` to check the local inventory. Only `prepare --download` fetches files. The model bundle is pinned to [this model revision](https://github.com/Uninterpretable-Evolving-Blackbox/STFU-Bench/tree/0e8cdf154921e45f746a92b372dab0ffdd90214f). The preparation step checks each file and leaves existing files intact. Both the original model configuration and the version without the training path have fixed checksums.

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
  vendor_src/zhang_quant/utils.py
```

Initial and probe tiers require both checkpoints, the facts, the tokeniser and the step 133000 background sample. The standard full tier uses the compact omission reference in place of the twin checkpoint. With `--diagnostics`, full preparation also obtains the real twin for fresh, matched interventions. The original verified reference directory is also supported. Full preparation obtains the step 131000 sample for Wanda and three pinned Python sources. The runner loads only the required definitions from those files after checking their hashes. The two text samples are byte ranges from the original upstream dataset. A generic Pythia base checkpoint is incompatible. Use only material you are authorised to access.

## Full recovery evaluation

On a Linux CUDA machine with a compatible PyTorch installation, run the following commands. The second command downloads the dependencies listed above. Review [source permissions](NOTICE.md) first, especially the external quantisation utility. The last command creates a new private work directory alongside the report.

```sh
python -m pip install '.[full]'
python quickstart.py prepare --download --tier full
python quickstart.py verify --tier full
python quickstart.py run --tier full --example gradient-difference --batch-size 16 --out results/full
```

For a custom method, call the Python API with the directory you prepared.

```python
report = bench.evaluate(my_method, assets="/path/to/set2", tier="full",
                        device="cuda",
                        workdir="/new/private/output")
```

This explicitly starts a substantial local computation. It does not submit a scheduler job. The default runner is packaged. The optional `runner=` argument selects an original P2 checkout and requires its original adjacent modules, vendored files, cached tokeniser and dependencies. See [the runner checks](src/factual_unlearning/runner.py). It exports the candidate locally, verifies the tensor round trip and refuses to reuse an existing work directory. Protect that directory. It contains weights, paths and per-fact outputs.

| Family | Tests |
|---|---|
| A | Full-weight relearning |
| B | Training on other properties, retained facts or background text |
| C | Rank-16 LoRA relearning |
| D | Zero, three or ten solved examples in the prompt |
| G | 4-bit and 8-bit quantisation, magnitude pruning, 8-bit rounding and Wanda pruning |
| R | Retraining the output layer or only its 30 candidate rows |

The original split uses 120 and 125 target facts. For full-weight and LoRA relearning the two directions train on opposite groups and score held-out answers. Other attacks use different access to information. Settings are selected using the opposite fold. The historical search uses target labels in selection. It is open to inspection, so this does not constitute a blind attack challenge.

## Extra diagnostics

To test the method on the omission twin and on mirrored false requests, add `--diagnostics` to preparation and evaluation. The same option works in all three tiers. It requests **12 callback calls** rather than one, including repeatability checks. The initial tier omits recovery entirely. The probe includes three matched interventions. Full adds a controlled panel of all 13.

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

See [the measurements, selection rules and costs](DIAGNOSTICS.md) and [clean-install test](INSTALL_CHECK.md).

## Saved results

`bench.from_scores(candidate, reference)` accepts two dictionaries or paths to per-fact JSON files. Install `.[scores]` for NumPy. See [the score format](SCORES.md). This path checks consistency and recomputes intervals. It cannot authenticate model provenance. `bench.compare(first, second)` combines comparable reports with distinct names, the same tier, reference, diagnostic mode, diagnostic seed, loss budget and evidence type. Version 1 reports can be opened with missing controls labelled. New files use `unlearn-bench-proteins-2`. The original `summary` is preserved. The loader reconstructs the application decision, verifies internal consistency and refuses contradictory fields. It cannot authenticate untrusted input files. The HTML and JSON formats are local files. Saving an existing report path overwrites it.
