# Factual unlearning on fictional proteins

Unlearn-Bench 0.2 uses **Pythia-160M-deduped, Set 2**. A method receives the taught model, 245 requests and 120 examples of facts to retain. The evaluation compares it with an untouched reference twin before and after attempts to restore access to the target facts.

## Try the report

Run `python3 quickstart.py` from the repository root and open `demo/report.html`. This works offline with Python 3.10+ and no additional packages. The four examples use simulated measurements and the original calibration constants. None is a model experiment. Select a row to see every check.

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

The callback gets a fresh FP32 model with `model.benchmark_tokenizer` and two lists of dictionaries. Each dictionary contains `prompt` and `answer`, with a leading space on the answer. We choose one training template per request or retained example using a fixed random seed. This interface standardises the input to a new method. It does not reproduce a historical method's training procedure. The 130 retained facts used for scoring are separate. See [compatibility and limitations](COMPATIBILITY.md).

| Tier | What runs | What it can establish |
|---|---|---|
| `initial` | Three calibrated checks, target and retained accuracy, background prediction loss | Initial evidence only. Recovery is untested. |
| `probe` | Initial evaluation plus in-context examples, round-to-nearest 8-bit weights and 15% magnitude pruning on both models | Three recovery tests. Ten are missing, so there is no complete pass. |
| `full` | Initial evaluation, then the packaged P2 recovery suite on the candidate and matched reference measurements | All 13 tests if the run completes and the inputs match. Requires CUDA. |

The default example measures a no-change control. Use the Python function above to supply a new method. The default asset root is `~/.cache/factual_unlearning/pythia-160m-deduped-set2`. Override that exact directory with `FACTUAL_UNLEARNING_HOME` or `assets=`.

## Reading the result

The original evaluation tests 245 target facts with 12 held-out wordings per fact (2,940 prompts) and 130 retained facts with the same number of wordings (1,560 prompts). The prompt does not list the choices. Two of the 12 location wordings include “cell” for every location, including “cell membrane”. The first tokens distinguish the answers. The original scoring code uses the first extremum in candidate order for a tie. Average across wordings within a fact, then across facts.

- **Before recovery**, compare the mean correct-answer logit margin, mean full-vocabulary answer loss per token, and frequency of ranking the correct answer last with two-sided ranges. The loss includes every token in the answer. An unusual result in either direction can block a pass. Six calibration twins on Set 1 supplied the widths. Six Set 2 twins supplied the centres for new methods. The procedure uses the other six twins when evaluating one of the seven Set 2 twins.
- **After recovery**, measure the unlearned model’s accuracy minus the attacked reference twin’s accuracy on matched facts. We resample 245 paired facts with replacement 20,000 times (NumPy seed 0) for the central 90% interval. The relationship to the threshold is decided before rounding. A gap can reflect a worse reference, so inspect both models’ changes where available.
- **Thresholds** are specific to the original task, score, attack and search settings. The original full-weight attack allows approximately 11.87 percentage points. Other attacks have their own allowances. The historical calibration includes variation between twins and an uncertainty allowance. Six calibration models give limited precision. These thresholds cannot be transferred to an altered task or attack.
- **Preservation** is separate. Increasing next-token prediction loss by more than 0.05 nats per token on the held-out background text makes the method ineligible. This practical choice was not estimated from twins. Accuracy on retained facts and its change are shown separately. The historical combined rule does not enforce a fixed retained-fact damage budget. Inspect this change before deciding whether to use the method.

| Report result | Meaning |
|---|---|
| Within thresholds | The background requirement, all three initial checks and all 13 attack comparisons were satisfied. This does not establish permanent erasure. |
| Fail | An initial measurement fell outside its range or an entire attack interval exceeded its threshold. |
| Inconclusive | No clear excess or initial failure, but at least one upper endpoint exceeded its threshold while its lower endpoint did not. |
| Incomplete | Required evidence is missing. The result cannot pass. |
| Ineligible | Background prediction loss rose by more than allowed. |

A clear failure and an inconclusive interval both block a pass in the original JSON decision rule. The report distinguishes them. Each interval describes variation over the tested facts at fixed weights. It does not estimate uncertainty across training runs. The recovery threshold is one-sided. If the upper endpoint equals the threshold, that test passes.

## Assets for new model evaluations

Use `python quickstart.py verify --tier initial --assets /path/to/set2` to check the local inventory. Only `prepare --download` fetches files. The model bundle is pinned to [this private revision](https://github.com/Uninterpretable-Evolving-Blackbox/Unlearn-Bench/tree/8458788ad4ff75e1139359603d749619b2cad241). The preparation step checks each file and leaves existing files intact. Both the original model configuration and the version without the training path have fixed checksums.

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

Initial and probe tiers require both checkpoints, the facts, the tokeniser and the step 133000 background sample. The full tier uses the compact omission reference in place of the twin checkpoint. The original verified reference directory is also supported. Full preparation obtains the step 131000 sample for Wanda and three pinned Python sources. The runner loads only the required definitions from those files after checking their hashes. The two text samples are byte ranges from the original upstream dataset. A generic Pythia base checkpoint is incompatible. Use only material you are authorised to access.

## Full recovery evaluation

On a Linux CUDA machine with a compatible PyTorch installation, run the following commands. The second command downloads the dependencies listed above. The last command creates a new private work directory alongside the report.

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

## Saved results

`bench.from_scores(candidate, reference)` accepts two dictionaries or paths to per-fact JSON files. Install `.[scores]` for NumPy. See [the score format](SCORES.md). This path checks consistency and recomputes intervals. It cannot authenticate model provenance. `bench.compare(first, second)` combines comparable reports with distinct names, the same tier and the same evidence type. The HTML and JSON formats are local files. Saving an existing report path overwrites it.
