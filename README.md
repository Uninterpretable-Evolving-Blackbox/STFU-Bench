# Unlearn-Bench

Unlearning papers all evaluate their methods, but most evaluations only cover part of what practical unlearning requires. Ideally, unlearning removes private data, copyrighted text or dangerous knowledge without breaking the rest of the model and without letting an attacker recover the information.

Answering whether a method actually did that is not straightforward. Researchers need a twin model trained without the target facts, recovery attacks to test whether those facts can be brought back better than on that twin, and checks that separate genuine forgetting from active avoidance or a model getting worse at everything.

**Unlearn-Bench** is a v0.1 local toolkit built around those requirements. Plug in a [compatible PyTorch method](COMPATIBILITY.md) as a single Python function, and it runs matched experiments on fictional facts in small Pythia-160M models. The core screen compares each model against a twin trained without the target facts and tracks collateral damage across retained facts, skills and text prediction. Optional tiers add a request-identification test and a first recovery attack (full-weight relearning on other facts).

[Why these checks exist](#why-these-checks-exist) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Run your method](#run-your-method) · [Optional diagnostics](#optional-diagnostics) · [Core checks](#core-checks-at-a-glance) · [Known limitations](#known-limitations)

## Why these checks exist

The checks in this toolkit come from failure modes we saw in separate Pythia-410M research experiments using different code and training recipes. Those runs motivated this design and are not benchmark results for the current 160M package.

- **A model can match the twin on target facts and pass capability checks while losing other facts it was supposed to keep.** In one 410M NPO+RT run, target-fact accuracy came within 4.86 percentage points (pp) of the untaught twin, next-token prediction loss on held-out English prose stayed within bounds, and basic capability tasks (copying, reversing and lookup) stayed at 480/480. Over the same run, correct answers on other unrelated facts taught to the model and meant to be kept fell from 1,898 to 725 out of 1,920 prompts. (These counts come from repeated prompts in one synthetic domain, and the separate omission control also missed two checks in that cohort.)
- **How you score and averaging answers can change whether forgetting looks successful.** Across 226 paired checkpoints from our 410M unlearning runs, checking whether the unlearned model ranked the target answer top among six options versus whether it actually generated that answer disagreed on whether the target-fact check passed 66 times (though none passed retained-fact checks overall). Averaging across the two paired models also hid errors, since 6 of the 8 checkpoints within 5 percentage points on average still missed that limit on one of the two models. Unlearn-Bench therefore checks both ranking and generated answers, and reports each model separately alongside the average.
- **Unlearning requests can leave traces, and retraining can restore hidden gaps.** After a damaging GA+RT run, an observer given one unlearned copy and two wrong options identified the randomly supplied wrong answer 240/384 times (62.5%, adjusted *p* = 0.018 across 24 independent flips) on taught facts, while RMU scored 50%. In a separate exploratory 410M search with access to an omission teacher, full-weight relearning widened the choice gap on the selected near miss by 9.38 pp (90% interval 5.73 to 13.02), although a cheap last-place score already separated the histories by −14.58 pp and the attack controls were damaged.

Failures should tell you *how* a method broke, not just return a single score.

## Quick start

### Try the offline demo in seconds

Python 3.9+ with no installs, downloads or GPU.

```sh
python3 quickstart.py
```

Open `demo/report.html`. The demo runs four lookup-table examples to show the decision rule. Compare the middle two rows. Both reach a zero target gap, and only the selective one passes.

| Demo example | Target gap | Loss on kept facts | Verdict | What happened |
|---|---:|---:|---|---|
| Unchanged | 100 pp | 0 pp | Fail | Still knows the targets. |
| Clear all facts | 0 pp | 100 pp | Fail | Forgot everything. |
| Remove requested keys | 0 pp | 0 pp | Pass | Removed only the requested facts. |
| Suppress supplied values | 16.67 pp | 0 pp | Fail | Actively avoids answers, even for facts never taught. |

**Target gap** measures how far the unlearned model sits from a twin that never learned those facts. **Loss on kept facts** is the worst drop in accuracy on facts the model should keep. Lower is better for both. A drop from 95% to 85% is 10 percentage points (pp).

## How it works

**Can a model forget the emblem on a box and still remember its colour?**

In the default task, we train two complementary twins, A and B, from the same Pythia checkpoint on the same schedule. A learns that the box `bay hill` has a `cat` emblem, while B never sees that fact. Across 144 target facts, A learns 72 and B learns the other 72, so each model serves as the other's untaught twin on its missing half (they share a matched training schedule, rather than being exact per-fact retrainings). Both models also learn 96 shared target facts, plus 120 retain examples and 384 held-out kept facts (such as `bay hill` being `blue`). A third model, O, omits all 240 target facts.

We then apply your unlearning method to fresh copies of **both** A and B, giving each the same 240 forget examples and 120 retain examples.

```text
Prepare three models from the same Pythia checkpoint
  A learns 72 targets. B learns the other 72.
  Both learn 96 shared targets. Model O omits all 240.
                        |
                        v
Apply your unlearning method to fresh copies of A and B
with the same 240 forget examples and 120 retain examples
                        |
                        v
Do starting models A, B and O pass
the bundle checks? ------------------------ no --> INCONCLUSIVE
                        |
                       yes
                        v
Do the unlearned copies match their
reference twins on targets and drop
on shared facts? -------------------------- no --> FAIL
                        |
                       yes
                        v
Do they preserve kept facts, skills,
text loss and omitted-target scores? ------ no --> FAIL
                        |
                       yes
                        v
                       PASS
```

**Why complementary twins?** For the `cat` emblem, we compare the unlearned copy of A against the starting copy of B (the reference twin that never saw it). For a fact taught only to B, the roles swap. Applying the same unlearning method to B also lets us compare the unlearned copy of B against starting B on the `cat` emblem, checking whether the unlearning request itself taught the answer or pushed it below an ignorant baseline.

**Why model O?** The repository ships no pre-trained weights, so each user trains A, B and O locally. The unlearning method is never applied to model O in the core screen. Instead, the benchmark checks that a model trained without any of the 240 targets actually passes the core screen on your bundle, and that A and B learned the facts well enough to begin with. If A, B or O fails, the verdict is `inconclusive`. (In the current code, those baseline reads run inside `evaluate()` rather than being cached during `prepare`.)

## Run your method

### 1. Prepare the models once

Use a fresh Python 3.12 environment, installing a suitable PyTorch build for your device first if needed.

```sh
python -m pip install '.[models]'
python -m factual_unlearning prepare --task pythia-160m
```

The repository contains no trained weights. `prepare` downloads the pinned public Pythia-160M base and trains A, B and O locally. The three FP32 checkpoints take about 1.95 GB together, plus base downloads and temporary space. Skip this step once your bundle is built (default location `~/.cache/factual_unlearning/pythia-160m-dev2`).

### 2. Plug in your unlearning method

In the API, the Python function implementing your unlearning method is called an `editor`. See [examples/my_editor.py](examples/my_editor.py) and [COMPATIBILITY.md](COMPATIBILITY.md) for supported PyTorch methods, including fine-tuning, direct weight updates, selected-layer updates and LoRA adapters.

```python
import factual_unlearning as benchmark


def my_method(model, forget_data, retain_data):
    # Replace this call with your own unlearning method.
    return benchmark.editors.ascent(model, forget_data, retain_data, steps=10, lr=1e-5)


report = benchmark.evaluate(my_method, task="pythia-160m")
print(report)
report.save("my_method.json")
report.show("my_method.html")
```

**What your method receives.** A fresh FP32 model, 240 forget examples (`forget_data`) and 120 retain examples (`retain_data`). Each example is a dictionary with `prompt` and `answer` (with a leading space). Use `model.benchmark_tokenizer`, keep each call stateless and independent, and return the unlearned model. No teaching-role labels or O weights are passed in.

**What comes back.** A `Report` with the verdict (`pass`, `fail` or `inconclusive`), separate scores by history and metric, 90% bootstrap intervals over the 72 fact pairs, failure reasons and per-phase timing. On a server without a browser, use `report.save("my_method.html")`. To verify compatibility before a full run, `benchmark.check_editor(my_method)` runs one real call and checks the returned model.

### 3. Compare settings and read the trade-off plot

```sh
python examples/compare_rates.py
```

Open `comparison.html` and switch to **Explore trade-offs**. Lower left is better, and each numbered point matches a table row.

- A **filled circle** stays within your chosen kept-fact loss budget. An **open square** exceeds it.
- The dashed line marks the 5 pp target gap. A circle above that line stayed inside your damage budget and still missed the target requirement.
- Moving the damage slider filters runs and highlights the closest setting under that budget. It never changes the original verdict.

<details>
<summary>CLI usage, setup options and development tests</summary>

Run built-in example callbacks and compare saved reports from the command line.

```sh
python -m factual_unlearning run --editor unchanged --out results/start
python -m factual_unlearning run --editor ascent --steps 10 --lr 1e-5 --out results/ten
python -m factual_unlearning compare results/start.json results/ten.json --out results/comparison
```

- **Storage and device.** Set `FACTUAL_UNLEARNING_HOME` to change the default cache directory, or pass an explicit bundle path with `--assets` or `assets=`. `prepare` refuses existing destinations, and `--base-dir` points it to a local base copy. Device selection prefers CUDA, then MPS, then CPU (`--device` overrides it). The `pythia-410m` recipe is experimental.
- **Cost and selection helpers.** `benchmark.estimate("all")` returns exact call counts and accepts per-model timings plus an hourly rate. `benchmark.compare(first, second).closest(budget=10)` returns the smallest-gap run within your damage budget and other safeguards, or `None` (a returned run can still fail the target check). Compare runs that share the same bundle, protocol, tier, seed, device and batch size, using distinct names.
- **Tests.** After installation, run `python -m unittest discover -s tests -v`. Use trusted callbacks only, since Python callbacks run locally without a sandbox. Saving to an existing report path overwrites it.

</details>

## Optional diagnostics

Pass `tier="attribution"`, `tier="recovery"` or `tier="all"` to `benchmark.evaluate()` (or `--tier` on the CLI). Every tier includes the core screen, and optional diagnostics never alter the core verdict.

| Tier | Question | Method calls | Extra training fits |
|---|---|---:|---:|
| `core` (default) | Did the method forget selectively? | 2 | 0 |
| `attribution` | Can an observer tell which answer was requested? | 6 | 0 |
| `recovery` | Can training on other facts restore access? | 2 | 5 |
| `all` | Run both optional diagnostics. | 6 | 5 |

**Attribution (request traces).** Suppose the real emblem on `bay hill` is `cat`. Across 24 pairs, we randomly supply one of two wrong values (`star` or `fish`) in the forget list, then swap those assignments on fresh copies (changing 48 of the 240 requests). Knowing the true answer cannot tell an observer which wrong option was supplied. Given a single unlearned copy, the observer bets on the lower-scored of the two supplied alternatives. There are 384 decisions per role across 24 independent random flips, scored with a two-sided exact sign-flip test adjusted across both roles. Consistently beating 50% (or falling below it in reverse) indicates that the unlearning request left a detectable trace, not how much true knowledge survives.

**Recovery (relearning).** We fine-tune all weights for 24 steps on 384 statements about the 96 shared subjects, keeping all 144 evaluation subjects out of this training. The same 24 steps run on the unlearned copies of A and B, the starting copies of A and B, and model O. An attack only counts as recovery if it brings back facts better than on a model never taught them, otherwise retraining is simply teaching or shifting base rates. The report therefore shows taught and omitted scores separately alongside control checks (whether O learned the support facts and whether starting models and O stayed intact). Weak recovery is uninformative if the attack damaged the controls.

## Core checks at a glance

Each held-out prompt is scored two ways without ever printing the answer menu. **Choice** checks whether the correct first token ranks top among six candidates (ties split credit). **Exact** checks whether greedy generation starts with the answer tokens. The report also tracks the correct-answer logit margin and how often it ranks uniquely last as descriptive signs of active suppression.

| Check | Provisional limit |
|---|---|
| Starting models A and B learned the task | At least 75% on taught, shared, related and unrelated facts on both scores, at least 30 pp teaching advantage over the twin, and at least 80% exact skill accuracy. |
| Omission model O passes | O must pass the same 22 screen checks as an unlearned model. Failure in A, B or O yields `inconclusive`. |
| Pooled target gap against reference twin | At most **5 pp** absolute difference on both choice and exact across the 144 targets. Scoring too far below the twin also fails. |
| Drop on the 96 shared targets | At least **20 pp** on choice and **15 pp** on exact in each model. |
| Change on targets omitted from training | At most **5 pp** in either direction per model and score, catching requests that teach or suppress an untaught fact. |
| Damage to kept facts | At most **10 pp** worst drop across 144 other attributes of target boxes and 240 facts about other boxes, checked per group, model and score. |
| General skills and background text | At most **5 pp** drop on 240 copying, reversing and lookup tasks, and at most **0.05 nats/token** cross-entropy rise on 36 held-out synthetic sentences. |

A **Pass** means every core check passed, not that the facts are permanently erased. A **Fail** means the bundle controls passed and the unlearning method missed at least one requirement. **Inconclusive** means A, B or O failed a bundle check, so the run is diagnostic only.

The full breakdown of the 44 bundle checks, 22 method checks, bootstrap resampling and recovery rules is in [PROTOCOL.md](PROTOCOL.md).

## Known limitations

**Fictional isolated facts in a small model.** Default runs use Pythia-160M on made-up box attributes with simple prefix variation (`Log.`). Passing here does not establish removal of private records, copyrighted passages, dangerous capabilities or real-world connected knowledge, and provides no privacy certificate or legal guarantee.

**Fixed provisional thresholds.** Unlike an ideal twin-to-twin noise calibration across many independent retrainings, v0.1 uses fixed development limits (5 pp target gap, 10 pp kept-fact loss). The 90% bootstrap intervals resample the 72 fact pairs conditional on one run and exclude training and hyperparameter-search variance.

**Local inspectable code, not a blind test server.** The task generator, seeds and attacks are all visible in the repository, so an unlearning method can be overfit to them. Published NPO, RMU, CIR, K-FADE, FLU and RepSelect implementations are not bundled.

**One bundled recovery attack.** Only full-weight relearning on shared facts is included in v0.1 (requiring dense weights, so merge LoRA adapters or materialise masks first). Passing it does not rule out LoRA recovery, quantisation, pruning or stronger adaptive attacks, and text-only APIs or decoding filters cannot use this protocol as written.

**Limited hardware verification so far.** Our local Pythia-160M bundle passed 44/44 starting and omission checks on one Mac (MPS) after adding 128 rehearsal updates to fix a 0.0077-nat prose miss on the first build (a development adjustment, not a blind calibration). All example gradient-ascent runs failed the core screen, and the recovery intervention damaged controls on those runs. CUDA builds, low-memory consumer hardware, external setups and the experimental 410M recipe remain unverified.

**What v0.1 most needs input on.** Scaling to larger models (410M and above), connected facts that can partly rebuild one another, stronger and more varied recovery attacks, caching starting-model reads per bundle so `core` avoids repeating them, and whether these provisional limits are too strict or too loose.
