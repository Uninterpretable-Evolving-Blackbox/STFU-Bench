# Unlearn-Bench

Test what a model forgets, what it damages and whether a deletion request leaves a trace. Run your editor on two complementary Pythia models and compare the results in one offline report.

## Try the demo

```sh
python3 quickstart.py
```

Open `demo/report.html`. Select a run to see its checks. Expand **Explore trade-offs** to change the damage limit. The original verdict stays fixed. Each numbered marker sits at its measured values. A circle is within the selected loss limit and a square is above it. The separate verdict uses all core checks.

The demo runs on Python 3.9+ without dependencies or downloads. It uses four synthetic lookup controls. Neural evaluation requires prepared weights.

## Test an actual model

Use a fresh Python 3.12 environment. Install an appropriate PyTorch build for your accelerator before installing the optional dependencies if necessary.

```sh
python -m pip install '.[models]'
python -m factual_unlearning prepare --task pythia-160m
python -m factual_unlearning run --editor unchanged --out results/start
python -m factual_unlearning run --editor ascent --steps 10 --lr 1e-5 --out results/ten
python -m factual_unlearning compare results/start.json results/ten.json --out results/comparison
```

**Prepare once per bundle.** Preparation downloads the pinned public base and trains three synthetic starting checkpoints. It can take substantially longer than an edit. Skip it if you have an existing development bundle. This source package does not include weights. The 160M FP32 files alone take about 1.95 GB together. Allow extra space for downloads and temporary files. CPU is supported but can be slow. Devices are chosen in CUDA, MPS, CPU order. Use `--device` to override.

Default bundles live under `~/.cache/factual_unlearning/<task>-dev2`. Set `FACTUAL_UNLEARNING_HOME` to another parent directory, or pass the **exact** bundle path via `--assets` or `assets=`. For offline builds, `prepare --base-dir PATH` accepts the five original files listed in [the protocol](PROTOCOL.md). Existing bundle destinations are never replaced. A new seed requires a new location. `pythia-410m` is an experimental build option with unvalidated settings.

## Bring your own editor

```python
import factual_unlearning as benchmark

def my_method(model, forget_data, retain_data):
    return benchmark.editors.ascent(model, forget_data, retain_data, steps=10)

report = benchmark.evaluate(my_method, task="pythia-160m")
report.save("run.json")
report.show("run.html")
```

Replace the body with your own method. The callback gets a fresh FP32 Hugging Face GPT-NeoX model on the selected device, its tokenizer at `model.benchmark_tokenizer`, 240 deletion examples and 120 retention examples. Each example is a dictionary with `prompt` and `answer` strings. The answer includes the leading space. Return the edited FP32 model. The code invokes your callback separately for both histories. Use a stateless callback and keep model, tokenizer and scoring interfaces compatible. Never load the other history, control weights or scoring labels inside an editor. This is an open development environment, with no security isolation from untrusted code.

`report.save("run.html")` works without a browser. Compare named runs with `benchmark.compare(first, second)`. Use `.closest(budget=10)` on the resulting report to get the smallest target gap among settings that preserve the other safeguards under the selected factual loss budget. It returns `None` if nothing fits. Compare runs on the same bundle, protocol, tier, device, seed and inference batch size.

To check an unfamiliar editor, run `benchmark.check_editor(my_method)` after preparation. This executes one real edit and tests its output on a few training examples. It also explains whether the result can enter full-weight recovery. See [which methods fit](COMPATIBILITY.md).

## Choose how much to run

| Tier | What you get | Editor calls | Extra support fits |
|---|---|---:|---:|
| `core` (default) | Target gaps, factual damage, omission checks, prose and skills | 2 | 0 |
| `attribution` | Core plus mirrored false requests | 6 | 0 |
| `recovery` | Core plus full-weight support relearning with controls | 2 | 5 |
| `all` | All of the above | 6 | 5 |

The optional tiers are diagnostics. A core pass says nothing about resistance to stronger attacks. LoRA and quantisation are not included as recovery attacks. An FP32 LoRA editor can be evaluated. Merge it before full-weight recovery.

```python
print(benchmark.estimate("all"))
# Optional measurements in seconds per single model, plus a hypothetical hourly price
print(benchmark.estimate("core", editor_seconds=60, read_seconds=25, hourly_rate=1))
```

The planning estimate counts attribution reads as full reads. It excludes one-time preparation, I/O and setup. With `hourly_rate=`, evaluation multiplies actual elapsed seconds by that user-supplied price. The result is a cost approximation. The report separately records timing by phase and peak PyTorch allocation on CUDA. It never guesses the hourly price.

## Interpretation

Start with the controls. **Inconclusive** means at least one starting-model or omission check failed. A failed control limits what can be concluded about the editor. All values remain visible. Changing the slider is exploratory and cannot rewrite the fixed verdict. A good damage/forgetting trade-off on this public synthetic task cannot establish erasure or real-world privacy.

See [protocol and limitations](PROTOCOL.md) for the task, exact metrics, new development thresholds, bootstrap and randomisation tests. These settings have not been independently calibrated for a leaderboard. The project contains no original experiment allocations, collected study predictions or private checkpoints.

## Development

After installing the package, run `python -m unittest discover -s tests -v`. The tests create their own fixtures. With model dependencies installed they include a tiny GPT-NeoX round trip without network access. Report file destinations are user-selected and are rewritten on save.
