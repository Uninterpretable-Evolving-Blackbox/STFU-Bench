# Clean-install check

Use a clean checkout of STFU-Bench 0.2.0rc3 and a new asset directory. The commands below assume Python 3.11 on Linux and start in the parent directory of the new checkout. Record the commit and check that the installed command reports `0.2.0rc3` before comparing results.

## 1. Open a recorded report

```sh
git clone --branch v0.2.0rc3 --depth 1 https://github.com/Uninterpretable-Evolving-Blackbox/STFU-Bench.git
cd STFU-Bench
git rev-parse HEAD
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install '.[models]'
python -m pip check
factual-unlearning --version
factual-unlearning example --out results/recorded
```

Open `results/recorded.html`. Check that the recorded 0.2.0rc3 run shows eight required tests, five supplementary tests and a failed edit. This checks report rendering without downloading models. To try the report from a source checkout without installing dependencies, run `python3 quickstart.py`.

## 2. Check a live evaluation

For automatic preparation, install Git LFS. Both checkpoints are on the public model branch. No GitHub account is required. The two checkpoint files total about 1.30 GB. Allow space for temporary copies. Keep assets and results private.

```sh
git lfs version
factual-unlearning prepare --download --tier initial --assets assets
factual-unlearning verify --tier initial --assets assets
python examples/check_install.py --assets assets --out results/fresh --diagnostics
```

For offline preparation, replace `--download` with `--source /path/to/authorised-complete-bundle`. After setup, evaluation runs offline.

Expect the **installation check to pass and the unchanged model to fail**. The script evaluates the unmodified models, checks that the two reversed requests produce complementary guesses and reads the saved JSON again. Omit `--diagnostics` to test a single call to the method. Save `results/fresh/check.json` for the software versions, device, wall time and result digest. Choose a fresh directory for another run.

To try a real edit and three supplementary recovery tests, reuse the same assets.

```sh
factual-unlearning run --example gradient-difference --tier probe --batch-size 4 --assets assets --out results/edited
```

## 3. Run all 13 recovery tests on CUDA

Read the [permissions notice](NOTICE.md) before downloading the additional sources. Only use them if permitted. The full run writes an edited checkpoint and intermediate scores to a new private directory, `results/full-work` below.

```sh
python -m pip install '.[full]'
python -m pip check
factual-unlearning prepare --download --tier full --assets assets
factual-unlearning verify --tier full --assets assets
factual-unlearning run --example gradient-difference --tier full --device cuda --batch-size 4 --assets assets --out results/full
```

This matches the settings of the [RC3 GPU check](SOURCE_NOTES.md#rc3-verification). The packaged runner uses the stored reference measurements and runs all eight required and five supplementary recovery tests with optional diagnostics off. For an additional matched comparison across four models, add `--diagnostics` to `prepare`, `verify` and `run` and choose a fresh output prefix.

## 4. Check the saved measurements

```sh
factual-unlearning score-recovery results/full-work --facts assets/facts_set2_sealed/proteins.csv --out results/rescored
```

Compare `assessment.decision`, `assessment.coverage` and the required recovery results under `runs[0]` in `results/full.json` and `results/rescored.json`. In the verified run, all 13 measurements were present and the edit failed. The offline check recomputes the scores without repeating training.

Retain the commit, output JSON, hardware, preparation time, execution time and any failure. Avoid sharing local paths, credentials or per-subject files. Internal GPU verification used an authorised model mirror.
