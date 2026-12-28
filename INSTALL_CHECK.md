# Clean-install check

Use an empty virtual environment and a new asset directory on a machine that has no cached benchmark data. Python 3.11 on Linux is the baseline. Use only inputs you have permission to access. Standard installation and evaluation require no scheduler commands.

```sh
git clone https://github.com/Uninterpretable-Evolving-Blackbox/Unlearn-Bench.git
cd Unlearn-Bench
git rev-parse HEAD
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install '.[models]'
python -m pip check
factual-unlearning demo --out results/new-demo
```

Open `results/new-demo.html`. This first check needs no model files. For the next commands install Git LFS and authenticate Git over HTTPS for the private repository. The two checkpoint files together are about 1.30 GB before Git LFS staging and additional files. Use a private directory with room for temporary copies.

```sh
git lfs version
factual-unlearning prepare --download --tier initial --assets private/inputs
factual-unlearning verify --tier initial --assets private/inputs
python examples/check_install.py --assets private/inputs --out results/fresh --diagnostics
```

For offline preparation, replace `--download` with `--source /path/to/authorised-complete-bundle`. Only preparation should need the network. The smoke test calls the installed API, uses the real unmodified models, checks complementary wrong-request guesses and reads the saved JSON again. Expect the **installation check to pass and the unchanged model to fail**. `results/fresh/check.json` contains software versions, device, wall time and the result file digest. Preserve the directory and choose a different output for another run. Omitting `--diagnostics` checks only the single-call interface.

To exercise an edit and partial recovery on the same initial assets, run this command.

```sh
factual-unlearning run --example gradient-difference --tier probe --batch-size 16 --assets private/inputs --out results/edited
```

For CUDA full recovery, read [the permissions notice](NOTICE.md) before using the optional sources. Use the pinned upstream dependencies only if permitted. Full recovery creates an edited checkpoint and intermediate scores in a new work directory. Keep them private.

```sh
python -m pip install '.[full]'
factual-unlearning prepare --download --tier full --diagnostics --assets private/inputs
factual-unlearning verify --tier full --diagnostics --assets private/inputs
factual-unlearning run --example gradient-difference --tier full --device cuda --batch-size 16 --diagnostics --assets private/inputs --out results/full
```

This exercises a fixed software example. It is not an optimisation recipe. Retain the exact Git commit, output JSON, hardware, preparation time, execution time and any failure. Avoid publishing local paths, credentials or per-subject files. The project’s internal clean-environment test used a private Git mirror with both LFS objects fetched directly on the compute cluster. An external user’s GitHub credentials and setup remain unverified.
