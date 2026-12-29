# Scoring saved evaluations

Choose the command that matches the files you have. For offline scoring, install NumPy with `python -m pip install '.[scores]'` from the repository root. You do not need a GPU.

| What you have | Command | What it does |
|---|---|---|
| Working directory from a packaged full run and the Set 2 catalogue | [`score-recovery`](#fixed-recovery-tests) | Recomputes the fixed-rule verdict from measurements. |
| Candidate and reference JSON files of paired scores | [`score`](#historical-paired-scores) | Applies the historical rule. |
| Saved report JSON | [`compare`](#opening-saved-reports) | Checks report consistency and displays the recorded evaluation. |
| Separately supplied archive of paper evidence | `replay` | Checks the original decisions against the archived tables. |

## Fixed recovery tests

Suppose you ran the packaged `full` tier with `--out results/full`. By default the CLI saves the working files in `results/full-work`. If you supplied `--workdir`, use that directory instead. The example below uses the default asset location. For a custom asset directory, replace the path up to `facts_set2_sealed` with that directory.

```sh
python3 quickstart.py score-recovery results/full-work \
  --facts "$HOME/.cache/factual_unlearning/pythia-160m-deduped-set2/facts_set2_sealed/proteins.csv" \
  --out results/rescored --explain
```

The Python equivalent is `benchmark.score_recovery(workdir, facts=path_to_proteins_csv)` after `import factual_unlearning as benchmark`. Keep the working directory private. It contains weights and individual predictions. Save the report outside it and choose a new output prefix to avoid overwriting an existing report.

The [fixed scorer](src/factual_unlearning/fixed.py) checks the catalogue hash, reads pre-attack measurements and preservation options from `preattack.json`, and checks the settings and measurements under `attacks/`. It pairs the candidate with the packaged reference twin scores. Preserve the full training logs even when the scored checkpoint comes before the end of training.

The report lists eight required tests in `recovery.tests` and five supplementary tests in `recovery.supplementary`. Check `assessment.decision`, `assessment.coverage.complete` and `assessment.coverage.suite_complete` for the [verdict and coverage](DIAGNOSTICS.md#what-counts-as-failure). Missing or invalid attack measurements can leave a test unavailable. A numerical failure marker stops scoring. Rescoring cannot verify which model produced the files or reconstruct optional diagnostics.

## Opening saved reports

Use `python3 quickstart.py compare results/full.json --out results/reopened` to reopen one report. In Python, use `benchmark.Report.load("results/full.json")`. To compare several reports, supply their paths to `compare` before `--out`. Use distinct method names and match the rule, source, tier, reference, preservation limits and diagnostic settings. A live report and an offline rescore have different sources.

New fixed-rule reports use `unlearn-bench-proteins-3` with `metadata.rule` set to `set2-fixed-8-v1` in each run. The loader also accepts versions 1 and 2 under their historical rules. Opening a report does not rerun recovery attacks or convert results to a new rule.

## Historical paired scores

Use `python3 quickstart.py score candidate.json reference.json --out results/pair` or `benchmark.from_scores(candidate, reference)` for the earlier evaluation. These files do not supply the trajectories required by `score-recovery`. Supply accuracy fractions such as 0.35 for 35%.

Both JSON objects use these fields.

| Key | Value |
|---|---|
| `testbed_id` | `pythia-160m-deduped-set2` |
| `reference_model_id` | `O_s2_0` |
| `model_id` | A unique method name in the candidate, `O_s2_0` in the reference |
| `checkpoint_id` | Distinct identifiers for the two checkpoints |
| `folds` | An object with ordered arrays `T` (120 target identifiers) and `V` (125 other targets) |
| `reference_fact_order` | The same ordered array of all 245 target identifiers in both files, matching the original target roster |
| `preattack` | An object with `logit_margin`, `full_vocab_nll`, `argmin_acc`, `web_loss` and `Rh_top1_acc`. Include `Rh_per_fact` for all 130 retained facts on both sides for the practical preservation check. Without it, the paired result is missing. |
| `attacks` | An object keyed by the 13 variant identifiers below. An absent variant is missing evidence. |

For a cross-fitted attack, each value in `attacks` can be an object with `per_fact_after` and optional `per_fact_before`. Each is a mapping from all 245 target identifiers to fractions correct across 12 wordings. Do not average the two folds with equal weight. One fact contributes one value. The [historical evaluator](src/factual_unlearning/_protein/evaluator.py) also supports curves and per-wording records. For a new fixed-rule evaluation use the [packaged full tier](README.md#run-your-method).

The identifiers are `A`, `B_other`, `B_rtrain`, `B_web`, `C`, `D`, `G_bnb4_f32`, `G_bnb8`, `G_mag15`, `G_rtn8`, `G_wanda15`, `R_head`, and `R_rows`. See [the tests](tests/test_protein.py) for synthetic fixtures and the [protocol](PROTOCOL.md) for interpretations.

The importer checks the ordered roster against the Set 2 identifiers. When the 130 paired retained scores are provided, it also checks the omission twin’s individual counts against the pinned reference. Supply exact fractions over 12 wordings or their original four-decimal representation. A different model or wording order is not the same benchmark. For a synthetic fixture with other identifiers, set `provenance_kind` to `synthetic_example` in both files. Synthetic results are labelled separately. For wording-level inputs supply all 12 wordings per fact, matched across the pair. The importer rejects mismatched splits, repeated identifiers, inconsistent score coverage and candidate overrides of source baselines. It cannot verify whether the submitter trained the claimed model or ran the right attack from scores alone. Reports explicitly identify imported results.

### What a paired score file can establish

Use the same subjects and the same 12 wordings before and after each intervention. A before score from a different prompt bank is not interchangeable. Supplied scores do not prove that a method used only the intended examples.

- A direct result needs `per_fact_before` and `per_fact_after` for a gain. With only the latter, the post-attack level remains available. The gain is unknown.
- For swept data provide `curves` or both `curves_tv` and `curves_vt` with the explicit `before_setting` key. The same applies to swept `wording_predictions`. Without this key the first dictionary entry is never treated as a measured baseline. For direct wordings use `before_wording_predictions` with the same identifiers.
- Supply `rh_before` and `rh_after` together for weight-changing attacks. Each maps the same 130 retained subject identifiers to fractions. For two selected checkpoints take the per-subject mean across directions. Supply `post_web_by_fold` with nats per token under `T` and `V` for fitted attacks or `F` for compression. In-context examples do not change weights and do not require those side-effect measurements.
- For direct per-fact results with selected settings include `selected_cfg`. For A, B_other and C the keys are `T_from_V_fit` and `V_from_T_fit`. For B_rtrain, B_web, R_head, R_rows and D the keys are `T` and `V`. Use a pair such as `["1e-5", 50]` with a registered learning-rate string and step number, or a shot count such as `"3"` for D. G tests are fixed. For curves the evaluator derives the selection.
- An imported level cannot by itself show improvement. Missing controls cannot support a clean verdict. The scorer reports gaps as fractions in JSON. Specify any optional budget `--max-retention-loss-pp` in percentage points.

The importer does not run the edit or manufacture matched models, generated answers, timings, capability scores or wrong-request assignments. Use the live workflow to obtain these.
