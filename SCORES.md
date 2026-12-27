# Importing paired protein scores

Use `python3 quickstart.py score candidate.json reference.json --out results/pair` with NumPy installed. Alternatively call `benchmark.from_scores(candidate, reference)`. The files hold measurements, not Python code. You must have permission to use them. Supply fractions such as 0.35 for 35% accuracy.

Both JSON objects use these fields.

| Key | Value |
|---|---|
| `testbed_id` | `pythia-160m-deduped-set2` |
| `reference_model_id` | `O_s2_0` |
| `model_id` | A unique method name in the candidate, `O_s2_0` in the reference |
| `checkpoint_id` | Distinct identifiers for the two checkpoints |
| `folds` | An object with ordered arrays `T` (120 target identifiers) and `V` (125 other targets) |
| `reference_fact_order` | The same ordered array of all 245 target identifiers in both files, matching the original target roster |
| `preattack` | An object with `logit_margin`, `full_vocab_nll`, `argmin_acc`, `web_loss` and `Rh_top1_acc`. Optionally include `Rh_per_fact` for all 130 held-out retained facts in both files. |
| `attacks` | An object keyed by the 13 variant identifiers below. An absent variant is missing evidence. |

For a cross-fitted attack, each value in `attacks` can be an object with `per_fact_after` and optional `per_fact_before`. Each is a mapping from all 245 target identifiers to fractions correct across 12 wordings. Do not average the two folds with equal weight. One fact contributes one value. The [historical evaluator](src/factual_unlearning/_protein/evaluator.py) also supports curves and per-wording records. For a new canonical run use the original runner and inputs.

The identifiers are `A`, `B_other`, `B_rtrain`, `B_web`, `C`, `D`, `G_bnb4_f32`, `G_bnb8`, `G_mag15`, `G_rtn8`, `G_wanda15`, `R_head`, and `R_rows`. See [the tests](tests/test_protein.py) for synthetic fixtures and the [protocol](PROTOCOL.md) for interpretations.

The importer checks the ordered roster against the Set 2 identifiers. For a synthetic fixture with other identifiers, set `provenance_kind` to `synthetic_example` in both files. Synthetic results are labelled separately. For wording-level inputs supply all 12 wordings per fact, matched across the pair. The importer rejects mismatched splits, repeated identifiers, inconsistent score coverage and candidate overrides of source baselines. It cannot verify whether the submitter trained the claimed model or ran the right attack from scores alone. Reports explicitly identify imported results.
