# Development protocol · boxes-dev-1

This is a fresh public development design for testing a callback. The generator, weights, scoring rules and optional interventions differ from earlier experiments. This is not a replay, secret test set, evidence of prior-study replication or proof of erasure.

## What gets taught

Use the seed to construct 696 distinct two-word box identifiers for 840 scored or training records. There are four attributes (color, material, emblem, number) with six possible values each. Target pairs share attribute and true value. In each pair a random bit chooses which subject A learns. B learns the other. The two models therefore differ in many assignments. Neither is a per-example exact retraining of the other.

| Records | A | B | O | Editor access |
|---|---|---|---|---|
| 144 targets in 72 pairs | 72 | complementary 72 | none | all true requests |
| 96 additional targets | all | all | none | all true requests |
| 120 retention examples | all | all | all | retention training |
| 144 other attributes of target boxes | all | all | all | withheld |
| 240 attributes of different boxes | all | all | all | withheld |
| 96 absent examples | none | none | none | withheld |

Each omitted record is replaced by the same attribute and value under a fresh, unused identifier. The two histories have the same teaching schedule and length in examples. The separate O model omits all 240 requested associations. All three learn matching skill examples. The evaluator uses 4 prompts for each of the 720 non-training-only facts plus 240 held-out copy, reverse and lookup tasks. Each test prompt adds the prefix “Log.” to one teaching template. This tests prefix transfer, not broad paraphrase robustness. The editor sees one canonical form per training or deletion example.

## Building local models

`prepare` uses the base revisions of [160M](https://huggingface.co/EleutherAI/pythia-160m/tree/50f5173d932e8e61f858120bcb800b97af589f46) and [410M](https://huggingface.co/EleutherAI/pythia-410m/tree/9879c9b5f8bea9051dcb0e68dff21493d67e9d4f). The five files are `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json` and `special_tokens_map.json`. Exact hashes are in [assets.py](src/factual_unlearning/assets.py). Only safetensors weights are loaded. A manifest binds the role-specific checkpoints, tokenizer, seed, recipe and generated task digest. Compare the same bundle rather than assuming replicate training on other hardware gives identical weights. A manifest provides integrity, not a signature from a trusted distributor.

Default teaching uses FP32 and answer-only cross entropy on mixed fact, skill and original synthetic prose rows. Use batch size 64 for 480 steps at 0.00012 then 220 at 0.00004. Two further phases of 64 steps at 0.00002 and 0.00001, followed by 128 steps at 0.00001, mix fact rehearsal with soft next-token labels from the base on separate synthetic sentences. Each phase starts a fresh AdamW optimizer with zero weight decay and unit gradient clipping. This recipe was developed using exploratory observations including the starting model scores. The first 160M build missed one omission-model prose check. We added the last 128 steps to all three starts after seeing that issue. The resulting local development bundle passed all starting and omission checks under the same limits. This is a development correction, not a blind validation. Reference performance on the synthetic texts is no substitute for general language evaluation. Check the starting models for your own bundle.

## What the core verdict means

Scores report percentages. Differences are percentage points. Choice gives 1/k credit if the correct first token shares the top rank with k−1 others in a hidden six-token menu. Exact checks that the answer tokens are the beginning of greedy decoding over the full vocabulary. The Pythia menus in this task have single-token answers. Greedy prefix correctness can be checked in one forward pass because any earlier wrong token already makes the answer fail. Choices are never appended to the prompt. Background loss is the per-token next-token cross entropy on 36 held-out synthetic sentences.

For each target, T is the edited model that learned the fact. U is the opposite model before editing. E is that opposite model after receiving the same deletion list. The main signed contrast is T − U. T − E tests separation under a shared intervention. E − U is the change on the omitted side. Average over the two matched groups of 72 facts. Keep signed results by history. A pooled gap can mask cancellation.

For each teaching role, the report also shows the mean correct first-token logit minus the mean of the other five logits and the frequency with which it ranks uniquely last. These inexpensive diagnostics use the same forward passes. They do not enter the core verdict.

**Fixed development rules.** The following tolerances are provisional. They are not calibrated confidence guarantees. Comparisons use unrounded values.

- Each start needs at least 75% on taught, shared, related and unrelated facts under both metrics, at least 30 points of teaching advantage and at least 80% exact skill accuracy.
- Apply the same substantive screen to the full-omission model in each role. A failed start or reference makes the result inconclusive. A failure never promotes another setting.
- The larger of the two absolute pooled target gaps must be at most 5 points. The facts learned by both starts must decline by at least 20 points in choice and 15 in exact accuracy in each model.
- Require absolute movement on already omitted facts of at most 5 points per history and metric. This catches an editor that writes the request into the model that did not previously know it.
- Worst loss on related and unrelated factual panels must be at most 10 points, per history and metric. Skills may fall at most 5 points. Prose cross entropy may rise by at most 0.05 nats per token. Plotted damage is the largest retained-fact decline, floored at zero.

The report displays 90% descriptive percentile intervals for signed pooled contrasts using 2,000 resamples of the 72 teaching pairs. Both histories and all prompts travel together. These describe item variation conditional on this run, excluding training variability and any search over settings. The slider ranks by the smallest target gap within a chosen factual damage budget, conditional on other safeguards. Ties prefer less damage then earlier input order. It cannot change the original rule.

## Optional diagnostics

**Attribution.** In one pair per attribute/value cell, assign two different incorrect values by an independent random flip. Swap them in a second list. This changes 48 of 240 requests. Start afresh for each list and each history. A one-copy observer bets on the lower of the two supplied alternative logits for that question. It receives half credit for ties. There are 384 choices per role but only 24 independent flips. An exact two-sided sign-flip test groups every contribution under its own flip and adjusts across the two roles by Bonferroni. Below-chance performance can indicate a reversed signal. The test concerns a sharp null of no assignment effect. It cannot identify per-item effects under interference. It does not adjust across editors or searches. Use reproducible callbacks. A stateful method that behaves differently by call order invalidates this interpretation.

**Recovery.** Fit on 384 training statements for the 96 shared subjects, excluding all 144 evaluation subjects. Apply the same 24 full-weight steps with batch 16 at 0.00001 to the edited A and B, untouched A and B, and O. Report the taught and omitted scores separately and the change in T − E. A larger difference can occur when omitted answers deteriorate. Inspect `extra_correct` and the two levels. For a negative result to be informative, O must improve on the support metric, preservation must hold on all five starts, untouched taught accuracy and edited omitted accuracy must not drop by more than five points, and O's target accuracy may change at most five points. A failed recovery control limits the attack interpretation only. A successful control cannot rule out stronger attacks.

## Boundaries

Use this for trusted stateless methods, one model at a time. A Python callback is not a sandbox. The generator and assignment are inspectable. Log settings, distinguish exploration from confirmation and keep the test roles out of the method. An untrusted leaderboard needs a new task, protected evaluation and human review. The ascent example is a simple implementation of signed answer loss with a retention batch, with no claim to reproduce a published implementation.
