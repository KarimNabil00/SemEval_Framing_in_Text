# Design decisions

Short ADR-style notes. Each entry: decision, why, and what was rejected.

## D1 — Subtask 1 only, English only

The course project and the Codabench registration target ST1 English. Images,
Subtask 2 and the other languages are out of scope. The code keeps `--lang`
plumbed through so a multilingual run is possible later without refactoring.

## D2 — Train on frameless paragraphs

The official baseline drops rows without labels. `None` is a scored class and
24.9% of training paragraphs are frameless, so dropping them biases the model
towards always predicting something. We train with all-zero targets and treat
"no label above threshold" as the `None` prediction.

Rejected: training only on positive paragraphs and using a separate
frameless/not-frameless classifier. That is a possible follow-up if the
multi-label head struggles to calibrate.

## D3 — Document-grouped cross-validation

Paragraph-level random splits leak article-level context (same story, same
topic, often near-duplicate phrasing) and inflate dev scores. All CV in
`st1.data.splits` groups by `doc_id`; documents are shuffled once with a fixed
seed and dealt round-robin to folds.

Rejected: `StratifiedKFold` on paragraphs (leaks), and a single random
holdout (too noisy at 96 documents).

## D4 — XLM-R base as the main encoder

1,036 paragraphs is small. Base-size models fine-tune more stably and fit the
free Colab/Kaggle GPUs; large models overfit and are slow to iterate on.
XLM-R is the organisers' baseline backbone, so comparisons are clean, and the
tokenizer handles the occasional non-English name or quote.

Rejected for now: DeBERTa-v3 (stronger on English, but no multilingual
advantage), Longformer (paragraphs are short), LLM prompting (cost, no GPU).

## D5 — Context as an ablation ladder

`paragraph -> title -> neighbours -> title + neighbours`, one change at a time.
Framing is often a property of the article's topic rather than the isolated
paragraph, but context also adds noise and length. Keeping the ladder makes the
report's ablation table interpretable.

Document-level auxiliary loss (`e5`) is a separate step: predict the union of
article labels from pooled paragraph representations, with a small weight.

## D6 — Per-label thresholds tuned on OOF

The classes are imbalanced (17.8% vs 3.2%) and micro-F1 rewards getting the
frequent classes right. A single global threshold under-predicts rare frames.
Thresholds are tuned by coordinate ascent on out-of-fold micro-F1, with a
minimum support guard (`thresholds.per_label_min_positives`, default 50), and
stored in `runs/<id>/thresholds.json`.

The tuning is done on OOF predictions, never on the fold used for early
stopping, to avoid optimistically biased thresholds.

## D7 — Keep batch 1 out of the main training set

The legacy SemEval-2023 release is positive-only: 252 annotated spans over 907
paragraphs (27.8% coverage), with no `None` examples. Treating unannotated
paragraphs as frameless would be wrong. It stays as an optional positive-only
auxiliary experiment, not part of the default pipeline.

## D8 — Text source: paragraph column for training, raw slice for inference

1,032/1,036 training slices match the paragraph column; the four exceptions are
a release off-by-one and an intra-paragraph `\r`. Training on the authoritative
paragraph column avoids propagating those errors. Inference has no paragraph
column, so it slices the raw article with `newline=""` and BOM preserved.

## D9 — Submission is generated, never hand-edited

`st1.submit.writer` echoes the participant file's `(doc_id, start, end)` rows in
order and validates every label against the 14-class vocabulary. The packager
asserts a single file at the zip root. This removes the two failure modes that
silently waste a daily submission: wrong row set and invalid label.

## D10 — Artefacts: repo for code, Drive for weights

Code, configs, metrics and prediction zips are committed. Datasets, checkpoints
and raw articles are not: the corpus licence forbids redistribution and the
weights are large. A run directory records `config.json`, `git_sha.txt`,
`cv_metrics.json`, `thresholds.json`, OOF probabilities and per-label tables;
checkpoint SHA-256 is recorded in `results/experiments.csv`.
