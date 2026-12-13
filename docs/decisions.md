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

## D11 — Nested evaluation is the only trustworthy CV headline

The legacy `run_cv()` tunes thresholds on the full OOF matrix and selects epochs
on the same validation fold that is later reported as out-of-fold, so its score
is optimistic. Both legacy paths stay untouched for reproducibility of E2–E6.
New estimates come from `st1.train.nested`: outer folds split over Phase 3A
document clusters, inner folds choose candidate, epoch count and thresholds, and
outer labels are read once after predictions are frozen. Candidate selection
defaults to inner-OOF micro-F1 with macro-F1 and per-label metrics always
reported; micro-F1 is a selection heuristic, not a confirmed leaderboard rule.

Rejected: patching `run_cv()` in place (would change historical numbers) and
fitting a deployment model automatically after nested CV (invites accidental
reuse of outer information and obscures what was evaluated).

Resume is guarded by a content fingerprint of the nested pipeline source and
config files, not just Git. A resumed fold is reused only after every required
artifact passes hash, schema, identity, coverage and cross-artifact checks; the
aggregate inner OOF is reconstructed from reused per-fold artifacts rather than
silently omitted.

## D12 — Thresholds are typed artifacts, never an implicit 0.5

Calibration produces `schema_version: st1.thresholds.v1` with provenance
(`calibrated_on`, run id, candidate, objective, support per label, fallback
status). `objective` is recorded as `local_selection_objective`; the artifact
also records `official_leaderboard_objective: "UNVERIFIED"`, because the
leaderboard ranking rule has not been confirmed here. Legacy bare-list/dict
files still load as `calibrated_on="legacy"` for historical runs, but they carry
no provenance, and strict inference (the default) rejects them unless
`--allow-legacy-calibration` is passed deliberately. A missing or malformed
artifact never falls back to 0.5 unless `--allow-default-thresholds` is passed
explicitly. This prevents a missing or stale calibration file from silently
degrading a submission to half-probability decisions.

Labels with fewer than `calibration.min_positives` inner-OOF positives use the
documented fallback threshold and are marked `fallback`; they are never tuned
on outer-validation labels.

## D13 — Grouped multilabel stratification yields to leakage prevention

`grouped_multilabel_folds` balances labels across folds, but a document cluster
is never split across folds even when that leaves a fold with zero support for
a rare label. `require_all_labels_in_every_outer_fold` exists as an opt-in
guard; with 96 documents and labels as rare as `Cultural_identity` (33) and
`Public_opinion` (46), forcing full support would either leak clusters or
reduce the number of usable outer folds.

Rejected: dropping rare-label rows to make stratification easy, and merging
clusters to satisfy label balance.

## D14 — Thresholds are transferred, not re-fitted, to the deployment model

The final model is trained once on the full labelled training split; there is no
held-out set left to calibrate it on. `--fit-final` therefore has two documented
strategies, both recorded in `st1_meta.json`:

- `median_outer` combines, per label and only from outer folds that selected the
  deployed candidate, the thresholds those folds tuned on their own inner OOF.
  The combination is the per-label element-wise median; at least two eligible
  folds are required. The same frozen candidate-consistent fold set supplies the
  final epoch count.
- `deployment_cv` re-runs a grouped cross-validation of the deployed candidate
  over the full labelled training split with the active seed and tunes
  thresholds on that fresh inner OOF, then trains the deployment model. This is
  more expensive and its own OOF is no longer nested, so it is a calibration
  aid, not a new generalization estimate.

Both are transfers: the thresholds were selected for fold models of the same
candidate and configuration family, not for the exact deployment weights. The
assumption is that the deployed model's probability scale is close to its fold
siblings. This is not verified against leaderboard labels and remains a stated
limitation. Rejected: fitting thresholds on outer-validation labels (leaks), and
silently reusing a single fold's thresholds or a bare 0.5 (D12).

## D15 — Seeds are explicit, named, and separately controlled

Three kinds of randomness are kept apart rather than sharing one global seed:

- **split/order seeds** decide document clustering, outer/inner fold assignment
  and any shuffling; they are part of the nested config and are covered by the
  resume fingerprint, so changing them invalidates a resume.
- **bootstrap seed** (`nested.bootstrap.seed`) drives confidence intervals on the
  outer metrics only; it does not affect fitted models.
- **training seed** drives weight init, dropout, data order and any sampled
  regularisation inside a candidate. `--seed-index` selects which of the
  configured `train.seeds` is used for the *deployment* fit, and the chosen
  value is written to `st1_meta.json` and checked at inference, so a model can
  never be scored under a different-seed config by accident.

Keeping these separate means a bootstrap or split change cannot silently alter a
deployed model, and a training-seed change cannot silently redefine the
evaluation folds. Rejected: a single `--seed` that reseeds everything, which
makes ablation and resume failures hard to attribute.

## D16 — What "reproducible" guarantees, and what it does not

Reproducibility is bounded and documented instead of implied:

- Config/identity is reproducible: canonical JSON hashing (`sha256_json`, sorted
  keys, compact separators, UTF-8), POSIX-normalised directory hashing, and
  content fingerprints of the nested pipeline. Reformatting a file is allowed;
  changing a value changes the hash and is rejected on resume or inference.
- Orchestration is deterministic: given the same dataset, config, seeds and
  artifacts, fold reuse, candidate/epoch selection (modal winner, alphabetical
  tie-break, per-candidate median epochs) and threshold combination choose the
  same result.
- Bit-identical GPU training is **not** guaranteed. cuDNN/cuBLAS kernel choice,
  atomics and library versions can change floating-point results even with fixed
  seeds; CPU thread counts affect reduction order. The project therefore treats
  the recorded seed, config, dependency versions, git SHA and artifact hashes as
  the reproducible contract, not a promise of identical weights.
- The leaderboard objective itself is recorded as
  `official_leaderboard_objective: "UNVERIFIED"`; local selection uses inner-OOF
  micro-F1 as a heuristic, and no local result should be read as a confirmed
  Kaggle score.

Rejected: claiming full determinism from a fixed seed alone.
