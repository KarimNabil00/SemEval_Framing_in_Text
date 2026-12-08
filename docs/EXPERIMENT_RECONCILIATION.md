# Experiment reconciliation — E1–E6

Audit date: 2026-12-06  
Scope: repository artefacts in `results/`, `results/kaggle/`, `reports/`, `submissions/`, and the experiment configs. No model training, no submission generation, no source or config modification.  
Source of truth: the copied Kaggle run directories, logs, `results/kaggle/results/summary.csv`, and the current training Parquet rebuilt during the data audit.

## 1. Artefact inventory

### E1 — TF-IDF

E1 is recorded as a completed CPU baseline:

| Field | Value |
|---|---|
| Experiment | `e1_tfidf` |
| Model | TF-IDF word 1–2 + char 3–5, OvR logistic regression |
| Context | paragraph |
| CV | 5-fold document-grouped |
| Micro-F1 | 0.3468 |
| Macro-F1 | 0.2652 |
| Thresholds | tuned on OOF |
| Run ID | `20261202-211945_e1_tfidf` |
| Registry | `results/experiments.csv` |
| Submission | `submissions/dev_e1_tfidf.zip` / `.tsv` / `.json` |
| Codabench score | not uploaded / not scored |

The E1 submission has 558 rows, 55 documents, 89 frameless predictions (15.9%), and mean 1.65 labels per row. It is a pipeline smoke test, not a scored leaderboard entry.

Missing for E1:

- the run directory `20261202-211945_e1_tfidf`;
- `model.joblib`;
- OOF probabilities and thresholds;
- checkpoint SHA-256;
- an independent dev score (no dev gold exists).

### E2–E6 — Kaggle transformer runs

| Experiment | Run directory | Model / context | Tuned micro-F1 | Tuned macro-F1 | Micro @0.5 | Fold mean ± std |
|---|---|---|---:|---:|---:|---:|
| E2 | `20261204-160147_e2_xlmr_para` | XLM-R base, paragraph | 0.399509 | 0.346127 | 0.348181 | 0.347118 ± 0.030401 |
| E3 | `20261204-161124_e3_xlmr_title` | XLM-R base, title | 0.389836 | 0.315288 | 0.336191 | 0.337711 ± 0.034206 |
| E4 | `20261204-162130_e4_xlmr_ctx` | XLM-R base, title + neighbours | 0.369666 | 0.299334 | 0.313017 | 0.311127 ± 0.055489 |
| E5 | `20261204-163708_e5_xlmr_docaux` | XLM-R base, title + neighbours + document auxiliary | 0.356965 | 0.292103 | 0.274914 | 0.276423 ± 0.045589 |
| E6 | `20261204-165228_e6_roberta_ctx` | RoBERTa base, title + neighbours | 0.399756 | 0.355282 | 0.321563 | 0.322946 ± 0.020199 |

These values match `results/kaggle/results/summary.csv` exactly. The fold means and standard deviations were also checked against `cv_metrics.json`; the standard deviation is the population standard deviation (`ddof=0`).

All five runs completed 5-fold document-grouped OOF training. The logs contain per-epoch training loss, validation average precision, validation micro-F1, fold scores, early-stopping messages, and a final OOF report.

### Present in each E2–E6 run directory

- `config.json`
- `cv_metrics.json`
- `thresholds.json`
- `oof_probabilities.npy`
- `per_label.csv`
- `git_sha.txt`
- `folds/fold*/best_epoch.json`
- a matching log in `results/kaggle/logs/`

The OOF probability arrays have shape `(1036, 14)`, contain finite values in `[0, 1]`, and reproduce the stored metrics exactly when combined with the saved thresholds and the current training labels. This confirms row/label alignment with the rebuilt 1,036-row training table.

### Missing from every E2–E6 run

- `model/` directory with transformer weights and tokenizer
- `model.joblib` or equivalent
- `checkpoint_sha256`
- `oof_rows.parquet` (written by `run_cv()`)
- `summary.json` (written by `scripts/03_train.py`)
- any full-data-fit log line

The logs end at the OOF report and contain no “fitting on all labelled rows” or “saved model” message. This indicates the runs used `--no-full` or otherwise skipped the full-data fit. As a result:

- the OOF runs exist;
- the CV metrics exist;
- **no usable inference checkpoint exists**;
- no dev predictions can be generated from these run directories without retraining.

A workspace-wide search found no `.pt`, `.pth`, `.safetensors`, `.ckpt`, `.onnx`, `.joblib`, or `.pkl` model weights. The only `.bin` file is the starter kit's `training_args.bin`, which is not a model checkpoint.

## 2. Metric reconciliation

### Summary table

`results/kaggle/results/summary.csv` reproduces the experiment table supplied for this audit:

| Experiment | Tuned micro | Tuned macro | Micro @0.5 | Fold micro mean | Fold micro std |
|---|---:|---:|---:|---:|---:|
| e2_xlmr_para | 0.399509 | 0.346127 | 0.348181 | 0.347118 | 0.030401 |
| e3_xlmr_title | 0.389836 | 0.315288 | 0.336191 | 0.337711 | 0.034206 |
| e4_xlmr_ctx | 0.369666 | 0.299334 | 0.313017 | 0.311127 | 0.055489 |
| e5_xlmr_docaux | 0.356965 | 0.292103 | 0.274914 | 0.276423 | 0.045589 |
| e6_roberta_ctx | 0.399756 | 0.355282 | 0.321563 | 0.322946 | 0.020199 |

### Reproduction checks

For each E2–E6 run:

1. Load `oof_probabilities.npy`.
2. Load `thresholds.json`.
3. Apply per-label thresholds with `st1.eval.metrics.labels_from_probabilities`.
4. Score against the rebuilt training Parquet with `micro_macro`.

The resulting scores match `cv_metrics.json` and `results/kaggle/results/summary.csv` to full precision. The saved OOF probabilities are therefore aligned with the current 1,036 training rows and labels.

## 3. Documentation reconciliation

| Document | Existing claim | Actual state |
|---|---|---|
| `README.md` | E2–E6 are “planned” | All five were trained as OOF runs; artifacts and logs exist. |
| `results/experiments.csv` | Only the E1 row | E2–E6 are absent from the registry. |
| `reports/report.md` | Draft structure only; references `results/final/per_label.csv` | No results were written; `results/final/per_label.csv` does not exist. |
| `docs/decisions.md` D6 | Thresholds are “never” tuned on the fold used for early stopping | False. `run_cv()` tunes per-label thresholds on the complete OOF matrix, including each fold's own OOF rows. |
| `docs/decisions.md` D10 | Checkpoint SHA-256 is recorded in `results/experiments.csv` | No E2–E6 checkpoint or checkpoint hash exists. |
| `results/leaderboard.csv` | Header only | No Codabench submissions or scores. |
| `submissions/README.md` | E1 not scored/uploaded | Consistent with the files. |

Additional stale or missing artefacts:

- `results/kaggle/README.md` does not exist.
- `runs/` does not exist in the repository, so the E1 run directory cannot be inspected.
- E2–E6 have no `experiments.csv` rows, checkpoint hashes, dev predictions, or submissions.
- `reports/report.md` references a per-label table path that was never created.

## 4. OOF threshold-selection bias

### The issue

The tuned OOF scores are not unbiased final-performance estimates. Per-label thresholds are selected by coordinate ascent on the same 1,036 OOF labels used to report the score. The model predictions are out-of-fold, but the threshold selection is in-sample for the reported metric.

The tuner also:

- optimizes micro-F1 only, not macro-F1;
- uses a single greedy pass over labels;
- starts every label at `checkpoint_threshold = 0.25`;
- skips labels with fewer than `per_label_min_positives = 50` positives.

`Cultural_identity` (33 positives) and `Public_opinion` (46 positives) are therefore never tuned; their thresholds remain at 0.25. Twelve labels are tuned.

### Quantification

To estimate threshold-selection optimism without retraining, thresholds were cross-fitted: for each fold, tune thresholds on the other four folds' OOF predictions, apply them to the held-out fold, and aggregate the held-out predictions.

This is not a fully nested estimate, because the base OOF predictions used for threshold tuning came from models that saw the held-out fold during their own training. It is nevertheless a useful lower-bound estimate of threshold-selection optimism.

| Experiment | @0.5 micro/macro | Tuned all-OOF | Cross-fitted per-label | Cross-fitted global | Tuned − cross-fit |
|---|---:|---:|---:|---:|---:|
| E2 | 0.3482 / 0.2640 | 0.3995 / 0.3461 | 0.3749 / 0.3203 | 0.3820 / 0.3350 | +0.0246 / +0.0258 |
| E3 | 0.3362 / 0.2410 | 0.3898 / 0.3153 | 0.3515 / 0.2897 | 0.3811 / 0.3194 | +0.0383 / +0.0256 |
| E4 | 0.3130 / 0.2235 | 0.3697 / 0.2993 | 0.3284 / 0.2667 | 0.3472 / 0.2911 | +0.0412 / +0.0326 |
| E5 | 0.2749 / 0.1739 | 0.3570 / 0.2921 | 0.3213 / 0.2535 | 0.3453 / 0.2935 | +0.0356 / +0.0386 |
| E6 | 0.3216 / 0.2547 | 0.3998 / 0.3553 | 0.3587 / 0.3202 | 0.3694 / 0.3378 | +0.0411 / +0.0351 |

Under this approximation, the tuned OOF numbers overstate performance by roughly **2.5–4.1 micro-F1 points** and **2.6–3.9 macro-F1 points**.

Thresholds are also unstable across folds: the mean per-label threshold standard deviation is 0.055–0.079, with maxima of 0.136–0.200. The exact selected thresholds depend on fold composition and label order.

### Model-selection consequence

The five experiments were compared on the same OOF data after threshold tuning. That creates a second selection bias: the maximum of five tuned scores is not an unbiased estimate for the selected model.

E2 and E6 are especially close:

- Tuned micro: E2 `0.399509`, E6 `0.399756`; difference `+0.00025`.
- Tuned macro: E2 `0.346127`, E6 `0.355282`.
- Cross-fitted micro: E2 `0.3749`, E6 `0.3587`.
- Cross-fitted macro: E2 `0.3203`, E6 `0.3202`.

A document-level bootstrap (2,000 resamples for micro-F1) gives an E6−E2 tuned-micro difference of **+0.0005** with 95% CI **[-0.0202, +0.0213]**. The macro-F1 confidence intervals also overlap.

Conclusion: there is **no statistically robust winner** between E2 and E6 from these artifacts. The apparent E6 advantage depends on the threshold-selection protocol and metric.

## 5. Document-grouped fold balance

The standard split groups by `doc_id` and deals documents round-robin after a fixed shuffle (seed 42). This prevents article-ID leakage, but the folds are not label-stratified and are not balanced by paragraph count or label prevalence.

| Fold | Documents | Paragraphs | Cultural_identity | Public_opinion | Morality | None |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 196 | 4 | 11 | 3 | 50 |
| 1 | 19 | 197 | 1 | 13 | 11 | 44 |
| 2 | 19 | 251 | 4 | 11 | 21 | 63 |
| 3 | 19 | 201 | 16 | 7 | 15 | 54 |
| 4 | 19 | 191 | 8 | 4 | 13 | 47 |

The paragraph counts range from 191 to 251 because article lengths range from 2 to 38 paragraphs. Seven of the 70 label/fold cells contain fewer than five positive examples. Fold 1 has only one `Cultural_identity` positive; fold 4 has only two `Legality_Constitutionality_and_jurisprudence` positives. Per-fold macro-F1 and rare-label estimates are therefore highly variable.

Duplicate-text leakage remains even with document grouping:

- 14 training rows have an exact duplicate paragraph text in the opposite fold.
- The `EN_M_TRAIN_37` / `EN_M_TRAIN_72` pair shares 5 of 8 paragraph hashes (Jaccard 0.455), so it is effectively a near-duplicate article.
- All three duplicate document pairs are split across folds under seed 42.

Excluding the 14 exact-duplicate validation rows changes micro-F1 by only about 0.001–0.002, but the near-duplicate pair is a legitimate reason to group by near-duplicate cluster rather than document ID alone.

## 6. Rare-label performance

The classes are imbalanced: `Security_and_defense` has 184 positives and `Political` 181, while `Cultural_identity` has 33 and `Public_opinion` 46. Macro-F1 weights all 15 scored classes equally (14 frames plus `None`).

Per-label F1 at tuned thresholds:

| Label | Support | E2 | E3 | E4 | E5 | E6 |
|---|---:|---:|---:|---:|---:|---:|
| Cultural_identity | 33 | 0.103 | 0.056 | 0.000 | 0.000 | 0.000 |
| Public_opinion | 46 | 0.198 | 0.197 | 0.216 | 0.209 | 0.384 |
| Fairness_and_equality | 61 | 0.238 | 0.000 | 0.032 | 0.151 | 0.331 |
| Morality | 63 | 0.000 | 0.000 | 0.056 | 0.106 | 0.000 |
| Mean rare F1 | — | 0.135 | 0.063 | 0.076 | 0.116 | 0.179 |
| None F1 | 258 | 0.380 | 0.373 | 0.202 | 0.284 | 0.318 |

The two rarest labels are excluded from threshold tuning by the 50-positive guard. Their thresholds stay at 0.25, and several runs never predict them at all. Macro-F1 is consequently dominated by weak rare-label behavior.

## 7. Class imbalance and None calibration

- `None` is 24.9% of training paragraphs.
- The top labels are 17.8% and 17.5%; the rarest is 3.2%.
- Micro-F1 is dominated by frequent labels and `None`; macro-F1 is much lower.
- Tuned thresholds substantially over-predict labels.

| Experiment | Predicted frameless @0.5 | Predicted frameless tuned | Gold frameless | Mean labels tuned | Gold mean labels |
|---|---:|---:|---:|---:|---:|
| E2 | 45.7% | 17.8% | 24.9% | 1.518 | 1.201 |
| E3 | 44.2% | 17.0% | 24.9% | 1.495 | 1.201 |
| E4 | 53.4% | 6.6% | 24.9% | 1.832 | 1.201 |
| E5 | 61.6% | 13.1% | 24.9% | 1.523 | 1.201 |
| E6 | 48.6% | 14.6% | 24.9% | 1.563 | 1.201 |

E4 is the most severely miscalibrated: tuned thresholds predict “frameless” only 6.6% of the time. The tuner is optimizing micro-F1, not `None` calibration or macro-F1.

## 8. Official scorer compatibility

The repository metrics in `st1.eval.metrics` were checked against the organisers' scorer, not just against each other.

Commands used:

```powershell
python "D:\NLP PROJECT V2\starter-kit-v2\starter-kit-v2\subtask1\scorer-subtask-1.py" `
  -g <gold.tsv> -p <pred.tsv> -f "configs\labels.txt" -o
```

The gold file was built from `subtask-1-annotations.txt`; prediction files were built from the saved OOF probabilities and thresholds.

Results for E2 and E6 matched the repository metrics to full precision:

| Experiment | Official micro | Official macro | Repository match |
|---|---:|---:|---|
| E2 | 0.3995090518563977 | 0.34612723729272826 | exact |
| E6 | 0.39975550122249387 | 0.3552824806301731 | exact |

The official scorer maps an empty label list to the synthetic `None` class, uses 14 frame classes plus `None`, and uses `zero_division=1`; the repository implementation does the same. Metric compatibility is therefore confirmed for this label set and these OOF files.

Residual risks:

- The official Codabench `frames` file must use the same 14 underscored labels. The repository documentation warns that the website file historically used spaces and a `Capacity and resurces` typo; that must be verified before submission.
- There is no dev gold, so the official scorer could only be checked on OOF predictions, not on held-out dev data.

## 9. Reproducibility assessment

### What is reproducible

- Run configs are saved.
- Logs retain per-epoch losses, validation AP, fold scores, and early-stopping messages.
- Thresholds, OOF probabilities, and per-label tables are saved.
- The saved OOF probabilities reproduce the saved metrics exactly.
- The two annotation files agree on keys and labels, and the rebuilt Parquet reproduces the OOF row alignment.

### What is missing or unreliable

- **No weights or tokenizer** for any E2–E6 run.
- **No full-data fit**, hence no inference artifact.
- **No checkpoint SHA-256**.
- **No dataset checksum or version record**.
- **No package or environment lock** (Python, torch, transformers, CUDA versions).
- `git_sha.txt` contains the same SHA twice; `git_sha(short=False)` calls `git rev-parse HEAD HEAD`. The extracted repository has no `.git`, so the SHA cannot be verified.
- `oof_rows.parquet` and `summary.json` are missing although the training code writes them.
- Only one seed and one fold assignment were run; no seed averaging or repeated CV.
- No deterministic cuDNN setting is used.
- `configs/base.yaml` sets `early_stopping_patience: 2`, but `encoder._hp()` reads `patience` and defaults to 4. Logs show early stopping at epoch 7/8 with best epoch 3/4, consistent with patience 4, not 2.
- `configs/base.yaml` sets `pos_weight_power` and `pos_weight_max`, but `encoder._hp()` reads a boolean `pos_weight` and defaults to `False`. No positive weighting was applied.
- Model selection across five experiments was performed on the same OOF data after threshold tuning, without confidence intervals or multiplicity correction.

The runs are therefore **partially reproducible**: the OOF analysis can be recomputed from saved probabilities, but the trained models and final inference cannot.

## 10. Recommended evaluation protocol

Separate the three questions that are currently conflated.

### Stage 1 — Model selection

- Use document-grouped nested cross-validation, grouped by article and ideally by near-duplicate cluster.
- Outer folds estimate generalisation; inner folds select hyperparameters and early-stopping epochs.
- Pre-specify the selection metric and the micro/macro trade-off before inspecting outer scores.
- Repeat the CV with multiple seeds and report mean ± standard deviation.
- Do not select the maximum of five threshold-tuned OOF scores without a confidence interval or paired comparison.

### Stage 2 — Threshold calibration

- Calibrate thresholds **only on inner out-of-fold predictions** from the outer training set.
- Apply those thresholds once to the outer validation fold.
- Aggregate outer-fold predictions for the performance estimate.
- For the final model, use cross-fitted thresholds from the full training OOF or a dedicated calibration split.
- Consider a macro-aware or blended threshold objective rather than micro-F1 alone.
- Treat `None` as a calibration target: report predicted frameless rate versus gold, not only `None` F1.
- Never tune thresholds on the same OOF rows used to report the final score.

### Stage 3 — Final performance estimation

- Use untouched outer folds, or the official dev/test gold once released.
- Report micro-F1 and macro-F1 with document-level bootstrap confidence intervals.
- Report per-label precision, recall, F1, support, and confidence intervals for rare labels.
- Run the official scorer on the held-out file.
- Label every number explicitly as one of: inner-CV selection score, threshold-calibration score, outer/nested estimate, or official held-out score.
- Never present tuned OOF scores as independent unbiased final performance estimates.

### Additional methodological requirements

- Cluster near-duplicate articles before splitting; at minimum, keep `EN_M_TRAIN_37` and `EN_M_TRAIN_72` in the same fold.
- Use `StratifiedGroupKFold` or a greedy document-level multilabel balancer so rare labels appear in every fold.
- Report rare-label support and confidence intervals; avoid over-interpreting 33-positive labels.
- Evaluate class weighting, focal loss, or prior correction for rare labels.
- Calibrate the frameless decision separately or jointly with a `None` score.
- Save model, tokenizer, thresholds, config, data hash, environment lock, git SHA, and checkpoint SHA for every final run.

## 11. Prioritized next steps

### P0 — Provenance and correctness

1. Add E2–E6 rows to `results/experiments.csv` and update the README status table.
2. Correct `docs/decisions.md` D6 and D10 so they match the implementation and artifacts.
3. Record a dataset checksum and the exact release layout.
4. Fix config/code mismatches: `early_stopping_patience` vs `patience`, `pos_weight_power` / `pos_weight_max` vs boolean `pos_weight`, duplicated `git_sha.txt`, and dev word statistics.
5. Verify the official Codabench frames file uses the 14 underscored labels.
6. Add `oof_rows.parquet`, `summary.json`, and checkpoint hashes to future runs.

### P1 — Sound evaluation

7. Implement nested document-grouped CV with inner threshold calibration and outer scoring.
8. Re-run E2 and E6, and any new candidates, under that protocol; save per-fold thresholds, predictions, and scores.
9. Add document-level bootstrap confidence intervals and paired model comparisons.
10. Add near-duplicate clustering to the split logic.
11. Report rare-label and `None` calibration metrics alongside micro/macro.

### P2 — Final model and submission

12. Select a final model using the nested estimate, then run a full-data fit and save weights/tokenizer.
13. Produce a dev submission only from the saved checkpoint; do not claim E2–E6 inference availability until weights exist.
14. Once dev gold or test-phase gold is available, score with the official scorer and log the result in `results/leaderboard.csv` and `submissions/README.md`.
15. Consider seed averaging and class-imbalance handling for rare labels.

## 12. Summary

- E2–E6 were trained as 5-fold document-grouped OOF runs and their OOF metrics are reproducible from the saved probability arrays.
- No E2–E6 model weights, tokenizer, full-data fit, or checkpoint hashes exist.
- The tuned OOF scores are optimistically biased by threshold selection; cross-fitted estimates are roughly 2.5–4.1 micro points lower.
- Fold composition is imbalanced for rare labels, and duplicate/near-duplicate texts cross folds.
- Rare-label F1 is very low, especially for `Cultural_identity` and `Morality`.
- Tuned thresholds over-predict labels and under-predict `None`.
- The repository metrics match the official scorer on the OOF files, but no dev gold exists for an independent check.
- E2 and E6 are statistically tied on micro-F1; there is no robust winner from the current artifacts.
- The existing registry, README, report, decisions, and leaderboard are incomplete or stale and must be reconciled before any final-performance claim.
