# Model Zoo + Ensemble Experiment Report — `zoo-20261219-173109-5ca60f87`

This report is generated from persisted artifacts of a single executed run. It does not claim official leaderboard or test-set performance.

## Honest scope

- **Implemented in the repository**: configurable Model Zoo candidates (`e2_xlmr_para`, `e3_xlmr_title`, `e6_roberta_ctx`, `e7_deberta_v3_base`, `e8_roberta_large`, `e9_electra_base`), inner-OOF-only ensemble subset/weight/threshold selection, frozen-decision outer evaluation, alignment validation, diagnostics, artifact provenance and resume checks.
- **Locally tested / synthetically tested**: unit tests, leakage tests and a synthetic end-to-end run with an offline fake trainer exercise orchestration without downloading pretrained weights.
- **Actually trained in this run**: trainer kind recorded as `ZooTrainer`. Trained in all outer folds: e2_xlmr_para, e3_xlmr_title, e6_roberta_ctx, e8_roberta_large, e9_electra_base; trained in a subset of folds: none; failed / not completed: e7_deberta_v3_base. A candidate is only counted as trained when its trainer artifacts were persisted; failed candidates are never reported as trained.
- **Outer-fold evaluated**: the metrics below are outer-validation estimates from the document-clustered nested protocol (frozen inner-selected decisions).
- **Official evaluation**: NOT RUN here. `official_leaderboard_objective = UNVERIFIED`. No improvement or statistical significance is claimed.

## Run identity and protocol

| Field | Value |
| --- | --- |
| Run ID | zoo-20261219-173109-5ca60f87 |
| Status | complete_with_candidate_failures |
| Config fingerprint | 94ea24ea9e42d4c74ac834467504acd0a730ebdf02bb4f7e5621cb5f98394633 |
| Source fingerprint | fb516cfc393373e7b9821703f2c3f607a6cbc22208128b67cb78b6fc338ee3a6 |
| Git SHA | 206bee1ecfa4685a3dbb6fd54694087aa950c92c |
| Dataset SHA-256 | b32dd3cae8cff272eb286971465e578f07130f5328a9c9591765a9a8f9168272 |
| Rows / documents / clusters | 1036 / 96 / 93 |
| Seed | 42 |
| Outer x inner folds | 5 x 3 |
| Resource profile | t4_16gb |
| Trainer kind | ZooTrainer |
| Python | 3.13.16 |
| Torch / CUDA | 2.11.0+cu130 / 13.0 |
| Platform | Linux-6.18.55+-x86_64-with-glibc2.39 |

## Candidate results (aggregate outer validation)

| Candidate | Model | Input | Status | Micro F1 | Macro F1 | Macro F1 (defined) | Folds evaluated | Failure stage | Error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e2_xlmr_para | FacebookAI/xlm-roberta-base | paragraph | trained | 0.3625 | 0.3271 | 0.3271 | [0, 1, 2, 3, 4] |  |  |
| e3_xlmr_title | FacebookAI/xlm-roberta-base | title | trained | 0.3575 | 0.3230 | 0.3230 | [0, 1, 2, 3, 4] |  |  |
| e6_roberta_ctx | roberta-base | title_neighbours | trained | 0.3612 | 0.3289 | 0.3289 | [0, 1, 2, 3, 4] |  |  |
| e7_deberta_v3_base | microsoft/deberta-v3-base | title_neighbours | failed | n/a | n/a | n/a | [] | inner_training | Attempting to unscale FP16 gradients. |
| e8_roberta_large | FacebookAI/roberta-large | paragraph | trained | 0.3792 | 0.3375 | 0.3375 | [0, 1, 2, 3, 4] |  |  |
| e9_electra_base | google/electra-base-discriminator | title | trained | 0.2999 | 0.2317 | 0.2317 | [0, 1, 2, 3, 4] |  |  |

Per-model outer metrics use each candidate's inner-OOF-calibrated per-label thresholds. Models with partial fold coverage are not directly comparable on the same rows.

## Candidate failure records

| Outer fold | Candidate | Stage | Error type | Error |
| --- | --- | --- | --- | --- |
| 0 | e7_deberta_v3_base | inner_training | ValueError | Attempting to unscale FP16 gradients. |
| 1 | e7_deberta_v3_base | inner_training | ValueError | Attempting to unscale FP16 gradients. |
| 2 | e7_deberta_v3_base | inner_training | ValueError | Attempting to unscale FP16 gradients. |
| 3 | e7_deberta_v3_base | inner_training | ValueError | Attempting to unscale FP16 gradients. |
| 4 | e7_deberta_v3_base | inner_training | ValueError | Attempting to unscale FP16 gradients. |

## Per-fold ensemble decisions (selected on inner OOF, frozen)

| Fold | Selected models | Weights | Per-label thresholds | Inner OOF Micro F1 | Outer Micro F1 | Outer Macro F1 | Decision hash (prefix) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | e2_xlmr_para+e6_roberta_ctx+e8_roberta_large | {"e2_xlmr_para": 0.25, "e6_roberta_ctx": 0.25, "e8_roberta_large": 0.5} | 0.50, 0.50, 0.25, 0.25, 0.40, 0.40, 0.30, 0.35, 0.70, 0.30, 0.35, 0.35, 0.50, 0.30 | 0.4231 | 0.3888 | 0.3462 | 7cacff11bb2463ec |
| 1 | e3_xlmr_title+e6_roberta_ctx+e8_roberta_large | {"e3_xlmr_title": 0.5, "e6_roberta_ctx": 0.25, "e8_roberta_large": 0.25} | 0.50, 0.35, 0.25, 0.50, 0.70, 0.25, 0.40, 0.30, 0.45, 0.30, 0.35, 0.30, 0.55, 0.35 | 0.4111 | 0.3501 | 0.3380 | e7871508bcd288f9 |
| 2 | e2_xlmr_para+e8_roberta_large | {"e2_xlmr_para": 0.5, "e8_roberta_large": 0.5} | 0.55, 0.35, 0.20, 0.35, 0.50, 0.45, 0.25, 0.40, 0.60, 0.45, 0.25, 0.50, 0.45, 0.45 | 0.4021 | 0.4300 | 0.3834 | acc7a0e2fdcc2947 |
| 3 | e2_xlmr_para+e3_xlmr_title+e6_roberta_ctx | {"e2_xlmr_para": 0.5, "e3_xlmr_title": 0.25, "e6_roberta_ctx": 0.25} | 0.60, 0.35, 0.25, 0.60, 0.60, 0.55, 0.45, 0.50, 0.55, 0.60, 0.40, 0.20, 0.45, 0.45 | 0.4268 | 0.3832 | 0.3308 | 4b8bb435adeea2ea |
| 4 | e2_xlmr_para+e6_roberta_ctx+e8_roberta_large | {"e2_xlmr_para": 0.333333333333, "e6_roberta_ctx": 0.333333333333, "e8_roberta_large": 0.333333333333} | 0.30, 0.30, 0.50, 0.50, 0.50, 0.35, 0.50, 0.35, 0.80, 0.45, 0.25, 0.30, 0.75, 0.45 | 0.4216 | 0.3225 | 0.2774 | 90108d97b6f191b7 |

Every fold selected subset, weights and per-label thresholds using inner-OOF predictions on the outer-training rows only, persisted the frozen decision, and only then generated/evaluated outer-validation predictions.

## Aggregate outer-nested ensemble estimate

| Metric | Value | Bootstrap 95% CI |
| --- | --- | --- |
| Micro F1 | 0.3759 | [0.3449, 0.4085] |
| Macro F1 | 0.3471 | [0.3092, 0.3735] |
| Macro F1 (defined labels) | 0.3471 | n/a |
| Examples | 1036 | n/a |

Bootstrap intervals are cluster-level percentile intervals over the frozen outer predictions (per-fold decisions kept frozen). They quantify sampling variability of this estimate only; they are not a significance test against another model.

## Diagnostics summary

| Fold | Model pairs | Mean prediction disagreement | Mean error Jaccard | Micro F1 vs models |
| --- | --- | --- | --- | --- |
| 0 | 10 | 0.788 | 0.840 | 4 improved / 1 degraded vs models |
| 1 | 10 | 0.789 | 0.833 | 4 improved / 1 degraded vs models |
| 2 | 10 | 0.754 | 0.819 | 4 improved / 1 degraded vs models |
| 3 | 10 | 0.716 | 0.769 | 3 improved / 2 degraded vs models |
| 4 | 10 | 0.743 | 0.840 | 2 improved / 3 degraded vs models |

Full per-pair diversity, error-overlap and per-label metrics are in `fold_metrics.json`, `per_label_metrics.csv` and per-fold `diagnostics.json`.

## Artifacts

- Root: `experiment_config.json`, `environment.json`, `model_results.csv`, `per_label_metrics.csv`, `ensemble_results.csv`, `fold_metrics.json`, `run_summary.json`, `ensemble_weights.json`, `ensemble_thresholds.json`, `ensemble_oof.parquet`, `model_histories.json`, `manifest.json`, `checksums.sha256`, `artifacts.zip`.
- Per outer fold: `outer/outer_XX/` with per-candidate config snapshots, inner OOF predictions/truth, thresholds, histories, model references/checkpoints (when enabled), outer predictions, frozen `decision.json`, ensemble probabilities/predictions and diagnostics.
