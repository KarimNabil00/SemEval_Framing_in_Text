# Model Zoo + Ensemble experiment (Phase A + Phase B)

This document describes the exploratory `exp-ensemble-model-zoo` experiment. It
is separate from the operational nested-evaluation and submission pipeline. All
experiment logic lives in the Python package; the Kaggle notebook
`notebooks/model_zoo_ensemble_experiment.ipynb` only orchestrates the tested
CLI/package implementation.

## Honest status of this work

| Aspect | Status | Evidence |
|---|---|---|
| Repository implementation | **Implemented** | `src/st1/zoo/`, `src/st1/ensemble/`, `scripts/09_zoo_ensemble.py`, experiment/candidate configs |
| Unit and contract tests | **Locally tested** | `tests/test_ensemble_units.py`, `tests/test_zoo_config_artifacts.py`, `tests/test_zoo_notebook_contract.py` |
| Leakage-safe end-to-end orchestration | **Synthetically tested** | `tests/test_zoo_protocol.py` uses an offline fake trainer and synthetic data |
| Real transformer training | **NOT RUN locally** | The raw competition release is absent from the local workspace (`data/` has only `README.md`); no pretrained weights were downloaded |
| Real outer-fold evaluation of the zoo/ensemble | **NOT PRODUCED by this experiment** | No real run artifacts exist yet; execute the notebook/CLI on Kaggle with the attached dataset and a GPU |
| Official leaderboard / test-set evaluation | **NOT RUN — `UNVERIFIED`** | No official ST1 gold scoring was performed here |

No metrics, improvements or statistical significance are claimed in this
document. Historical numbers reported elsewhere in the repository (for example
earlier local nested-CV or official development scores) are not verified by
this experiment's artifacts and are not directly comparable to the outer-fold
estimates this pipeline produces. A candidate that fails is recorded with its
exact failure stage/type/message and is never reported as trained.

## Phase A — Model Zoo

The default experiment config is
`configs/experiment/model_zoo_ensemble.yaml`. It declares six candidates:

| Candidate id | Config | Base model | Input | Notes |
|---|---|---|---|---|
| `e2_xlmr_para` | `configs/exp/e2_xlmr_para.yaml` | `FacebookAI/xlm-roberta-base` | paragraph | reuse existing candidate |
| `e3_xlmr_title` | `configs/exp/e3_xlmr_title.yaml` | `FacebookAI/xlm-roberta-base` | title + paragraph, max length 320 | reuse existing candidate |
| `e6_roberta_ctx` | `configs/exp/e6_roberta_ctx.yaml` | `roberta-base` | title + neighbours, max length 384 | reuse existing candidate |
| `e7_deberta_v3_base` | `configs/exp/e7_deberta_v3_base.yaml` | `microsoft/deberta-v3-base` | title + paragraph | new candidate config |
| `e8_roberta_large` | `configs/exp/e8_roberta_large.yaml` | `FacebookAI/roberta-large` | title + paragraph | new candidate config |
| `e9_electra_base` | `configs/exp/e9_electra_base.yaml` | `google/electra-base-discriminator` | title + paragraph | new candidate config |

Existing frozen candidate configs and baseline encoder code are untouched.
Resolved per-candidate training settings include model/tokenizer id and
revision, input format, max length, batch size, gradient accumulation,
learning rates, weight decay, epochs/minimum epochs, warmup ratio, scheduler,
early-stopping patience, seed, mixed precision, gradient checkpointing,
dataloader workers and loss options. Resource-aware profiles (`t4_16gb`,
`low_memory_gpu`, `cpu`, plus runtime-selected fallbacks) override only resource
knobs such as micro-batch size, accumulation, mixed precision and checkpointing;
the protocol is unchanged.

`ZooTrainer` (in `src/st1/zoo/trainer.py`) wraps the existing encoder training
path for the nested protocol. By default the artifact policy is
`save_checkpoints: false` / `checkpoint_policy: references_only`: outer fit
artifacts record model/tokenizer references and metadata (`model_reference/`)
instead of duplicating large weights, and `predict_proba` requires an actually
saved checkpoint when prediction is needed. Setting `save_checkpoints: true`
persists checkpoints under `model/`. Candidate failures are captured as
structured failure records rather than being silently dropped.

## Frozen evaluation protocol and leakage sequence

The experiment reuses the repository's frozen nested protocol primitives
(`prepare_nested_data`, `build_outer_splits`, `build_inner_splits`,
`calibrate_thresholds`, `evaluate_predictions`) for 5 outer x 3 inner
document-grouped folds at seed 42, with document clustering/leakage auditing,
inner-fold-only candidate selection using `micro_f1`, and separate truth
artifacts.

For each outer fold, `src/st1/zoo/protocol.py` enforces this order:

1. Outer-validation gold is not passed to training or prediction code. Gold
   columns are stripped from the outer-training frame before the outer predictor
   is called.
2. Each candidate trains only on outer-training data across the three inner
   folds, producing inner-OOF predictions, inner-only thresholds and candidate
   metrics.
3. Phase B selects the ensemble subset, weights and per-label thresholds from
   inner-OOF predictions and inner gold only. Valid pairs, all valid triples and
   any larger configured subsets are evaluated. The decision is frozen and
   hashed (`decision.json`) with `calibrated_on="inner_oof"`, inner OOF
   fingerprint, config fingerprint and `frozen=true`.
4. Only after the frozen decision exists are outer-validation predictions
   generated/loaded for the candidates and evaluated with the frozen decision.
5. Outer-validation truth is written and metrics/diagnostics are computed after
   outer prediction artifacts are frozen.

The protocol also persists a `split_manifest.parquet` and fold metadata hashes,
and fails a fold if the frozen ensemble selected a candidate that subsequently
fails on outer prediction.

## Phase B — Ensemble methods and artifacts

`src/st1/ensemble/` contains:

- `alignment.py`: validates prediction frames (label order, probability matrix
  shape, finite values in `[0, 1]`, sample IDs, no duplicates) and aligns
  prediction frames by stable sample ID;
- `voting.py`: soft voting, weighted soft voting with weight validation,
  constraints and normalization, probability averaging and threshold utilities;
- `selection.py`: inner-OOF-only subset/weight/threshold selection,
  `freeze_decision`, `verify_frozen_decision` and `evaluate_frozen_ensemble`;
- `diagnostics.py`: per-model metrics, diversity/pairwise disagreement, error
  overlap and ensemble-vs-model improvement/degradation summaries.

A run directory contains: `experiment_config.json`, `environment.json`,
`model_results.csv`, `per_label_metrics.csv`, `ensemble_results.csv`,
`fold_metrics.json`, `run_summary.json`, `ensemble_weights.json`,
`ensemble_thresholds.json`, `ensemble_oof.parquet`, `model_histories.json`,
`report.md`, `manifest.json`, `checksums.sha256`, `artifacts.zip`,
`packaging.json`, `split_manifest.parquet`, `cluster_audit.json`,
`dataset_manifest.json`, `state.json`, plus per-candidate/per-fold artifacts
under `outer/outer_XX/candidates/<id>/` and
`outer/outer_XX/ensemble/` (decisions, probabilities, predictions, metrics,
histories, threshold artifacts and failure records). New run directories are
unique and never overwritten. `verify_run_manifest` checks artifact hashes and
`checksums.sha256`; `artifacts.zip` includes the manifest and checksums and its
own hash is stored externally in `packaging.json`.

## Configuration, resume and CLI

```bash
python scripts/09_zoo_ensemble.py --list-config
python scripts/09_zoo_ensemble.py --dry-run --data data/processed/en_st1_train.parquet
python scripts/09_zoo_ensemble.py \
  --data data/processed/en_st1_train.parquet \
  --runs-root runs/zoo --candidate e2_xlmr_para --dry-run
```

On Kaggle, omit local paths and run the notebook. The CLI exit codes are:
`0` success, `2` cluster-audit block, `3` configuration/data error, `4` runtime
error, `5` artifact/resume mismatch.

Before resuming a completed run, `state.json` fingerprints (config, source,
dataset, split, candidates, seed) must match the current run, and each outer
fold is reused only if `fold_meta.json` and its artifact hashes match. A
tampered or stale fold is regenerated; a run with a different config
fingerprint is refused. The notebook scans its runs root for matching
`experiment_config.json` fingerprints, refuses ambiguous matches, never resumes
a mismatched fingerprint/source, and passes `--run <dir> --resume` explicitly.
Dry runs are written under a separate audit directory.

## Kaggle notebook and private repository authentication

`notebooks/model_zoo_ensemble_experiment.ipynb` contains 14 sections:
overview/contract, environment/GPU, secure GitHub authentication, repository
checkout, Kaggle input discovery, dataset audit/validation, experiment
configuration and resume fingerprint validation, Model Zoo execution,
individual model evaluation, prediction alignment validation, ensemble
selection on inner folds, outer-fold ensemble evaluation, final report, and
artifact packaging/export. It writes only under `/kaggle/working` and reads the
attached competition release from `/kaggle/input`.

The GitHub repository is private. The notebook retrieves `GITHUB_TOKEN` from
the Kaggle Secrets API (`kaggle_secrets.UserSecretsClient().get_secret`) and
never prints, writes or embeds the value in a Git URL, command argument or
artifact. For clone/fetch it creates a temporary `GIT_ASKPASS` helper containing
no token (it reads `ST1_GITHUB_TOKEN` from a subprocess-only environment copy),
sets `GIT_TERMINAL_PROMPT=0`, disables stored credential helpers, redacts
command output, and removes the helper directory and token references in a
`finally` block. If the secret is missing or empty, the notebook stops with a
clear error. **Auth behavior has not been executed in Kaggle locally**; it is
covered by notebook contract tests with a mocked Secrets API. The live clone/fetch
is the authentication check when run on Kaggle.

Checkout is restricted to `exp-ensemble-model-zoo` from
`https://github.com/KarimNabil00/SemEval_Framing_in_Text.git`; no fallback to
`main` or an uploaded snapshot. Existing clean checkouts are fetched and
fast-forwarded only; a non-Git directory, wrong origin, dirty tracked files,
local commits diverging from `origin/exp-ensemble-model-zoo`, or missing branch
stop the notebook. Internet must be enabled on Kaggle for the private checkout
and editable install (`.[train]`).

## Tests run locally

- `tests/test_ensemble_units.py`: alignment/validation, probability and weight
  edge cases, soft/weighted voting, normalization, grid/threshold selection,
  inner-only selection/freeze/verify/evaluate, diagnostics.
- `tests/test_zoo_config_artifacts.py`: config resolution/canonical candidate
  list/profiles, fingerprints, environment capture, manifest/checksums/ZIP
  tamper detection, unique run directories, trainer failure capture and
  reference vs saved-checkpoint behavior, CLI `--list-config` and bad-profile
  exit codes.
- `tests/test_zoo_protocol.py`: synthetic end-to-end runs using a fake trainer:
  all required artifacts and ZIP, metric recomputation, inner-only leakage
  sequence and outer-label invariance, resume reuse plus tamper regeneration and
  fingerprint refusal, failed-candidate honesty, fold error on selected outer
  failure, non-overwriting unique runs.
- `tests/test_zoo_notebook_contract.py`: nbformat validity, 14 sections, cell
  compilation, branch/checkout/no-fallback contract, secret retrieval and temp
  auth helper cleanup (mocked), redaction/no credential literals, fingerprint
  checks, CLI wiring, `/kaggle/working` boundaries and honest-scope markers.

All tests are offline and use synthetic data or mocks. They verify code and
orchestration behavior, not pretrained model quality or official performance.
