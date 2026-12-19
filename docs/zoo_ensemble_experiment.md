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
| Real transformer training | **NOT RUN locally** | No real training was executed; the repository `data/` contains only `README.md` and no real run artifacts exist yet |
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

### Pinned model revisions, package preflight and dataset fingerprint

The six canonical candidate configs pin immutable Hugging Face commit hashes
for both model and tokenizer (`revision`, `tokenizer_revision`); each revision
is checked to be a 40-character lowercase hex commit (`immutable_hf_commit`
policy) and persisted in resolved candidate training configs,
`experiment_config.json`, `environment.json` and run metadata. Loading a config
with network revision resolution enabled resolves symbolic/empty revisions to
commit hashes and fails with a clear `ModelRevisionError` if resolution is
impossible; with network disabled an unresolved revision fails and names the
candidate and model. Hashes are never invented.

SentencePiece-based tokenizers (`xlm-roberta`, `deberta`) require both
`sentencepiece` and `protobuf`; these are declared in the `train` extra
(`pyproject.toml`, `requirements-train.txt`). Config preflight checks both
packages (mapping the `protobuf` distribution to the importable
`google.protobuf` module) and raises an error naming the candidate, model and
missing package(s) instead of silently skipping a candidate.

The dataset fingerprint hashes every model-relevant input column: paragraph
text, title, labels, stable row/document IDs, split/source flags and context
fields, preserving row order and deterministic serialization. Changing a
title, paragraph, label set or stable ID changes the fingerprint; identical
inputs produce identical hashes.

### Configuration, runtime metadata and resume safety

The deterministic configuration fingerprint covers candidate configs, resolved
model/tokenizer IDs and pinned revisions, split configuration, seeds, training
parameters, the revision policy and result-affecting source (`ZOO_SOURCE_FILES`).
The materialized dataset fingerprint and split-manifest hash are recorded and
checked alongside it in `state.json`/`manifests` and `run_identity`. Host
runtime metadata (Python, PyTorch, CUDA, GPU model/memory, Transformers) is
recorded separately in `environment.json` and is excluded from the deterministic
fingerprints. On resume the recorded runtime is compared field-by-field with
the current runtime: any mismatch raises `RuntimeCompatibilityError` naming the
first changed field and preserving all existing artifacts; it never silently
creates a fresh run or reuses incompatible artifacts.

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
dataset, split, candidates, seed) must match the current run, each outer fold
is reused only if `fold_meta.json` and its artifact hashes match, and recorded
runtime metadata must be compatible with the current host. A tampered or stale
fold is regenerated; a run with a different config fingerprint or runtime is
refused with a named condition and preserved artifacts. The notebook scans its
runs root for matching `experiment_config.json` fingerprints, refuses ambiguous
matches, never resumes a mismatched fingerprint/source, and passes
`--run <dir> --resume` explicitly. Dry runs are written under a separate audit
directory.

Writable output paths (notebook `RUN_DIR_OVERRIDE`, `--run`, `--runs-root`,
resolved notebook roots and audit/export directories) are validated before use:
empty paths, `..` segments, the read-only `/kaggle/input` tree and, on Kaggle,
paths resolving outside `/kaggle/working` (including symlink escapes) are
rejected; supported local absolute/relative workflows remain valid. Run tags
reject path separators and unsafe characters.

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
stop the notebook. The notebook also verifies
`git merge-base --is-ancestor a593959e351fb19eb0e18e268b1ce2e77a0cf5ae HEAD`
and fails loudly if the baseline commit is unavailable or not an ancestor,
recording the baseline SHA and ancestry result in `provenance.json`. Internet
must be enabled on Kaggle for the private checkout and editable install
(`.[train]`).

### Dataset audit inspection (fail closed)

`scripts/01_audit_data.py` produces `data_audit.json`. The notebook inspects
that report with `inspect_data_audit`, which accepts only the documented
released-corpus shape: `train` checked `1036` rows with exactly the four
documented offset mismatches (`EN_TRAIL_1.txt` 2765/3089 and
`EN_M_TRAIN_19.txt` 2135/2643, 2647/3021, 3025/3477), matching stored/sliced
preview relations, consistent schema and, if present, `dev` checked `558` rows
with zero mismatches. Extra or changed mismatches, missing fields/schema
inconsistency or unexpected splits raise `DataAuditError` and fail the
notebook; nothing is repaired. On success it writes
`checks/data_audit_check.json` with status
`PASS_WITH_DOCUMENTED_OFFSET_DEFECTS` and prints the individual defects. This
is separate from the document-cluster leakage audit (`cluster_audit.json`),
which is still checked separately by the dry-run/selection path.

### Packaging integrity order

At the end of a run the protocol writes `run_summary.json`, then builds a
pre-packaging `manifest.json` and `checksums.sha256`, creates `artifacts.zip`
from that coherent snapshot, writes `packaging.json` with the archive's
SHA-256, updates `run_summary.json` with `packaging_status: "PACKAGED"` and the
packaging record, updates state, and finally rebuilds `manifest.json` and
`checksums.sha256` over the final on-disk files. The archive hash is external
to the archive because a file cannot contain its own hash. `verify_run_manifest`
rejects missing, changed or unlisted extra files and verifies that
`checksums.sha256` matches the manifest artifact list; the notebook and
protocol verify `packaging_status` and `zip_sha256` consistently across
`packaging.json`, `run_summary.json` and the final manifest.

## Calibration, weight search, checkpoint and reproducibility caveats

- **Inner-OOF threshold calibration.** Per-label thresholds are calibrated
  only on inner out-of-fold predictions and inner gold (`calibrated_on` is
  `inner_oof`; outer-validation gold/labels never enter calibration). The
  effective grid is `0.05` to `0.8` in `0.05` steps with up to two coordinate
  ascent passes optimizing `micro_f1`. Labels with fewer than `min_positives`
  (`10`) positives keep `fallback_threshold = 0.5` with status
  `fallback_low_support`; labels with zero support keep `0.5` with status
  `fallback_undefined`; tuned labels are marked `tuned`. Threshold artifacts
  record this provenance.
- **Weight search and fallback behavior.** For each valid subset (all pairs and
  triples up to `max_models = 3`) weights are searched on the normalized
  simplex grid with step `0.25` subject to `min_weight`/`max_weight`, bounded
  by `max_candidates_per_subset = 64`, with `sum_tolerance = 1e-6`. The
  selection metric is `micro_f1` with the configured deterministic subset
  tie-break `[macro_f1, fewer_models, id]`; tied weight vectors use canonical
  tuple ordering. During weight
  search, predicted labels use the configured fallback threshold (`0.5`) before
  per-label calibration; the chosen subset's weights and calibrated thresholds
  are frozen together in `decision.json` before any outer prediction. If
  weight search is disabled, equal validated weights are used; there is no
  hidden performance claim for either path.
- **References-only checkpoint limits.** The default policy is
  `save_checkpoints: false` / `references_only`: fit artifacts contain
  model/tokenizer references and metadata, not model weights. Such artifacts
  cannot resume an interrupted training fit inside a fold; resume reuses only
  fully completed, hash-validated outer folds and regenerates an incomplete
  fold from scratch (deleting its partial directory). Optimized checkpoints are
  opt-in via `save_checkpoints: true`.
- **Hardware/library reproducibility limits.** Source/config/dataset/split
  fingerprints are deterministic and host runtime metadata is kept separate and
  checked on resume, but bit-identical weights or metrics across different
  CUDA/PyTorch/Transformers versions, GPU models, fp16 numerics or dataloader
  worker scheduling are not guaranteed and are not claimed. Runtime changes on
  resume fail explicitly with preserved artifacts.
- **Remaining caveats.** This is an exploratory outer-validation protocol; no
  improvement, statistical significance or official leaderboard score is
  claimed. Documented corpus offset defects are reported, not repaired. Live
  Kaggle Secrets/private GitHub authentication and real GPU training are not
  verifiable locally; synthetic tests exercise orchestration with an offline
  fake trainer. Preflight checks for missing packages and unresolved pinned
  revisions fail loudly rather than skipping a candidate.

## Pre-run expectations (Kaggle T4)

The frozen 5 outer x 3 inner protocol implies **120 fits**:
6 candidates x 5 outer folds x (3 inner-fold fits + 1 fixed-epoch outer fit).
No protocol dimension is reduced and fits are not cached across outer folds.
Each fit runs up to 8 epochs (minimum 4, early-stopping patience 2, linear
schedule, seed 42). Effective `t4_16gb` candidate settings (all fp16):

| Candidate | Base model | Input | max_length | micro-batch x grad_accum | effective batch | lr | grad ckpt | workers |
|---|---|---|---|---|---|---|---|---|
| `e2_xlmr_para` | `FacebookAI/xlm-roberta-base` | paragraph | 256 | 8 x 2 | 16 | 2e-5 | no | 0 |
| `e3_xlmr_title` | `FacebookAI/xlm-roberta-base` | title | 320 | 8 x 2 | 16 | 2e-5 | no | 0 |
| `e6_roberta_ctx` | `roberta-base` | title_neighbours | 384 | 4 x 4 | 16 | 2e-5 | no | 0 |
| `e7_deberta_v3_base` | `microsoft/deberta-v3-base` | title_neighbours | 384 | 4 x 4 | 16 | 2e-5 | yes | 2 |
| `e8_roberta_large` | `FacebookAI/roberta-large` | paragraph | 256 | 4 x 4 | 16 | 1e-5 | yes | 2 |
| `e9_electra_base` | `google/electra-base-discriminator` | title | 320 | 16 x 2 | 32 | 3e-5 | no | 2 |

**T4 16 GB memory and runtime risks.** `e8_roberta_large` is the largest model
and is the most likely OOM risk even with gradient checkpointing; the
384-token `e6`/`e7` candidates and `e9`'s effective batch 32 also put pressure
on 16 GB. The configured `low_memory_gpu` profile reduces batch sizes and
enables gradient checkpointing (with `e8` lr `1e-5`) when GPU memory is at most
12 GB; if the selected profile still OOMs, the failure is recorded with its
stage/error and never silently dropped. A selected candidate failing during
outer fit fails that fold; unselected candidate failures are recorded and the
run reports `complete_with_candidate_failures`. Wall-clock time is dominated
by 120 fits of 8-epoch-capacity training and is not estimated from hardware
benchmarks here.

**Candidate order and smoke-test procedure.** Candidates run in the
pre-declared config order `e2`, `e3`, `e6`, `e7`, `e8`, `e9` within each outer
fold; outer folds run sequentially. Recommended smoke test (without reducing
the protocol and without running a pilot in this repository): run the offline
unit/contract suite, `python scripts/09_zoo_ensemble.py --list-config`, the
notebook dry run (validates configuration fingerprints, dataset audit,
document-cluster audit and splits in a separate audit directory), and verify
package preflight plus pinned revisions. A real GPU pilot must be a full
canonical run in a new run directory; restricting `--candidate` changes the
configuration fingerprint and is a separate run. **Resume expectations:**
completed hash-validated outer folds are reused with zero retraining; partial
folds are regenerated from scratch under `references_only`; configuration,
source, dataset, split, seed or runtime mismatches fail closed while preserving
existing artifacts. No training, real Kaggle auth or GPU run was executed
locally.

## Tests run locally

- `tests/test_ensemble_units.py`: alignment/validation, probability and weight
  edge cases, soft/weighted voting, normalization, grid/threshold selection,
  inner-only selection/freeze/verify/evaluate, diagnostics.
- `tests/test_zoo_config_artifacts.py`: config resolution/canonical candidate
  list/profiles, immutable revision pinning/resolution and unresolved failure,
  package preflight naming candidate/package, source-coverage fingerprint,
  runtime metadata separation and compatibility rejection, dataset fingerprint
  title/text/label/ID coverage, environment capture, manifest/checksums/ZIP
  tamper/extra-file detection, unique run directories, trainer failure capture
  and reference vs saved-checkpoint behavior, CLI `--list-config` and
  bad-profile exit codes.
- `tests/test_zoo_protocol.py`: synthetic end-to-end runs using a fake trainer:
  all required artifacts and ZIP with packaging order/archive-hash chain,
  metric recomputation, inner-only leakage sequence and outer-label invariance,
  resume reuse plus tamper regeneration and fingerprint refusal, runtime-change
  resume refusal with preserved artifacts, interrupted-fold regeneration,
  failed-candidate honesty, fold error on selected outer failure,
  non-overwriting unique runs.
- `tests/test_zoo_paths_data_audit.py`: writable output path validation
  (absolute escapes, `..`, `/kaggle/input`, symlink escape, valid local paths,
  run tags) and fail-closed data audit inspection (documented four mismatches,
  extra/changed mismatches, missing fields/schema inconsistency, dev split).
- `tests/test_zoo_notebook_contract.py`: nbformat validity, 14 sections, cell
  compilation, branch/checkout/no-fallback contract, baseline ancestry
  verification/provenance, secret retrieval and temp auth helper cleanup
  (mocked), redaction/no credential literals, fingerprint checks, path-policy
  wiring, data-audit inspection wiring, notebook Ruff cleanup contract, CLI
  wiring, `/kaggle/working` boundaries, honest-scope markers and
  calibration/pre-run documentation markers.

All tests are offline and use synthetic data or mocks. They verify code and
orchestration behavior, not pretrained model quality or official performance.
