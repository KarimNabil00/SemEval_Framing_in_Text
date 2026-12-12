# Runbook

## One-time setup

```bash
pip install -r requirements.txt
pip install -e .
export ST1_DATA_ROOT=/path/to/data-fourth-batch-russian-2026_11_1
python scripts/01_audit_data.py
python scripts/02_build_dataset.py
```

Expected audit output: 1,036 train paragraphs / 96 docs / 24.9% frameless;
558 dev paragraphs / 55 docs; 4 offset mismatches (known, documented).

## Train

CPU baseline:

```bash
python scripts/03_train.py --exp e1_tfidf
```

Transformer (Colab/Kaggle):

```bash
python scripts/03_train.py --exp e4_xlmr_ctx --folds 5
```

Each run writes `runs/<timestamp>_<exp>/` with the resolved config, git SHA,
CV metrics, thresholds, OOF probabilities and per-label scores.

## Nested evaluation (leakage-safe estimate)

```bash
python scripts/08_nested_eval.py --exp e2_xlmr_para --dry-run   # audit + splits only
python scripts/08_nested_eval.py --exp e2_xlmr_para             # outer/inner CV
python scripts/08_nested_eval.py --exp e6_roberta_ctx --fit-final
```

Rules enforced by the CLI and `st1.train.nested`:

- clusters come from `st1.data.splits.document_clusters` and are audited first;
  `require_audit_pass: true` aborts on violations unless
  `--allow-audit-violations` is passed explicitly;
- candidate selection, epoch count and thresholds only ever see inner folds;
- outer predictions are hashed and frozen before gold labels are read; the
  digest is re-checked before the fold is marked complete;
- the deployment model is trained only with `--fit-final` (mutually exclusive
  with `--dry-run`);
- `--strict-metrics` recomputes micro/macro-F1; `--scorer` adds provided-scorer
  parity. Scorer errors propagate as nonzero exits and leave the manifest
  `failed_strict_metrics`, never `complete`. Without `--scorer`, official parity
  remains `UNVERIFIED`.
- `--fit-final` writes `st1_meta.json` recording the deployed candidate, the
  calibration method, the source outer folds and the artifact hashes. The
  deployed candidate is the modal outer-fold winner (alphabetical name
  tie-break). Final epoch counts are aggregated **only** from folds that
  selected that exact candidate (median, rounded, and at least 2 candidate-specific
  outer folds); borrowing epochs
  from a different candidate is refused, and too few candidate-specific folds
  is a hard error. With `median_outer`, thresholds are combined only from outer
  folds that actually selected the deployed candidate; mixing candidates is
  refused, and too few eligible folds is a hard error. With `deployment_cv`,
  thresholds come from a fresh cross-validation of the deployed candidate over
  the full labelled training split, using the same candidate-consistent epoch
  count and the active seed (`--seed-index`).
- Candidate/epoch/calibration eligibility, source-file existence and source
  hashes are all validated *before* the final model is trained. The model,
  `inference_config.json`, `thresholds.json` and `st1_meta.json` are written in a
  private `.final_fit.staging` directory and published together only after they
  are complete. On failure the staging tree is removed and `state.json` /
  `manifest.json` record `final_fit.status = "failed"`; a partial model cannot
  be mistaken for a completed final fit.
- Resuming a run first invalidates prior final-fit artifacts (`model/`,
  `model.joblib`, `inference_config.json`, `st1_meta.json`, `deployment_cv/`).
  Resuming without `--fit-final` therefore leaves `final_fit.status =
  "not_requested"` and no stale deployment model. Outer/inner evaluation
  artifacts are untouched.

Exit codes: `0` ok, `2` cluster audit blocked, `3` bad config/data path,
`4` runtime/strict-metric failure, `5` artifact mismatch (resume/tamper).

Resume with `--run <dir> --resume`; the dataset, config, split, candidate and
source-fingerprint hashes must match the stored `state.json`. Resuming across a
code or config change in the nested pipeline is refused. An existing
non-resumed `--run` directory requires `--force`, which moves it to
`<name>.bak-<timestamp>`. A resumed fold is reused only when every required
outer/inner artifact exists and passes schema, identity, coverage, hash and
cross-artifact consistency checks.

## Inference thresholds

`scripts/04_predict.py` loads `thresholds.json` strictly by default. It fails
when the artifact is missing, uses the legacy bare-list/dict schema or was
fitted with a different label order/model than the run being scored. Thresholds
are resolved *before* the model runs and before any `.npy`/`.tsv` is written.

When the run has `st1_meta.json`, inference verifies the threshold artifact
schema/run id/hash, metadata `run_id`, the exact model artifact selected by
metadata (including its kind and hash), `inference_config.json`, context mode,
candidate identity and the actual `Predictor` `max_length`. The loaded model
path is compared with the metadata-selected path, so a stale `model.joblib`
cannot shadow a verified encoder directory; ambiguous runs with both artifact
types and no metadata are rejected. Model output must be a finite `(rows, 14)`
matrix in canonical label order.

`st1_meta.json` also records a canonical `inference_config_id`: SHA-256 over the
config serialized with sorted keys, compact separators and UTF-8 (the same
`sha256_json` contract used elsewhere). Reformatting/reordering keys is allowed;
changing `context.window`, `context.mode`, `data.max_length`, `experiment` or any
other value is rejected before inference. Runtime-only objects are rejected
rather than stringified.

Threshold strictness and model-metadata strictness are independent. Strict
calibration is the default and can be relaxed only with
`--allow-legacy-calibration` (or the separate `--allow-default-thresholds`
diagnostic); a warning is logged and the output metadata records
`calibrated_on="legacy"`. Strict model metadata is also the default. Historical
runs without `st1_meta.json` require the explicit
`--allow-legacy-model-metadata`; missing metadata is not inferred to be legacy.
Malformed metadata always fails. The legacy-calibration and
default-threshold flags are mutually exclusive; the model-metadata flag is
independent of both.

`scripts/06_make_submission.py` has the same strict defaults and flags. It also
supports `--from-tsv <file>`: the supplied TSV is validated against the
participant file and labels, then packaged without loading a model or running
inference again. The packaged bytes are re-read from the ZIP and compared with
the validated TSV.

Submission outputs are transactional. New files are written to a unique staging
directory, validated, and published with a backup-then-replace strategy. The
metadata file is the commit marker. A failed rerun removes only its own staging
artifacts and leaves a pre-existing ZIP/TSV/metadata byte-identical; on a
successful rerun the old set is replaced together. There is no single atomic
multi-file operation, so if the process is killed mid-publish the hidden
`.*.bak-*` files preserve the previous set for manual recovery.

## Inference config and text contract

`--fit-final` writes two configs. `config.json` is the base nested protocol that
was evaluated; `inference_config.json` is the *selected candidate's* resolved
config. `04_predict.py` prefers `inference_config.json`, so context mode
(`title_neighbours`) and `data.max_length` match the encoder in `model/`.

Training text comes from the whitespace-normalised paragraph column. Participant
inference slices the raw article, which still contains CRLF, tabs and repeated
spaces. `st1.models.context.build_texts` normalises every model-input component
with `normalize_ws`, so the tokenizer sees the same text in both paths. This
touches only model input: stored `text`, row keys and output offsets are
unchanged.

## Seeds and reproducibility

Three independent seed groups are used, and none of them silently override the
others:

- split/order seeds live in the nested config, define clusters and outer/inner
  folds, and are covered by the resume fingerprint;
- `nested.bootstrap.seed` only drives metric confidence intervals;
- training seeds (`train.seeds`) drive weight init, dropout and data order.
  `--seed-index` chooses which entry is used for the deployment fit; the chosen
  value is written to `st1_meta.json` and re-checked at inference.

Given the same dataset, config, seeds and artifacts, orchestration (fold reuse,
candidate/epoch selection, threshold combination, hashing) is deterministic.
Bit-identical transformer weights are **not** guaranteed across GPUs, drivers,
CUDA/cuDNN versions or CPU thread counts; floating-point reduction order can
change results even with a fixed seed. The reproducibility contract is the
recorded config, seeds, dependency versions, git SHA and artifact hashes
(`st1_meta.json`, `state.json`, `manifest.json`), not identical weights. Local
metrics are inner-OOF estimates; the leaderboard objective remains
`UNVERIFIED` until confirmed on Codabench.

## Score on dev (once gold is released)

```bash
python scripts/05_score.py \
  --gold "$ST1_DATA_ROOT/3_dev-set-nov-release/EN/subtask-1-annotations.txt" \
  --pred submissions/dev_e4.tsv \
  --out-dir results/e4_dev \
  --scorer third_party/scorer-subtask-1.py \
  --frames configs/labels.txt
```

`05_score.py` also checks that the prediction keys match the gold keys and
warns about missing/extra rows.

## Build a submission

```bash
python scripts/06_make_submission.py \
  --run runs/<timestamp>_e4_xlmr_ctx \
  --participant "$ST1_DATA_ROOT/3_dev-set-nov-release/EN/subtask-1-participant.txt" \
  --raw-dir     "$ST1_DATA_ROOT/3_dev-set-nov-release/EN/raw-documents" \
  --out submissions/dev_e4.zip
```

The command predicts, validates the row set/order/labels, packages the zip and
writes `submissions/dev_e4.json` with the run id and prediction statistics.

To package a TSV that was already produced (and already passed strict
calibration/metadata checks) without running inference a second time:

```bash
python scripts/06_make_submission.py \
  --from-tsv submissions/dev_e4.tsv \
  --participant "$ST1_DATA_ROOT/3_dev-set-nov-release/EN/subtask-1-participant.txt" \
  --out submissions/dev_e4.zip
```

`--from-tsv` still validates the TSV against the participant file and the label
vocabulary, and re-reads the ZIP member to prove the checked bytes are the
packaged bytes.

`data/processed` can be deleted to save space, but doing so prevents a direct
`--resume` of the nested run until the dataset is rebuilt with
`scripts/02_build_dataset.py`. Never delete the final model, `thresholds.json`,
`st1_meta.json`, manifests, split audit, participant prediction or submission
artifacts, and never delete anything under `results/kaggle/`.

## Pre-upload checklist

- [ ] `submissions/*.zip` contains exactly one file, at the root.
- [ ] Row count equals the participant file (558 on dev).
- [ ] No `None` string anywhere in the TSV.
- [ ] Every label is in `configs/labels.txt`.
- [ ] Predictions came from a committed config + git SHA (recorded in
      `results/experiments.csv`).
- [ ] Codabench: click **Add to leaderboard** after the automatic score appears.
- [ ] Log the score and submission id in `submissions/README.md`.

## Test-phase day

1. Download the new participant file and raw documents.
2. Run `02_build_dataset.py` (dev split is replaced; training data unchanged).
3. Predict with the chosen run.
4. Validate and zip.
5. Upload early; the daily limit is easy to hit while debugging.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| offset mismatches in the hundreds | raw read with newline translation or BOM stripped | `encoding="utf-8", newline=""` |
| scorer says labels invalid | `None` or a space-separated label emitted | use `configs/labels.txt`, leave frameless rows empty |
| scorer says key mismatch | rows filtered/reordered | always write from the participant file |
| empty predictions on dev | text sliced from the wrong raw folder | 20 dev articles are Subtask 2; use the participant file |
| CUDA OOM | batch too large for context mode | lower `batch_size`, raise `grad_accum` |
