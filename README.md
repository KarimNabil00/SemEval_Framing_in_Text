# SemEval-2027 Task 9 — Subtask 1 (Framing in Text, English)

Paragraph-level multi-label classification of news framing. This repository is the
course project and the competition submission pipeline for **Subtask 1 only**:
given a paragraph of an English news article, predict which of the 14 framing
dimensions it expresses (or none).

- Task: <https://semeval2027-task9.github.io/>
- Scored classes: the 14 frames **plus** an implicit `None` class for paragraphs
  with no framing. Micro-F1 and macro-F1 are reported.
- Training data: 96 articles / 1,036 paragraphs (24.9% frameless).
- Dev input: 55 articles / 558 paragraphs.

## Results

| Experiment | Model | Dev / OOF micro-F1 | OOF macro-F1 | Status |
|---|---|---|---|---|
| `e1_tfidf` | TF-IDF (word 1-2 + char 3-5) + OvR logistic regression | **0.347** | **0.265** | done, CPU |
| `e2_xlmr_para` | XLM-R base, paragraph only | — | — | planned |
| `e3_xlmr_title` | XLM-R base, title + paragraph | — | — | planned |
| `e4_xlmr_ctx` | XLM-R base, title + neighbour paragraphs | — | — | planned |
| `e5_xlmr_docaux` | `e4` + document-level auxiliary loss | — | — | planned |
| `e6_roberta_ctx` | RoBERTa base, title + neighbours (backbone swap) | — | — | planned |

`e1` numbers are 5-fold **document-grouped** cross-validation on the 1,036
labelled paragraphs. The organisers' baseline reports 0.458 micro-F1, but that
run used a different, larger data snapshot and a paragraph-level random split,
so it is not directly comparable. Treat our grouped-CV number as the honest
floor and re-run the official baseline on this snapshot before quoting a delta.

## Repository layout

```
configs/            labels.txt, base.yaml, per-experiment YAML
data/               corpus goes here (gitignored); see data/README.md
src/st1/
  data/             readers, offset-safe article loading, dataset builder, grouped CV
  models/           TF-IDF baseline, XLM-R classifier, context composition
  train/            CV orchestration, threshold tuning
  infer/            run-directory loading and inference
  eval/             None-aware metrics + wrapper around the official scorer
  submit/           prediction writer and Codabench zip packager
scripts/            thin CLIs: audit -> build -> train -> predict -> score -> submit
tests/              synthetic-fixture tests (no corpus needed, no GPU)
results/            committed experiment registry and score tables
submissions/        committed prediction zips + submission log
docs/               data notes, decisions, runbook
```

## Setup

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt          # CPU: data, eval, submission
pip install -r requirements-train.txt    # GPU: torch + transformers
pip install -e .
```

The corpus is **not** in this repository and must not be redistributed. Download
it from the task website / Codabench and point the code at the release root:

```bash
export ST1_DATA_ROOT=/path/to/data-fourth-batch-russian-2026_11_1   # bash
$env:ST1_DATA_ROOT = "D:\NLP project\data-fourth-batch-russian-2026_11_1"  # PowerShell
```

Expected layout under the release root:

```
2_training-second-batch-oct-revised/EN/
  subtask-1-annotations.txt
  subtask-1-annotations-with-paragraphs.txt
  raw-documents/*.txt
3_dev-set-nov-release/EN/
  subtask-1-participant.txt
  raw-documents/*.txt
```

## Reproduce

```bash
python scripts/01_audit_data.py                 # shapes, labels, offset checks
python scripts/02_build_dataset.py              # -> data/processed/*.parquet
python scripts/03_train.py --exp e1_tfidf       # grouped CV + full-data fit
python scripts/06_make_submission.py \
  --run runs/<timestamp>_e1_tfidf \
  --participant $ST1_DATA_ROOT/3_dev-set-nov-release/EN/subtask-1-participant.txt \
  --raw-dir     $ST1_DATA_ROOT/3_dev-set-nov-release/EN/raw-documents \
  --out submissions/dev_e1_tfidf.zip
```

Or via `make` (see `Makefile`):

```bash
make audit build train EXP=e1_tfidf
make submission RUN=runs/<timestamp>_e1_tfidf
```

Training a transformer is meant for Colab/Kaggle:

```bash
python scripts/03_train.py --exp e4_xlmr_ctx --folds 5
```

Upload `data/processed/en_st1_train.parquet` to Drive once, and copy the run
directory back afterwards. Keep the GPU session short and resumable.

## Leakage-safe nested evaluation

`scripts/08_nested_eval.py` estimates generalisation with grouped nested CV
(5 outer × 3 inner folds by default, `configs/base.yaml`):
outer folds are built from Phase 3A document clusters (build-time audit), every
outer fold retrains with a fixed epoch count chosen on inner folds, and
per-label thresholds are calibrated on inner out-of-fold predictions only. The
outer validation labels are touched exactly once, after predictions are frozen.

```bash
# Audit + split plan only; no model fitting
python scripts/08_nested_eval.py --exp e2_xlmr_para --dry-run

# Full nested evaluation (no deployment model is fitted)
python scripts/08_nested_eval.py --exp e2_xlmr_para

# Explicit deployment fit after the nested estimate
python scripts/08_nested_eval.py --exp e6_roberta_ctx --fit-final

# Resume an interrupted run (all input hashes and the source fingerprint must match)
python scripts/08_nested_eval.py --run runs/<timestamp>_nested_e2 --resume
```

The run directory records the cluster audit, canonical split manifest, dataset
and config hashes, inner OOF and outer predictions (never gold labels),
per-fold/per-label metrics and cluster-bootstrap intervals. Candidate selection
defaults to inner-OOF micro-F1 (`nested.candidate_selection_metric`) but macro-F1
and per-label scores are always reported. `micro_f1` is a selection heuristic
here; the official leaderboard ranking rule is still unverified.

Labels with fewer than `nested.calibration.min_positives` (default 10) inner-OOF
positives fall back to the configured threshold and are marked as such in
`thresholds.json`. Inference (`scripts/04_predict.py`) is strict by default: it
fails before loading a model or writing output when the calibration artifact is
missing, legacy or incompatible. Legacy bare-list/dict files for historical runs
are accepted only with the explicit `--allow-legacy-calibration`, which logs a
warning and records `calibrated_on="legacy"` in the output metadata.
`--allow-default-thresholds` is the only path that explicitly accepts 0.5 and is
mutually exclusive with the legacy opt-out. With `--fit-final`, thresholds are
re-derived from the deployed candidate's outer-fold artifacts
(`median_outer`) or a fresh deployment CV on the active seed, and
`st1_meta.json` records the candidate, source folds/hashes and artifact ids.
Final epochs are aggregated only from folds that selected the deployed
candidate. Model identity is also strict by default: a missing `st1_meta.json`
is an error unless `--allow-legacy-model-metadata` is passed explicitly (this is
independent of threshold strictness), and the model artifact named by metadata
is the one loaded and hash-checked. Submission outputs (`06_make_submission.py`)
and prediction outputs (`04_predict.py`) are published transactionally, so a
failed rerun never replaces a good previous ZIP/TSV with a partial result.

`--strict-metrics` recomputes the aggregate scores locally and, with
`--scorer`, checks parity against `scorer-subtask-1.py`. A scorer failure is a
nonzero exit, never a silent fallback; the manifest is downgraded to
`failed_strict_metrics`. Without an official scorer, the strict verdict records
`official_parity: "UNVERIFIED"` and does not claim leaderboard parity.

## Submission format

One `.zip`, one prediction file at the **zip root**, UTF-8, tab-separated:

```
EN_M_TRAIN_130.txt	0	85
EN_M_TRAIN_130.txt	89	381	Capacity_and_resources
EN_M_TRAIN_130.txt	970	1322
```

Rules enforced by `st1.data.validate` and `st1.submit.package`:

- exactly the rows of the participant file, in the same order, same integers;
- labels only from the 14-frame vocabulary;
- never write the string `None` — leave the field empty;
- one file at the root of the zip (no enclosing folder).

## Key data facts

- Character offsets refer to the raw file **with CRLF and BOM preserved**. Read
  with `encoding="utf-8", newline=""`. Normalising line endings shifts offsets.
- `-` in `subtask-1-annotations-with-paragraphs.txt` and an empty field in
  `subtask-1-annotations.txt` both mean "no framing".
- 4 of 1,036 training slices do not match the stored paragraph text (known
  off-by-one in `EN_M_TRAIN_19` plus intra-paragraph `\r`). Training uses the
  paragraph column, which is authoritative.
- The dev `raw-documents` folder contains 20 articles that are not in the ST1
  participant file (they belong to Subtask 2). Always drive inference from
  `subtask-1-participant.txt`.

More detail: [`docs/data_notes.md`](docs/data_notes.md).

## Design decisions

Short version: XLM-R base (data is small), grouped CV (no article leakage),
train on frameless paragraphs (the baseline drops them, but `None` is scored),
per-label thresholds tuned on out-of-fold predictions, context = title +
neighbours as the main modelling lever. Rationale and rejected alternatives:
[`docs/decisions.md`](docs/decisions.md).

## Tests

```bash
pytest -q
```

Tests use synthetic fixtures only, so they run on a CPU-only machine with no
corpus and finish in seconds.

## Licence

Code: MIT. The task corpus is **not** covered by this licence and may not be
redistributed. See `LICENSE`.

## Team

- Mohamed Ehab
- (add teammates)

## Acknowledgements

Starter kit and scorer: SemEval-2027 Task 9 organisers.
