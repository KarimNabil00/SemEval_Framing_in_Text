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
