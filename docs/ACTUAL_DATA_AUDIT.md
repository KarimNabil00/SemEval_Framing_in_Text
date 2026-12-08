# Actual data audit — SemEval-2027 Task 9 Subtask 1 (English)

Audit date: 2026-12-06  
Scope: released training and development data only; no model training, no submissions, no dataset redistribution.  
Source of truth: the extracted release currently in the workspace, audited with the repository's existing `scripts/01_audit_data.py` and `scripts/02_build_dataset.py`. No source file, config, dataset file, or existing report was modified.

## 1. Dataset roots

There are two valid roots in this workspace:

| Root | Path |
|---|---|
| Release root | `D:\NLP PROJECT V2\data-fourth-batch-russian-2026_11_1` |
| Dataset root containing the numbered folders | `D:\NLP PROJECT V2\data-fourth-batch-russian-2026_11_1\data` |

The released numbered folders are nested under an extra `data/` level:

```text
D:\NLP PROJECT V2\data-fourth-batch-russian-2026_11_1\
└── data\
    ├── 1_initial-training-data\
    ├── 2_training-second-batch-oct-revised\
    │   └── EN\
    ├── 3_dev-set-nov-release\
    │   └── EN\
    └── 4_training-russian-nov\
```

`st1.data.build._find_drop()` searches both the supplied root and a nested `data/` directory, so `--data-root` works with either path. The audit was run with both and produced identical statistics.

## 2. Files verified

| Required item | Path under the dataset root | Status |
|---|---|---|
| Training annotations | `2_training-second-batch-oct-revised/EN/subtask-1-annotations.txt` | present; 1,036 rows |
| Training annotations with paragraphs | `2_training-second-batch-oct-revised/EN/subtask-1-annotations-with-paragraphs.txt` | present; 1,036 rows |
| Training raw documents | `2_training-second-batch-oct-revised/EN/raw-documents/` | present; 96 `.txt` files |
| Development participant file | `3_dev-set-nov-release/EN/subtask-1-participant.txt` | present; 558 rows |
| Development raw documents | `3_dev-set-nov-release/EN/raw-documents/` | present; 75 `.txt` files |

No required file is missing.

Important: there is **no Subtask 1 gold annotation file in the development release**. The dev release contains the participant input and raw documents, but no ST1 labels. An independent dev score is therefore not possible from this release.

## 3. Commands used

```powershell
cd "D:\NLP PROJECT V2\SemEval_Framing_in_Text-main\SemEval_Framing_in_Text-main"

python scripts/01_audit_data.py `
  --data-root "D:\NLP PROJECT V2\data-fourth-batch-russian-2026_11_1"

python scripts/01_audit_data.py `
  --data-root "D:\NLP PROJECT V2\data-fourth-batch-russian-2026_11_1\data"
```

Dataset construction was run to a temporary directory so that no repository data file was created or overwritten:

```powershell
python scripts/02_build_dataset.py `
  --data-root "D:\NLP PROJECT V2\data-fourth-batch-russian-2026_11_1" `
  --out-dir "C:\Users\Shehab\AppData\Local\Temp\opencode\st1_phase2_processed"
```

Output:

```text
train: 1036 rows, 96 docs
dev:    558 rows, 55 docs
```

## 4. Dataset statistics

| Metric | Reported in `docs/data_notes.md` | Actual |
|---|---:|---:|
| Training articles | 96 | 96 |
| Training paragraphs | 1,036 | 1,036 |
| Frameless training paragraphs | 258 | 258 (24.9%) |
| Training label assignments | 1,244 | 1,244 |
| Mean labels per training paragraph | 1.20 | 1.2008 |
| Max labels per training paragraph | 6 (per docs) | **5** |
| Development articles | 55 | 55 |
| Development participant paragraphs | 558 | 558 |
| Training offset mismatches | 4 / 1,036 | 4 / 1,036 |
| Development offset mismatches | — | 0 / 558 |

Paragraph counts:

| Statistic | Training | Development |
|---|---:|---:|
| Documents | 96 | 55 |
| Paragraphs | 1,036 | 558 |
| Paragraphs/document mean | 10.79 | 10.15 |
| Paragraphs/document median | 8 | 9 |
| Paragraphs/document min | 2 | 4 |
| Paragraphs/document max | 38 | 17 |
| Paragraph length mean (words) | 52.84 | 53.73 |
| Paragraph length median (words) | 49 | 52 |
| Paragraph length p90 (words) | 92.5 | 87 |
| Paragraph length p99 (words) | 159 | 126.9 |
| Paragraph length max (words) | 259 | 161 |
| Paragraphs under 3 words | 2 (both frameless) | 0 |

Labels per training paragraph:

```text
0 labels: 258
1 label:  435
2 labels: 247
3 labels:  71
4 labels:  23
5 labels:   2
```

## 5. Label distribution

The training label counts match `docs/data_notes.md` exactly.

| Label | Count | % of training paragraphs |
|---|---:|---:|
| Security_and_defense | 184 | 17.8 |
| Political | 181 | 17.5 |
| Health_and_safety | 106 | 10.2 |
| Quality_of_life | 103 | 9.9 |
| Policy_prescription_and_evaluation | 83 | 8.0 |
| Economic | 82 | 7.9 |
| Capacity_and_resources | 77 | 7.4 |
| Crime_and_punishment | 77 | 7.4 |
| External_regulation_and_reputation | 76 | 7.3 |
| Legality_Constitutionality_and_jurisprudence | 72 | 6.9 |
| Morality | 63 | 6.1 |
| Fairness_and_equality | 61 | 5.9 |
| Public_opinion | 46 | 4.4 |
| Cultural_identity | 33 | 3.2 |
| **None / frameless** | **258** | **24.9** |

The most frequent co-occurrence is `Political` + `Security_and_defense`: 31 paragraphs contain both. Of those, 19 contain exactly those two labels. The documentation's “31 paragraphs” figure is correct under the “both present” definition.

## 6. Annotation integrity

- `subtask-1-annotations.txt` and `subtask-1-annotations-with-paragraphs.txt` have the **same key set**, the **same labels**, and **zero label disagreements**.
- Both files contain exactly **1,036 rows** and **96 documents**.
- Both files contain **258 empty-label rows**.
- Both files contain **1,244 label assignments**.
- Exactly the 14 canonical labels are used; there are **no unknown labels** and no accidental `None` label.
- There are **zero duplicate `(doc_id, start, end)` keys**.
- There are **zero malformed rows**; field counts are consistent with the number of labels.
- The dev participant file has exactly 3 fields on all 558 rows and contains no labels.

## 7. Offset mismatches

The count `4 / 1,036` is correct. Training offset integrity is **1,032 / 1,036**. The development set has **0 / 558** mismatches.

The release documentation describes the four exceptions inaccurately:

| Document | Span | Actual mismatch |
|---|---|---|
| `EN_TRAIL_1.txt` | 2765–3089 | The raw slice normalizes to the stored paragraph text **minus the final `)`**. The span end is one character short. The raw span does contain CRLF sequences, but the visible length mismatch is the missing trailing character, not merely an intra-paragraph `\r`. |
| `EN_M_TRAIN_19.txt` | 2135–2643 | The raw slice starts one character late; the stored paragraph has the leading character. |
| `EN_M_TRAIN_19.txt` | 2647–3021 | The raw slice starts one character late; the stored paragraph has the leading character. |
| `EN_M_TRAIN_19.txt` | 3025–3477 | The raw slice starts one character late; the stored paragraph has the leading character. |

Therefore:

- `EN_M_TRAIN_19` has **three** shifted spans, not two as stated in `docs/data_notes.md`.
- `EN_TRAIL_1` is best described as a one-character-short end offset with a missing trailing `)`, not only an intra-paragraph `\r` issue.

Training uses the authoritative paragraph column, so these four offset defects do not corrupt the training text. Raw slicing is only needed at inference.

## 8. Duplicate paragraphs and near-duplicate articles

There is **no exact paragraph-text overlap between train and dev**. There are, however, duplicate paragraph texts **within** each split:

| Split | Duplicate groups | Rows involved | Cross-document? |
|---|---:|---:|---|
| Training | 7 | 14 | yes, all groups cross documents |
| Development | 1 | 3 | yes, across `EN_M_TRAIN_120`, `EN_M_TRAIN_152`, `EN_M_TRAIN_158` |

The most significant training case is `EN_M_TRAIN_37.txt` and `EN_M_TRAIN_72.txt`: they share **5 of 8 paragraph hashes** (Jaccard 0.455), so they are effectively near-duplicate articles. All three duplicate training document pairs are split across different folds by the repository's standard seed-42 document-grouped split. This is a real, if small, grouped-CV leakage path; detailed fold implications are in `docs/EXPERIMENT_RECONCILIATION.md`.

Cross-split exact checks:

| Check | Result |
|---|---:|
| Exact paragraph-text hash overlap train/dev | 0 |
| Document-ID overlap train/dev | 0 |
| Full raw-article SHA-256 overlap train/dev | 0 |
| Exact title-hash overlap train/dev | 0 |

The dev `raw-documents/` folder contains **75** articles. Of these, **20** are not in `subtask-1-participant.txt` and belong to Subtask 2. Dev construction must always be driven by the participant file, never by globbing the raw folder.

## 9. Encoding and format facts

- Training raw documents with UTF-8 BOM: **3 / 96**.
- Development raw documents with UTF-8 BOM: **0 / 75**. The documentation's “several dev documents” is not true for this release.
- Training raw documents containing CRLF: **92 / 96**.
- Development raw documents containing CRLF: **75 / 75**.
- Offsets include BOM and CRLF; raw articles must be read with `encoding="utf-8", newline=""`.

## 10. Parquet validation

The builder produced:

```text
en_st1_train.parquet: (1036, 13)
en_st1_dev.parquet:   (558, 13)
```

Columns:

```text
doc_id, para_idx, start, end, text, title, labels, n_labels,
source, split, is_labeled, offset_ok, text_sha1
```

Checks:

| Check | Result |
|---|---|
| Train shape | `(1036, 13)` |
| Dev shape | `(558, 13)` |
| Exactly 14 target labels | yes |
| Target matrix shape | `(1036, 14)` |
| Target matrix dtype | `int8` |
| Target matrix values | `{0, 1}` |
| Target matrix sum | 1,244 |
| All-zero target rows | 258 |
| `None` string in target labels | 0 |
| Unknown labels in target labels | 0 |
| NaN in target matrix | 0 |
| Empty labels remain valid | yes; 258 empty list entries |
| `n_labels` matches label-list length | yes, train and dev |
| Article IDs preserved | yes; 96 train / 55 dev |
| Key set preserved vs source files | yes |
| Row order preserved vs source files | yes |
| Empty/blank paragraph text | 0 |
| Duplicate `(doc_id, start, end)` rows | 0 |
| Train offset mismatches | 4, as documented above |
| Dev offset mismatches | 0 |
| Train/dev document-ID overlap | 0 |
| Train/dev exact paragraph-text overlap | 0 |

The 14-dimensional target matrix is correct. Empty labels remain valid all-zero rows. There is no accidental 15th `None` class in the matrix.

The `labels` column is stored as an object column of arrays when read back with pandas; `st1.data.build.load_dataset()` restores ordinary Python lists. This does not affect the target matrix.

### Generated statistics caveat

`en_st1_dev_stats.json` reports **0 for all dev word-length statistics** because `dataset_stats()` computes word counts only on the labelled subset, and the dev split has no labels. The dev text itself is valid; an independent calculation gives a mean of 53.73 words, median 52, max 161.

## 11. Documentation discrepancies and corrections

| Document | Existing claim | Actual finding |
|---|---|---|
| `docs/data_notes.md` | Maximum 6 labels per training paragraph | Maximum is **5**; two paragraphs have 5 labels. |
| `docs/data_notes.md` | `EN_M_TRAIN_19` has two spans starting one character late | **Three** spans start one character late. |
| `docs/data_notes.md` | `EN_TRAIL_1` is an intra-paragraph `\r` mismatch | The raw span is one character short and the stored text has a trailing `)` that is not in the slice. |
| `docs/data_notes.md` | “Several dev documents” start with a BOM | Development BOM count is **0**. |
| `docs/data_notes.md` | Only cross-split duplicate status is discussed | There are 7 duplicate training groups and 1 dev duplicate group within splits; cross-split exact overlap is zero. |
| `data/README.md` | Numbered folders sit directly under the release root | They are nested under `data/`; the code handles both layouts. |

The headline statistics in `docs/data_notes.md` are correct: 96 articles, 1,036 paragraphs, 258 frameless paragraphs, 24.9%, 1,244 assignments, 55 dev articles, 558 dev paragraphs, 4 training offset mismatches, 75 dev raw articles, and 20 dev raw articles outside the ST1 participant file.

## 12. Validation summary

The dataset passes the core construction checks:

- 96 training articles / 1,036 paragraphs / 258 frameless / 1,244 assignments.
- 55 dev articles / 558 participant paragraphs.
- All 14 canonical labels present; no unknown labels; no `None` class in the 14-column target matrix.
- Empty labels are valid all-zero rows.
- Article IDs, source keys, row order, text, and offsets are preserved.
- No exact train/dev contamination by document ID, paragraph text, raw-article hash, or title hash.
- Dev offsets are fully consistent; the four training offset defects are known and do not affect training text.

Remaining data risks:

- Within-training duplicate paragraphs and the near-duplicate `EN_M_TRAIN_37` / `EN_M_TRAIN_72` pair.
- Seven label/fold cells with fewer than five positives under the standard grouped split.
- No dev gold, so no independent dev evaluation is currently possible.
- Offsets and BOM/CRLF handling remain inference-time risks and must continue to use `newline=""` and BOM preservation.
