# Data notes — Subtask 1, English

Audit of the four released drops, checked on 2026-12-02 against
`data-fourth-batch-russian-2026_11_1`. Reproduce with
`python scripts/01_audit_data.py`.

## Which drop is used for what

| Drop | Content | EN relevance |
|---|---|---|
| `1_initial-training-data` | SemEval-2023 framing data, article-level spans | 54 docs / 252 spans / 907 paragraphs. Positive-only, **no `None`** |
| `2_training-second-batch-oct-revised` | paragraph-level | **96 docs / 1,036 paragraphs** — main training set |
| `3_dev-set-nov-release` | raw text + participant input | **55 docs / 558 paragraphs**, no labels |
| `4_training-russian-nov` | RU paragraphs | out of scope |

Batch 1 is not merged into training. Its README states that unannotated
paragraphs are not evidence of `None`, and it covers only 27.8% of its
paragraphs (252 spans / 907 paragraphs). Merging it naively would teach the
model that most paragraphs are frameless. It is kept as an optional
positive-only auxiliary experiment.

## Training set (batch 2, EN)

- 96 documents, 1,036 paragraphs, 10.8 paragraphs/doc (median 8, range 2–38).
- 258 frameless paragraphs = **24.9%**.
- 1,244 label assignments, mean 1.20 per paragraph (max 6).

| Label | Count | % paragraphs |
|---|---|---|
| Security_and_defense | 184 | 17.8 |
| Political | 181 | 17.5 |
| Health_and_safety | 106 | 10.2 |
| Quality_of_life | 103 | 9.9 |
| Policy_prescription_and_evaluation | 83 | 8.0 |
| Economic | 82 | 7.9 |
| Crime_and_punishment | 77 | 7.4 |
| Capacity_and_resources | 77 | 7.4 |
| External_regulation_and_reputation | 76 | 7.3 |
| Legality_Constitutionality_and_jurisprudence | 72 | 6.9 |
| Morality | 63 | 6.1 |
| Fairness_and_equality | 61 | 5.9 |
| Public_opinion | 46 | 4.4 |
| Cultural_identity | 33 | 3.2 |

Paragraph length: mean 52.8 words, median 49, p90 92.5, p99 159, max 259.
`max_length=256` covers all but a handful of paragraphs; use 320–384 only for
context modes.

Most frequent co-occurrence: `Political` + `Security_and_defense` (31 paragraphs).

## Dev set

- 55 documents, 558 paragraphs, 10.1 paragraphs/doc.
- Document ids 93–166, continuing the training numbering; zero exact duplicate
  paragraph texts against training.
- `raw-documents/` contains **75** articles; 20 are not in
  `subtask-1-participant.txt` and belong to Subtask 2. Build dev from the
  participant file, never by globbing the folder.
- All 558 spans are non-empty; no slices shorter than 3 words.

## Format traps (all handled in `src/st1/data`)

1. **Two no-framing conventions.** `subtask-1-annotations.txt` uses an empty
   field; `subtask-1-annotations-with-paragraphs.txt` uses `-` (258/1,036 EN
   rows). Both map to an empty label tuple.
2. **The starter-kit baseline breaks on this data.** Its reader filters empty
   labels but not `-`, creating a 15th class and failing its own
   `len(label_columns) != 14` assertion.
3. **The starter-kit baseline drops frameless paragraphs** from training
   (`if not labels: continue`). Since `None` is a scored class and a quarter of
   the data is frameless, we keep them with all-zero targets.
4. **Never emit `None`.** The scorer adds the class internally; an explicit
   `None` label fails validation. Leave the label fields empty.
5. **Scorer strictness.** Row count and the `(doc_id, start, end)` key set must
   match gold exactly. Duplicate rows are deduplicated keeping the last. Fields
   are stripped; `utf-8-sig` and CRLF are tolerated.
6. **Offsets include BOM and CRLF.** Three training documents and several dev
   documents start with a UTF-8 BOM. Stripping it shifts every offset by one,
   which produced 59 apparent mismatches in an early build. Read raw articles
   with `encoding="utf-8", newline=""` and keep the BOM.

Offset integrity: 1,032 / 1,036 training slices match the paragraph column
exactly. The four exceptions are benign:

- `EN_TRAIL_1`: an intra-paragraph `\r` where the paragraph column has a space;
- `EN_M_TRAIN_19`: two spans start one character late (off-by-one in the
  release).

Training therefore uses the paragraph column as the text source; raw slicing is
only used at inference.

## Canonical labels

Use `configs/labels.txt` (underscored, 14 labels). The website's
`framing-labels.txt` uses spaces and contains the typo `Capacity and resurces`.
`Other` appears in some gold files and is dropped.

## What this implies for modelling

- 1,036 paragraphs / 96 articles is small: XLM-R **base**, early stopping,
  grouped CV, seed averaging. No large models.
- `None` must be modelled explicitly, not treated as missing data.
- Article context is the main lever: framing is often a property of the story,
  not the isolated paragraph.
- Paragraph-level random splits leak article context and inflate scores. Every
  split here is grouped by `doc_id`.
