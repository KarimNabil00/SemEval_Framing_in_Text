# Data

The SemEval-2027 Task 9 corpus is **not** distributed with this repository and
must not be committed. Download it from the official task page / Codabench after
registration, then either:

1. put it under `data/raw/`, or
2. set `ST1_DATA_ROOT` to the extracted release root, or
3. pass `--data-root` to the scripts.

Expected release root (the numbered folders may have different dates):

```
<ST1_DATA_ROOT>/
├── 1_initial-training-data/            # legacy SemEval-2023 data, optional
├── 2_training-second-batch-oct-revised/
│   └── EN/
│       ├── subtask-1-annotations.txt
│       ├── subtask-1-annotations-with-paragraphs.txt
│       └── raw-documents/
├── 3_dev-set-nov-release/
│   └── EN/
│       ├── subtask-1-participant.txt
│       └── raw-documents/
└── 4_training-russian-nov/             # out of scope (RU)
```

`data/processed/` holds generated parquet files and is gitignored. Rebuild it
with:

```bash
python scripts/02_build_dataset.py
```

By using the corpus you accept the task's terms of use. Do not upload raw
articles, paragraph text or derived datasets to public repositories.
