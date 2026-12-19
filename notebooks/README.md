# Notebooks

Exploration notebooks are for figures only; anything that affects a reported
number belongs in `scripts/` and `src/`.

`kaggle_st1_submission.ipynb` is the **operational** exception. It only wires
existing, tested scripts together: nested evaluation -> strict metrics ->
`--fit-final` -> participant inference (strict calibration by default) ->
validation -> packaging with `--from-tsv` -> export. Inference runs exactly
once. It contains no modelling logic and never re-implements a metric.

The notebook does **not** clone a remote branch and never downloads code or
data. The Phase 1.2 implementation may be uncommitted, so the notebook consumes
an explicitly mounted **source snapshot** (a directory or ZIP dataset under
`/kaggle/input`) and rejects snapshots that lack the Phase 1.2 files/symbols.
Discovery refuses to guess between several snapshots, releases or runs.
Staging, dataset build, nested evaluation, inference and packaging are all
restart-aware; the exported `run_summary.json` lists each stage as `PASS`,
`FAIL`, `NOT RUN` or `UNVERIFIED`, and the official leaderboard objective stays
`UNVERIFIED` because the dev/test release has no ST1 gold.
once. It contains no modelling logic and never re-implements a metric. The
notebook is organized into 11 operational sections: overview/contract,
environment, GitHub branch checkout, Kaggle input audit, frozen protocol, nested
training, final model fitting, participant validation, inference, packaging,
and the final report.

The notebook clones the exact public branch
`opencode-kaggle-submision-pipeline` from
`https://github.com/KarimNabil00/SemEval_Framing_in_Text.git` into
`/kaggle/working/SemEval_Framing_in_Text`. It never falls back to `main` or to
an uploaded source snapshot. The setup cell verifies the active branch, records
the checked-out commit SHA, rejects dirty or mismatched checkouts, validates the
expected project files and Phase 1.2 symbols, and installs `.[train]` from the
checkout's `pyproject.toml`. Kaggle Internet must be enabled for the clone and
the install; no token or credential is embedded.

The competition data is already attached under `/kaggle/input`, so the notebook
never downloads it. Dataset discovery is content-based and recursive: `2_*`
releases are labelled training data, while `3_*` participant releases are
inference input only and are never treated as gold validation data. Discovery
refuses to guess between several releases or runs. Dataset build, nested
evaluation, inference and packaging are all restart-aware; the exported
`run_summary.json` lists each stage as `PASS`, `FAIL`, `NOT RUN` or
`UNVERIFIED`, and the official leaderboard objective stays `UNVERIFIED` because
the dev/test release has no ST1 gold.

Separate exploratory experiment:

`model_zoo_ensemble_experiment.ipynb` is the orchestrator for the
`exp-ensemble-model-zoo` branch (Phase A Model Zoo + Phase B ensemble). It only
calls `scripts/09_zoo_ensemble.py` and the package modules in `src/st1/zoo/`
and `src/st1/ensemble/`; it does not re-implement training, metrics or
packaging. It has 14 sections covering environment/GPU, secure retrieval of the
Kaggle Secret `GITHUB_TOKEN` for cloning the exact `exp-ensemble-model-zoo`
branch (never embedded in a URL, command argument or artifact), Kaggle dataset
discovery and validation, config fingerprint/resume validation, Model Zoo
execution, per-model and alignment checks, inner-only ensemble selection,
outer-fold ensemble evaluation, report and artifact export under
`/kaggle/working`. The experiment and its honest status distinctions are
documented in `docs/zoo_ensemble_experiment.md`; it is not the operational
submission notebook above and makes no official-score claim
(`official_leaderboard_objective = UNVERIFIED`).

Exploration:

- `01_eda.ipynb` - label co-occurrence, paragraph length, per-document label
  distribution, examples of frameless vs framed paragraphs.
- `02_error_analysis.ipynb` - reads `runs/<id>/top_errors.csv` and
  `error_counts.csv` produced by `scripts/07_error_analysis.py`.

Clear outputs before committing. Never commit model weights, raw corpus text,
participant data or submission contents.
