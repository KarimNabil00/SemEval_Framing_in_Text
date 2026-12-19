# SemEval-2027 Task 9 — Subtask 1 (Framing in Text, English)

Paragraph-level multi-label classification of news framing. This repository is
the course project and the competition submission pipeline for **Subtask 1
only**: given a paragraph of an English news article, predict which of the 14
framing dimensions it expresses (or none).

- Task: <https://semeval2027-task9.github.io/>
- Scored classes: the 14 frames **plus** an implicit `None` class for paragraphs
  with no framing. Micro-F1 and macro-F1 are reported.
- Training data: 96 articles / 1,036 paragraphs (24.9% frameless).
- Dev input: 55 documents / 558 paragraphs in the participant file; the dev
  `raw-documents/` folder contains 75 articles (20 belong to Subtask 2).

The project has completed one official Kaggle submission. The next stage is
systematic, isolated model improvement; see
[Git Branching Strategy](#8-git-branching-strategy).

## Result vocabulary used in this README

| Label | Meaning |
|---|---|
| **Official** | Actual SemEval Development leaderboard entry for submission 1615. |
| **Local nested CV** | Previously reported by the author from the final nested run; no persisted run artifact remains after the Kaggle session. |
| **Earlier local reference** | Older, non-nested or differently split local runs, not directly comparable. |
| **Proposed** | A future experiment or hypothesis. No score exists. |
| **Not persisted** | The value or artifact is unavailable after the Kaggle session ended. |

Do not convert a local number into an official score, and do not treat a
proposed experiment as an improvement.

## 1. Project Overview

The repository contains:

- a leakage-safe data path (audit -> canonical build -> grouped nested CV ->
  inference -> packaging);
- a frozen Kaggle execution notebook that was used to clone the baseline branch
  and run the pipeline end to end in the baseline Kaggle session;
- reproducible CLIs for audit, dataset build, nested evaluation, prediction and
  submission packaging;
- synthetic-fixture tests that need no corpus and no GPU.

**Current status (2026-12-13).** Baseline submitted to the official competition.
The submission pipeline is frozen for comparison. No follow-up experiment has
been run, and no score improvement is claimed. All future score-improvement work
must happen on independent experiment branches created from the immutable
baseline commit `a593959e351fb19eb0e18e268b1ce2e77a0cf5ae`, not from a moving
branch HEAD.

- Repository: `KarimNabil00/SemEval_Framing_in_Text`
- Baseline branch: `opencode-kaggle-submision-pipeline`
- Baseline commit: `a593959e351fb19eb0e18e268b1ce2e77a0cf5ae`
- Operational notebook: `notebooks/kaggle_st1_submission.ipynb`

## 2. Task and Dataset

| Item | Value |
|---|---|
| Task | SemEval-2027 Task 9, Subtask 1 — Framing in Text |
| Language | English (`EN`) |
| Training release | `2_training-second-batch-oct-revised/EN` |
| Training paragraphs | 1,036 |
| Training documents | 96 |
| Frameless training paragraphs | 258 (24.90%) |
| Participant release | `3_dev-set-nov-release/EN` |
| Participant file | 55 documents / 558 paragraphs |
| Participant raw articles | 75 (20 are Subtask 2 and are never used) |
| Canonical labels | `configs/labels.txt` (14 underscored labels) |
| Metrics | Micro-F1 and Macro-F1 |

Rules:

- The training parquet is built from the selected `2_*` English training release
  only (`--sources train`). No other release enters training.
- The `3_*` participant release is **inference input only**. It has no gold
  labels and must never be used as training data, validation data, or a tuning
  signal.
- The corpus is not distributed with this repository and must not be
  redistributed. See [`data/README.md`](data/README.md).
- `Other` in some gold files is not a task label and is dropped. Never emit the
  string `None`; leave the label fields empty for frameless paragraphs.
- Character offsets refer to the raw file with BOM and CRLF preserved
  (`encoding="utf-8", newline=""`). Training uses the authoritative paragraph
  column; raw slicing is used at inference.

## 3. Current Kaggle Submission Baseline

The baseline code is commit `a593959e351fb19eb0e18e268b1ce2e77a0cf5ae` on
`opencode-kaggle-submision-pipeline`. The notebook clones that branch into
`/kaggle/working`, verifies the active branch, and records the resolved commit
SHA in its provenance. It does not pin the SHA, so a rerun after
documentation-only commits resolves to a later commit with the same code. It
refuses to fall back to `main` or to an uploaded snapshot.

### Verified pipeline behavior

1. **Branch checkout.** `git clone --branch opencode-kaggle-submision-pipeline
   --single-branch` into `/kaggle/working`. A rerun fetches and fast-forwards
   only; a non-Git directory, wrong origin, dirty tracked files, or diverged
   history stops the notebook instead of overwriting user work.
2. **Authentication and credentials.** The repository is **private**, so
   authentication is mandatory. An unauthenticated HTTPS clone fails with
   `fatal: could not read Username for 'https://github.com': No such device or address`
   (reproduced locally with prompts and credential helpers disabled). The
   successful baseline run required the Kaggle Secret named `GITHUB_TOKEN`,
   read through the Kaggle Secrets API (for example
   `UserSecretsClient().get_secret("GITHUB_TOKEN")` from `kaggle_secrets`) and
   supplied to Git for the clone only. Never embed the token in notebook
   source, a commit, a printed command, or a Git remote URL; never print its
   value. The committed notebook at `a593959` contains no credential-reading
   cell, and its markdown still claims that no credentials are requested, so
   that text is stale: as committed, the notebook cannot authenticate a fresh
   clone of this private repository. Treat `GITHUB_TOKEN` as a required
   session secret for any rerun, and add the secret-reading logic before
   executing. Only the secret **name** is documented here; its value is never
   recorded.
3. **Provenance.** The resolved commit SHA, active branch, origin URL,
   checkout-reuse flag and source fingerprint are printed and written to
   `results/kaggle_provenance.json` inside the checkout.
4. **Dependencies.** `pip install -e ".[train]"` from the checkout's
   `pyproject.toml`; no external requirements snapshot.
5. **Data discovery and audit.** Attached releases under `/kaggle/input` are
   discovered by content, not mount name. `2_*` is training; `3_*` is
   participant input. Ambiguity stops the run. Nothing is downloaded.
6. **Canonical build.** `scripts/02_build_dataset.py --sources train` builds
   `data/processed/en_st1_train.parquet`; the notebook asserts that only labeled
   `train` rows are present.
7. **Nested evaluation.** `scripts/08_nested_eval.py` with the frozen 5x3
   protocol, pre-declared candidates, strict metrics (plus official-scorer
   parity when a scorer is mounted), and restart/resume checks.
8. **Final model fit.** `--fit-final` trains the deployment model, publishes
   `model/`, `inference_config.json`, `thresholds.json` and `st1_meta.json`
   together, and the notebook verifies their identities and hashes.
9. **Participant prediction.** `scripts/04_predict.py` validates the participant
   template and strictly checks calibration/model metadata before writing the
   TSV and probability matrix exactly once.
10. **Packaging and validation.** `scripts/06_make_submission.py --from-tsv`
    packages the already-produced bytes transactionally, and an independent
    standard-library check confirms the ZIP contains exactly one
    `predictions.tsv` with identical bytes and LF endings.

### Candidate set

| Candidate | Backbone | Context | Max length |
|---|---|---|---|
| `e2_xlmr_para` | `FacebookAI/xlm-roberta-base` | paragraph | 256 |
| `e3_xlmr_title` | `FacebookAI/xlm-roberta-base` | title + paragraph | 320 |
| `e6_roberta_ctx` | `roberta-base` | title + previous/current/next paragraph | 384 |

These are the declared candidates in the notebook and in `configs/exp/`.

### Baseline run observations

The following details come from the author's final Kaggle run. The run directory
and `nested_metrics.json` / `run_summary.json` were **not persisted** in this
workspace after the Kaggle session ended, so they are recorded as user-provided
run observations, not artifact-verified values:

- Selected deployment candidate: `e2_xlmr_para`
- Outer-fold winners (folds 1-5): `e3_xlmr_title`, `e2_xlmr_para`,
  `e2_xlmr_para`, `e3_xlmr_title`, `e2_xlmr_para`
- Final deployment epochs: 7

The modal-winner and median-epoch policies that produce these values are
implemented in `src/st1/train/nested.py`; the specific run values are not
independently verifiable from the repository.

### Legacy artifacts

`results/kaggle/` contains older single-model 5-fold runs from 2026-12-04,
before the final nested pipeline. They are **not** the baseline nested CV, are
not comparable, and are intentionally untracked. `results/kaggle/results/summary.csv`
must not be quoted as the official score or as the final nested result.

## 4. Official Competition Result

The generated ZIP was submitted to the official SemEval competition. The
following is the actual official Development leaderboard entry:

| Field | Value |
|---|---|
| Task | Subtask 1 — Framing in Text |
| Language | English |
| Split | Development |
| Team name | AlexCode |
| Username | thehobaa |
| Submission date | 2026-12-13 05:32 |
| Submission ID | 1615 |
| Micro F1 | **0.4054** |
| Macro F1 | **0.3424** |

This is the only official score for this repository. It is a Development-split
leaderboard result, not a local estimate and not a final private-test result.

For historical context only, the leaderboard showed these top entries when the
submission was captured:

| Rank | Team | Micro F1 | Macro F1 |
|---:|---|---:|---:|
| 1 | miro_sasho | 0.4847 | 0.4281 |
| 2 | ITUBEES | 0.4792 | 0.4366 |
| 3 | padelice | 0.4774 | 0.4214 |
| 4 | OnlyOne | 0.4755 | 0.4268 |
| 5 | ABCccc | 0.4700 | 0.4257 |

Caveats:

- This is a historical screenshot observation, not a guaranteed current ranking.
- It does not establish where AlexCode ranks; do not describe the baseline as
  top-five or imply a rank that was not captured.
- No experiment in this repository has improved on `0.4054` / `0.3424`.

### Local nested CV versus official result

| Metric | Local nested CV (previously reported) | Official Development (submission 1615) |
|---|---:|---:|
| Micro F1 | 0.3635 | 0.4054 |
| Macro F1 | 0.3323 | 0.3424 |

The local nested CV and official Development scores come from different
evaluation settings and must not be interpreted as directly comparable
estimates. The difference alone does not establish its cause or indicate whether
the model generalises better to either evaluation setting. The local values are
not independently verifiable from persisted artifacts.

The organisers' baseline reports 0.458 micro-F1, but that run used a different,
larger data snapshot and a paragraph-level random split, so it is not directly
comparable. Re-run the official baseline on this snapshot before quoting a
delta against it.

Earlier, non-nested local reference: the TF-IDF baseline (`e1_tfidf`) reported
0.347 micro-F1 / 0.265 macro-F1 under 5-fold document-grouped CV. It predates the
nested protocol and is not directly comparable to either number above.

## 5. Baseline Evaluation Protocol

The protocol is defined in `configs/base.yaml` and implemented by
`src/st1/train/nested.py`. It is frozen for all baseline comparisons.

- **Folds.** 5 outer x 3 inner grouped folds, seed 42 (seed index 0).
- **Grouping.** Outer folds are built from document-level duplicate clusters
  (Phase 3A), so an article and its near duplicates never straddle a fold
  boundary. Shared normalised paragraph hashes merge documents.
- **Duplicate audit.** Exact and near-duplicate text hashes are reported in
  `cluster_audit.json`. Duplicate detection never deletes rows; a leakage
  violation blocks the run unless explicitly overridden, and the baseline
  notebook never passes `--allow-audit-violations`.
- **Selection.** For each outer fold, every candidate is trained on the
  outer-train split using inner folds only. The candidate is selected on inner
  out-of-fold micro-F1; macro-F1 and per-label scores are always reported.
- **Calibration.** Per-label thresholds are calibrated on inner out-of-fold
  predictions only, with a documented minimum-positive fallback. Outer
  validation labels are touched once, after predictions are frozen.
- **Deployment.** The deployed candidate is the modal outer-fold winner with an
  alphabetical tie-break. Final epochs use only folds that selected that
  candidate (median, rounded, at least 1) and require at least two such folds.
  The final calibration artifact is the median threshold artifact and likewise
  requires at least two eligible folds.
- **Strict metrics.** `--strict-metrics` recomputes aggregates locally and, when
  `scorer-subtask-1.py` is mounted, checks parity against it. A scorer failure is
  a hard error, never a silent fallback. Without a scorer, official parity is
  recorded as `UNVERIFIED`.
- **Bootstrap.** Cluster-bootstrap intervals (2,000 resamples, 95%) are reported
  per run; they are uncertainty estimates, not leaderboard predictions.
- **Official objective.** The leaderboard ranking rule is not verified. The
  local objective is micro-F1 with macro-F1 reported alongside it.

Baseline command:

```bash
python scripts/08_nested_eval.py \
  --candidate e2_xlmr_para \
  --candidate e3_xlmr_title \
  --candidate e6_roberta_ctx \
  --data data/processed/en_st1_train.parquet \
  --outer-folds 5 --inner-folds 3 --seed-index 0 \
  --frames configs/labels.txt \
  --strict-metrics --fit-final
```

`make` wrappers exist for the shorter CPU path:

```bash
make audit build train EXP=e1_tfidf
make submission RUN=runs/<timestamp>_e1_tfidf
```

### Design decisions

Short version: XLM-R base (the data is small), grouped CV (no article leakage),
train on frameless paragraphs (`None` is scored), per-label thresholds tuned on
out-of-fold predictions, and context = title + neighbours as the main modelling
lever. Rationale and rejected alternatives:
[`docs/decisions.md`](docs/decisions.md).

## 6. Dataset Audit and Known Limitations

Observed audit values for the selected English training release:

| Metric | Observed value | Status |
|---|---:|---|
| Training rows | 1,036 | Repository-verified (`docs/data_notes.md`) |
| Documents | 96 | Repository-verified |
| Paragraphs | 1,036 | Repository-verified |
| Labeled paragraphs | 1,036 | Repository-verified (frameless rows are explicitly labeled) |
| Frameless paragraphs | 258 | Repository-verified |
| Frameless rate | 24.90% | Repository-verified |
| Duplicate paragraph texts | 7 | User-provided audit observation; not persisted |
| Offset mismatches | 4 | Repository-verified (4 exceptions documented) |
| Offset mismatch rate | 0.386% | Computed from 4 / 1,036 |

### Offset mismatches

Four of 1,036 training slices do not match the stored paragraph text. Three
observed examples are paragraph text beginning one character late:

- `sraeli` instead of `Israeli`
- `hese` instead of `These`
- `ccording` instead of `According`

The fourth observed mismatch involves unusual invisible Unicode characters.
`docs/data_notes.md` independently records the four slices as benign,
involving an intra-paragraph `\r` in `EN_TRAIL_1` and an off-by-one in
`EN_M_TRAIN_19`. More detail:
[`docs/data_notes.md`](docs/data_notes.md).

Policy:

- Do not silently fix offsets, rewrite the release, or delete rows.
- Training uses the paragraph column, which is authoritative; raw offsets are
  only used for inference slicing.
- Investigate these rows before drawing conclusions about data quality, but do
  not claim they caused the competition score.

### Duplicate paragraphs

Seven duplicate paragraph texts were observed in the audit. They must be
considered together with document-level duplicate clustering: a shared paragraph
hash can merge documents into one cluster, and that cluster must stay inside a
single fold. The audit reports these cases; it does not remove rows.

### Participant data

`3_dev-set-nov-release/EN` is unlabeled inference input. It is not gold
validation data and is never used for training or threshold calibration. The
official Development score is the only external evaluation feedback available
for this participant release. It does not provide access to the underlying gold
labels.

### Missing after the Kaggle session

The Kaggle session was closed after submission. The following are
**Not persisted / unavailable after Kaggle session ended**:

- nested run directory, `nested_metrics.json`, `run_summary.json`;
- per-fold and per-candidate metrics from the final run;
- per-label metrics and threshold values from the final run;
- model checkpoints, training logs and exported artifacts;
- any additional run metadata or ensemble results.

Do not invent these values. Legacy `results/kaggle/` files are from an earlier,
different protocol.

## 7. Repository and Workspace Safety

- Primary workspace: this repository checkout (`SemEval_Framing_in_Text-main`).
  The separate Antigravity workspace is out of scope and must not be modified.
- Never modify `main`. Never reset, rebase, force-push, rewrite history, or
  delete branches.
- Never discard user changes or overwrite untracked files.
- `results/kaggle/` is untracked runtime output and must never be committed.
- Do not commit datasets, generated parquet files, model weights, submission
  ZIPs, raw article text, credentials, tokens, or local absolute paths.
- `README.md` documentation changes are allowed on the baseline branch only when
  they are explicitly scoped, reviewed, and contain no code, notebook, config, or
  artifact changes.

## 8. Git Branching Strategy

Strict branch isolation is mandatory for every future score-improvement
experiment.

### 8.1 Frozen baseline branch

Branch: `opencode-kaggle-submision-pipeline`

Purpose:

- preserve the reproducible Kaggle submission pipeline;
- preserve the current baseline implementation;
- provide the immutable parent commit for independent experiments;
- provide a stable reference for score comparisons.

Rules:

1. Never perform experimental model changes directly on this branch.
2. Never use this branch as a scratch branch.
3. Never modify the baseline notebook for an experiment.
4. Never change baseline training configurations for experimental purposes.
5. Keep the original baseline commit identifiable and unchanged:
   `a593959e351fb19eb0e18e268b1ce2e77a0cf5ae`. This commit, not the moving
   branch HEAD, is the immutable parent for every experiment.
6. Any future promotion must be deliberate, reviewed, and documented.

README-only or documentation commits on this branch may move its HEAD. They do
not change the immutable experiment parent and must not be used as the starting
point for an experiment. This README-only update does not authorize source-code
or notebook changes.

### 8.2 Independent experiment branches

Every independent experiment must branch from the immutable baseline commit
`a593959e351fb19eb0e18e268b1ce2e77a0cf5ae`, never from the current baseline
branch HEAD. README-only or documentation commits on the baseline branch do not
change the experiment parent. Proposed names:

- `exp/initial-en-data`
- `exp/multilingual-auxiliary-data`
- `exp/deberta-v3-base`
- `exp/modernbert-base`
- `exp/roberta-large`
- `exp/context-neighbor-paragraphs`
- `exp/asymmetric-loss`
- `exp/focal-loss`
- `exp/threshold-optimization`
- `exp/probability-ensemble`

These are naming proposals only; none is created by this README. Create each
branch explicitly from the immutable commit, for example
`git switch -c exp/<name> a593959e351fb19eb0e18e268b1ce2e77a0cf5ae`, and record
the resulting parent SHA in the experiment report.

### 8.3 Branch isolation rules

1. Every independent experiment starts from the exact immutable baseline commit
   `a593959e351fb19eb0e18e268b1ce2e77a0cf5ae`, not from the current baseline
   branch HEAD.
2. README-only or documentation commits must not change the immutable experiment
   parent.
3. Experiment B must not inherit Experiment A's modifications unless B
   explicitly depends on A and that dependency is documented.
4. One branch tests one primary research hypothesis.
5. Do not combine unrelated changes in a single experiment branch.
6. Keep experiment-specific configurations separate.
7. Keep experiment-specific reports and artifacts identifiable.
8. Do not overwrite previous experiment results.
9. Do not change the frozen baseline evaluation protocol.
10. Do not promote an experiment based on one favorable fold.
11. Do not promote an experiment based only on a leaderboard submission.
12. Require reproducible evaluation evidence before promotion.
13. Record the exact parent commit and experiment commit for every result.
14. Preserve the original baseline commit as an ancestor; never rewrite its
    history.

### 8.4 Branch structure

```text
opencode-kaggle-submision-pipeline  (branch; immutable parent a593959)
│
├── exp/initial-en-data
├── exp/multilingual-auxiliary-data
├── exp/deberta-v3-base
├── exp/modernbert-base
├── exp/context-neighbor-paragraphs
├── exp/asymmetric-loss
├── exp/threshold-optimization
└── exp/probability-ensemble
```

All branches are created at the immutable baseline commit
`a593959e351fb19eb0e18e268b1ce2e77a0cf5ae`, not at a moving branch HEAD.
Documentation commits on the baseline branch are not inherited by experiments
unless an explicit dependency is documented in the experiment record.

### 8.5 Promotion policy

An experiment may be promoted only after:

- its hypothesis and changes are documented;
- its tests pass;
- its evaluation protocol is valid;
- its results are reproducible;
- it is compared against the baseline;
- its leakage checks pass;
- its micro-F1 and macro-F1 are reported;
- its per-label metrics are reviewed;
- its exact parent commit is recorded as
  `a593959e351fb19eb0e18e268b1ce2e77a0cf5ae` (or an explicitly documented
  dependency commit);
- its artifacts, parent commit and experiment commit are recorded.

Promotion happens through an explicit reviewed merge or cherry-pick. Never move
the baseline branch unexpectedly, and never promote by silently copying files
from an experiment branch.

## 9. Experiment Lifecycle

Every future experiment follows this workflow:

1. Create a new branch from the exact immutable baseline commit
   `a593959e351fb19eb0e18e268b1ce2e77a0cf5ae`, not from the current baseline
   branch HEAD.
2. Record the parent commit SHA; it must be the immutable baseline commit unless
   an explicit dependency is documented.
3. Write a clear research hypothesis.
4. Change only the components needed to test that hypothesis.
5. Add or update tests.
6. Run the existing validation and leakage checks.
7. Execute the frozen evaluation protocol.
8. Record all metrics and artifacts.
9. Compare against the baseline.
10. Decide whether the experiment is accepted, rejected, or inconclusive.
11. Preserve the experiment branch and its results.
12. Promote only after explicit review.

README-only or documentation commits on the baseline branch may move its HEAD.
They never change the immutable experiment parent. Do not rebase, amend, or
rewrite the baseline commit; preserve it as an ancestor.

## 10. Experiment Tracking Template

Copy this template into the experiment branch's report or README section.

```markdown
### Experiment: EXP-XXX

- Status: Planned / Running / Completed
- Branch:
- Parent baseline commit (immutable): a593959e351fb19eb0e18e268b1ce2e77a0cf5ae
- Experiment commit:
- Research hypothesis:
- Primary change:
- Model architecture:
- Pretrained checkpoint:
- Dataset sources:
- Language:
- Preprocessing changes:
- Loss function:
- Training hyperparameters:
- Random seed:
- Outer folds: 5
- Inner folds: 3

#### Evaluation

| Metric | Baseline | Experiment | Difference |
|---|---:|---:|---:|
| Micro F1 | 0.3635 (local nested CV) | | |
| Macro F1 | 0.3323 (local nested CV) | | |

- Per-label metrics:
- Threshold calibration:
- Runtime:
- GPU memory:
- Leakage audit:
- Test status:
- Reproducibility status:

#### Artifacts

- Configuration:
- Training logs:
- Checkpoints:
- Predictions:
- Metrics report:
- Artifact directory:

#### Decision

- Accepted / Rejected / Inconclusive
- Reason:
- Follow-up:
```

Use `TBD` or `Not available` for values that do not exist. The baseline column
in the table is the previously reported local nested CV, not the official
Development score; keep the official score separate.

## 11. Proposed Research Roadmap

These are future experiments and research hypotheses, **not completed
improvements**. No proposed change has a verified score.

### 11.1 Data experiments

- Investigate whether the initial English training release is compatible with
  the current annotation schema.
- Check whether it can safely augment the current training dataset.
- Investigate multilingual auxiliary training using BG/PT data.
- Validate label mapping and annotation compatibility before combining releases.
- Preserve document-level grouping and duplicate clustering.
- Audit cross-release duplicates before any training.

### 11.2 Backbone experiments

Potential candidates:

- Current XLM-R baseline.
- DeBERTa-v3-base.
- ModernBERT-base.
- RoBERTa-large, subject to GPU memory and runtime constraints.

Do not assume a newer or larger model will perform better.

### 11.3 Context experiments

Compare:

- Paragraph-only.
- Title + paragraph.
- Title + previous/current/next paragraph.
- Carefully controlled article-level context.

Ensure that context construction cannot introduce information unavailable at
inference time.

### 11.4 Multi-label learning experiments

Potential methods:

- BCEWithLogitsLoss baseline.
- Asymmetric Loss.
- Focal Loss.
- Controlled class weighting.
- Other carefully justified multi-label approaches.

Evaluate each change independently.

### 11.5 Ensemble and calibration experiments

Potential experiments:

- Probability-level ensemble.
- Global threshold calibration.
- Per-label threshold calibration.
- Micro-F1-oriented calibration.
- Comparison of calibration strategies.

All calibration must use appropriate inner out-of-fold predictions only. Do not
tune on hidden development labels or use leaderboard submissions as repeated
validation feedback.

## 12. Evaluation and Leakage Prevention

These rules are non-negotiable for every experiment:

- Preserve the existing 5 outer x 3 inner nested CV protocol as the baseline
  evaluation protocol.
- Preserve document-level grouping.
- Preserve duplicate-cluster isolation.
- Fit preprocessing only on the appropriate training folds.
- Fit model parameters only on the appropriate training folds.
- Tune thresholds using inner out-of-fold predictions only.
- Keep outer evaluation isolated from model selection.
- Never use the unlabeled participant/development split as gold validation data.
- Never train on participant labels that do not exist.
- Never use repeated leaderboard submissions as a hyperparameter optimization
  method.
- Report both micro-F1 and macro-F1.
- Preserve per-label metrics.
- Preserve aggregate metric consistency checks.
- Clearly distinguish local nested CV results from official leaderboard results.
- Preserve the official submission format and validation requirements.

The frozen evaluation protocol must not be modified in an experiment branch
without an explicit, separately reviewed protocol experiment; a model experiment
must never silently change it.

## 13. Reproducibility

### Repository layout

```text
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
notebooks/          operational Kaggle notebook and notes
```

### Setup

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt          # CPU: data, eval, submission
pip install -r requirements-train.txt    # GPU: torch + transformers
pip install -e .
# or, for the training extras from pyproject.toml:
pip install -e ".[train]"
```

### Data

The corpus is not in this repository and must not be redistributed. Download it
from the task website / Codabench and point the code at the release root:

```bash
export ST1_DATA_ROOT=/path/to/release-root                      # bash
$env:ST1_DATA_ROOT = "<path-to-release-root>"                   # PowerShell
```

Expected layout:

```text
2_training-second-batch-oct-revised/EN/
  subtask-1-annotations.txt
  subtask-1-annotations-with-paragraphs.txt
  raw-documents/*.txt
3_dev-set-nov-release/EN/
  subtask-1-participant.txt
  raw-documents/*.txt
```

### Local pipeline

```bash
python scripts/01_audit_data.py                 # shapes, labels, offset checks
python scripts/02_build_dataset.py --sources train
python scripts/08_nested_eval.py \
  --candidate e2_xlmr_para \
  --candidate e3_xlmr_title \
  --candidate e6_roberta_ctx \
  --strict-metrics --fit-final
```

Resume an interrupted nested run only with matching input hashes and source
fingerprint:

```bash
python scripts/08_nested_eval.py --run runs/<timestamp>_nested_st1 --resume
```

### Kaggle notebook

`notebooks/kaggle_st1_submission.ipynb` is the operational entry point. It
clones the baseline branch, verifies the branch, records the resolved commit and
provenance, installs `.[train]`, discovers attached data under `/kaggle/input`,
runs the pipeline, writes only under `/kaggle/working`, and exports a status
report. The repository is private, so the Kaggle session must provide the
`GITHUB_TOKEN` secret (see Section 3); without it the clone fails before
checkout, and the committed notebook does not yet contain the secret-reading
cell. Kaggle Internet must be enabled for the clone and install. No dataset is
downloaded.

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
### Submission format

One `.zip`, one prediction file at the **zip root**, UTF-8, tab-separated:

```text
EN_M_TRAIN_130.txt	0	85
EN_M_TRAIN_130.txt	89	381	Capacity_and_resources
EN_M_TRAIN_130.txt	970	1322
```

Rules enforced by `st1.data.validate` and `st1.submit.package`:

- exactly the rows of the participant file, in the same order, same integers;
- labels only from the 14-frame vocabulary;
- never write the string `None` — leave the field empty;
- one file at the root of the zip (no enclosing folder).

### Tests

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
- Competition submission identity: AlexCode / thehobaa
- (add teammates)

## Acknowledgements

Starter kit and scorer: SemEval-2027 Task 9 organisers.
