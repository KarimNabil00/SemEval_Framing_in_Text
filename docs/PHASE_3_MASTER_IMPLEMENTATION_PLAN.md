# Phase 3 — Unified Master Implementation Plan

**Status of this document:** planning-only staging copy. Plan Mode forbids writing the
requested `docs/PHASE_3_MASTER_IMPLEMENTATION_PLAN.md`; the Build Mode session must move
this file unchanged to that path. No source, config, test, dataset, historical result, or
artifact file was modified while producing this plan.

**Final status:** Phase 3 Master Planning complete; Phase 4 Unified Build not started.

---

## 1. Current architecture and relevant call graph

### 1.1 Repository inventory verified during planning

| Area | Current file(s) | Role |
|---|---|---|
| Constants | `src/st1/constants.py` | 14 labels, implicit `None`, paths |
| Dataset construction | `src/st1/data/build.py`, `readers.py`, `articles.py` | parquet schema, `text_sha1`, label lists |
| Splitting/clustering | `src/st1/data/splits.py` | legacy doc K-fold, Any-Shared clusters, audit, multilabel folds |
| Models | `src/st1/models/encoder.py`, `linear.py`, `context.py` | transformer and TF-IDF models |
| CV orchestration | `src/st1/train/loop.py` | legacy `run_cv()` and `train_full()` |
| Threshold tuning | `src/st1/train/thresholds.py` → `src/st1/eval/metrics.py` | legacy threshold helpers |
| Metrics | `src/st1/eval/metrics.py`, `official.py` | None-aware micro/macro F1 and official scorer wrapper |
| Inference | `src/st1/infer/predict.py` | run-directory predictor, threshold loading |
| Submission | `src/st1/submit/writer.py`, `package.py` | official TSV writer and zip packager |
| Config/provenance | `src/st1/utils/config.py`, `seed.py`, `logging.py` | YAML merge, run directories, seeding |
| CLIs | `scripts/01_audit_data.py` … `06_make_submission.py`, `07_error_analysis.py` | audit/build/train/predict/score/submit |
| Tests | `tests/test_*.py` | synthetic-fixture tests; 157 passed, 1 skipped at planning start |
| Historical artifacts | `results/kaggle/runs/20261204-*`, `results/experiments.csv`, `submissions/` | E2–E6 OOF artifacts; no weights |

### 1.2 Current call graph

```mermaid
flowchart TD
    A[scripts/03_train.py] --> B[st1.utils.config.load_config]
    A --> C[st1.data.build.load_dataset]
    A --> D[st1.train.loop.run_cv]
    A --> E[st1.train.loop.train_full]

    D --> F[st1.data.splits.group_kfold_indices]
    D --> G[st1.train.loop._fit_predict]
    G --> H[st1.models.context.build_texts]
    G --> I[st1.models.linear.TfidfLinearModel]
    G --> J[st1.models.encoder.train_fold]
    D --> K[st1.eval.metrics.tune_per_label_thresholds]
    D --> L[st1.eval.metrics.micro_macro]
    D --> M[oof_probabilities.npy + oof_rows.parquet]

    E --> G
    E --> N[st1.models.encoder.fit_full]

    O[scripts/04_predict.py] --> P[st1.infer.predict.Predictor]
    O --> Q[st1.infer.predict.load_thresholds]
    O --> R[st1.eval.metrics.labels_from_probabilities]
    O --> S[st1.submit.writer.write_predictions]

    T[scripts/05_score.py] --> L
    T --> U[st1.eval.official.run_official_scorer]
```

### 1.3 Critical current behavior

- `run_cv()` filters to `is_labeled`, builds document-grouped folds with
  `group_kfold_indices()` (`src/st1/train/loop.py:85-94`), trains each fold, and fills
  `oof[val_idx]` (`:96-119`).
- `run_cv()` then tunes per-label thresholds on the **entire OOF matrix**
  (`src/st1/train/loop.py:121-131`). The tuned OOF scores are therefore not an unbiased
  final-performance estimate.
- `encoder._train()` selects the best epoch using **the same validation fold** that
  produces the OOF probabilities (`src/st1/models/encoder.py:210-226`). In legacy CV this
  is validation-based model selection on the row set later reported as OOF.
- `fit_full()` chooses its epoch count from `folds/fold*/best_epoch.json`
  (`src/st1/models/encoder.py:247-260`), i.e. from legacy fold validation epochs.
- `run_cv()` writes `oof_probabilities.npy` and
  `labeled[["doc_id","start","end","text","labels"]]` to `oof_rows.parquet`
  (`src/st1/train/loop.py:133-136`). There is no `row_id`, `source_index`, `text_sha1`,
  `cluster_id`, fold column, candidate, or prediction provenance.
- `group_kfold_indices()` groups by `doc_id` only (`src/st1/data/splits.py:20-48`), not by
  the Phase 3A duplicate cluster.
- `document_clusters()` (`src/st1/data/splits.py:184-281`) and
  `audit_document_clusters()` (`:401-570`) are available but are **not called anywhere in
  training/CV orchestration**.
- `grouped_multilabel_folds()` (`src/st1/data/splits.py:617-818`) already supports an
  explicit `groups` array and multilabel-balanced fold construction. It is currently
  unused by `run_cv()`.
- `load_thresholds()` (`src/st1/infer/predict.py:58-66`) silently returns `[0.5]*14` when
  `thresholds.json` is missing; it validates only length, not label order or calibration
  provenance.
- The official scorer source is locally available at
  `D:\NLP PROJECT V2\starter-kit-v2\starter-kit-v2\subtask1\scorer-subtask-1.py`.
  Its `evaluate()` uses `MultiLabelBinarizer` over 14 frames plus `None`,
  `f1_score(..., average="macro", zero_division=1)` and
  `average="micro", zero_division=1` (`scorer-subtask-1.py:191-209`).
  `st1.eval.metrics.micro_macro()` matches this for the fixtures checked in
  `docs/EXPERIMENT_RECONCILIATION.md` and `tests/test_metrics.py`.
- The competition’s **ranking** metric (micro vs macro vs a composite) is not stated in
  the local scorer. The scorer reports both. Treat the official objective as **report
  both, configurable primary**, and do not claim a verified leaderboard ranking rule.

### 1.4 Current dataset facts relevant to protocol design

From `docs/ACTUAL_DATA_AUDIT.md` and the temporary verification parquet:

- 1,036 labelled training paragraphs, 96 documents, 93 Any-Shared clusters.
- 258 frameless paragraphs (24.9%); 1,244 label assignments; mean 1.201 labels/row.
- Label support: 184 / 181 / 106 / 103 / 83 / 82 / 77 / 77 / 76 / 72 / 63 / 61 / 46 /
  33 for the 14 frames; `None` support 258.
- 7 shared hashes, maximum hash document frequency 2, cluster sizes `{1: 90, 2: 3}`.
- 5 outer folds over 93 clusters gives roughly 18–19 clusters per outer validation fold.
- 3 inner folds over ~74 outer-training clusters gives roughly 25 clusters per inner
  validation fold.
- Rare labels (`Cultural_identity` 33, `Public_opinion` 46) can have very small per-fold
  support. The protocol must report support and handle fallback thresholds explicitly.

---

## 2. Exact problems found in the current implementation

Severity is about evaluation validity, not coding style.

| ID | Severity | Location | Problem | Required response |
|---|---|---|---|---|
| P1 | Critical | `src/st1/train/loop.py:121-131` | Threshold calibration uses the same OOF rows used to report the tuned score. | Nested calibration only on inner OOF; outer labels untouched. |
| P2 | Critical | `src/st1/models/encoder.py:210-226` | Best epoch is selected on the validation fold that is also reported as OOF. | Inner-fold validation selects epoch; outer retrain uses fixed inner-derived epoch count. |
| P3 | Critical | `src/st1/train/loop.py:85-155` | No nested protocol exists; outer and inner roles are conflated. | Add a separate nested orchestration; keep legacy `run_cv()` unchanged. |
| P4 | High | `docs/EXPERIMENT_RECONCILIATION.md` | E2–E6 were compared after threshold tuning on the same OOF data; no statistically robust winner. | Never present historical tuned numbers as unbiased; report new nested estimates separately. |
| P5 | High | `src/st1/train/loop.py:92-94` | CV groups by document only; duplicate clusters can cross folds. | Use Phase 3A `document_clusters()` + `grouped_multilabel_folds(groups=cluster_id)`. |
| P6 | High | `src/st1/train/loop.py:133-136` | OOF artifacts lack stable row identity and provenance. | Add `row_id`, `source_index`, hash, cluster, fold, candidate, seed, schema version. |
| P7 | High | `src/st1/eval/metrics.py:105-140` | Threshold tuner is one greedy pass, micro only, and skips labels with <50 positives, leaving `Cultural_identity` and `Public_opinion` untuned. | Add configurable objective, support-aware calibration, explicit fallback/status. |
| P8 | High | `src/st1/infer/predict.py:58-66` | Missing thresholds silently become 0.5; incompatible artifacts are not detected. | Add strict artifact loading for nested runs; preserve legacy permissive loading. |
| P9 | High | `src/st1/models/encoder.py:118-260` | No API for fixed-epoch outer retraining; `_train()` always expects optional validation and returns best-epoch probabilities. | Add `train_fold_detailed()` and `fit_fixed_epochs()` without changing `train_fold()`. |
| P10 | High | `src/st1/data/splits.py` / no callers | Audit and cluster config keys exist but are unused in CV. | Explicit audit call before split construction; map config keys; block or loudly record violations. |
| P11 | Medium | `src/st1/eval/metrics.py:30-40` | Official macro includes undefined/zero-support classes with `zero_division=1`; there is no defined-label macro or support-aware report. | Keep official metric exact; add defined-label diagnostic metric and support table. |
| P12 | Medium | `src/st1/models/encoder.py:215` | `average_precision_score` can return NaN or warn when a validation subset has no positive labels; comparison against `best_f1` then fails to update. | Guard non-finite AP and add a deterministic fallback ordering criterion. |
| P13 | Medium | `src/st1/eval/metrics.py` / reporting | No confidence intervals, no cluster-level bootstrap, no threshold-stability report. | Add deterministic cluster bootstrap and per-label support/F1 summaries. |
| P14 | Medium | `src/st1/train/loop.py:133-153` | Artifacts omit dataset hash, config hash, package versions, split manifest, and checkpoint hash. | Add manifest/checksum layer and schema-versioned artifacts. |
| P15 | Medium | `src/st1/eval/official.py:41-60` | Scorer wrapper parses output but does not raise on nonzero return code. | Add explicit nonzero-return handling in the official-scoring path. |
| P16 | Low | `src/st1/data/splits.py:186-281` | `jaccard_threshold`/`min_shared` remain accepted but are inert; callers may incorrectly believe they control membership. | Keep API for compatibility, keep documentation explicit, never expose them as nested policy controls. |
| P17 | Low | `src/st1/utils/config.py:88-102` | Historical `git_sha.txt` duplication issue is already fixed in current tests/source; environment has no `.git` anyway. | Record `unknown` explicitly; do not claim a verified SHA. |
| P18 | Low | `src/st1/models/encoder.py:127` | Seeding does not set deterministic cuDNN/cuBLAS behavior. | Optional config `train.deterministic`; record the setting; do not silently promise bitwise GPU reproducibility. |

### What must **not** change

- Any-Shared Hash clustering semantics.
- `group_kfold_indices()` signature/body/behavior.
- Legacy `run_cv()` behavior unless an explicitly justified compatibility layer is used.
- Historical E2–E6 artifacts and their reported numbers.
- The 14-label vocabulary and official `None` convention.
- No training/CV/OOF/threshold/inference/GPU work during this planning phase.

---

## 3. Proposed architecture and data flow

### 3.1 Design principles

1. **Separate the three questions:** candidate/epoch selection, threshold calibration, and
   outer performance estimation.
2. **Outer validation is write-once:** it is predicted once per outer fold and is never
   used to choose a candidate, epoch, threshold, feature, or hyperparameter.
3. **Identity is first-class:** every prediction row is tied to one canonical source row
   and one cluster/fold/candidate/seed provenance record.
4. **Artifacts are schema-versioned and checked:** every stage writes a manifest with
   checksums; resumption validates hashes before skipping work.
5. **Legacy remains available:** `run_cv()`, `03_train.py`, `04_predict.py` defaults, and
   historical artifact loading continue to work.
6. **No invented official objective:** report official-compatible micro and macro F1,
   configurable primary selection metric, and clearly labelled diagnostics.

### 3.2 Target data flow

```mermaid
flowchart TD
    A[Load canonical labelled DataFrame] --> B[Assign row_id/source_index]
    B --> C[document_clusters Any-Shared]
    C --> D[audit_document_clusters]
    D --> E{Audit pass or allowed?}
    E -- no --> X[Abort with audit report]
    E -- yes --> F[Build outer folds with cluster groups]
    F --> G[For each outer fold: outer train / outer val]
    G --> H[Build inner folds inside outer train]
    H --> I[For each candidate: inner-fold training]
    I --> J[Inner OOF probabilities]
    J --> K[Calibrate thresholds on inner OOF]
    K --> L[Select candidate and fixed epoch count]
    L --> M[Retrain winner on full outer train for fixed epochs]
    M --> N[Freeze model + thresholds + predict outer val once]
    N --> O[Store outer predictions with provenance]
    O --> P[Aggregate outer metrics + bootstrap CI]
    P --> Q[Write manifests, thresholds, OOF artifacts]
    Q --> R[Optional final full-data fit for inference]
```

### 3.3 Nested protocol sequence

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant S as Splits/Audit
    participant C as Candidate trainer
    participant T as Threshold calibrator
    participant E as Outer evaluator

    O->>S: clusters + audit + outer folds
    loop each outer fold
        O->>S: inner folds from outer train only
        loop each candidate
            C->>C: train inner folds (early stopping on inner val)
            C-->>T: inner OOF probabilities
            T->>T: calibrate on inner OOF only
            T-->>O: inner selection score + thresholds
        end
        O->>O: select candidate + median best epoch
        O->>C: retrain winner on outer train, fixed epochs, no outer val
        C-->>E: frozen outer model + threshold artifact
        E->>E: predict outer val once
        E->>E: compute untouched outer metrics
    end
    O->>O: aggregate outer predictions, bootstrap, manifests
```

### 3.4 Proposed module boundaries

| New module | Responsibility |
|---|---|
| `src/st1/data/identity.py` | Canonical `row_id`, `source_index`, uniqueness validation |
| `src/st1/eval/calibration.py` | Support-aware threshold calibration, threshold artifact schema, load/write |
| `src/st1/eval/reporting.py` | Official-compatible reports, defined-label macro, cluster bootstrap, threshold stability |
| `src/st1/train/artifacts.py` | Atomic JSON/parquet writes, checksums, manifest/state helpers |
| `src/st1/train/nested.py` | Nested orchestration, split construction, candidate selection, outer freeze |
| `scripts/08_nested_eval.py` | CLI wrapper with dry-run/resume/final-fit flags |

Existing modules remain the source of truth for data, labels, models, metrics, and legacy CV.

---

## 4. Exact proposed file changes

### 4.1 Create

| File | Purpose |
|---|---|
| `src/st1/data/identity.py` | Stable row identity and OOF provenance validation |
| `src/st1/eval/calibration.py` | `calibrate_thresholds()`, `ThresholdCalibration`, `ThresholdArtifact` |
| `src/st1/eval/reporting.py` | `evaluate_predictions()`, `bootstrap_metric_ci()`, threshold-stability helpers |
| `src/st1/train/artifacts.py` | Schema-versioned atomic artifact/manifest/state helpers |
| `src/st1/train/nested.py` | `run_nested_cv()` and nested data/split/selection orchestration |
| `scripts/08_nested_eval.py` | New nested evaluation CLI |
| `tests/test_oof_identity.py` | Identity, schema, provenance, immutability tests |
| `tests/test_calibration.py` | Calibration objectives, rare labels, fallbacks, artifact roundtrip |
| `tests/test_reporting.py` | Official metric parity, defined-label macro, bootstrap determinism |
| `tests/test_nested_splits.py` | Cluster-grouped outer/inner splits, audit integration |
| `tests/test_nested_cv.py` | Nested orchestration with fake/tiny trainer, leakage, resumability |
| `tests/test_nested_cli.py` | CLI, dry-run, compatibility, missing-threshold errors |
| `docs/PHASE_3_MASTER_IMPLEMENTATION_PLAN.md` | Build Mode copy of this planning document |

### 4.2 Modify

| File | Change | Compatibility rule |
|---|---|---|
| `src/st1/eval/metrics.py` | Add additive `evaluate_predictions()`/defined-macro helpers; keep `micro_macro`, `per_label_table`, `labels_from_probabilities` signatures and behavior | Existing tests must pass unchanged |
| `src/st1/models/encoder.py` | Add `FoldTrainingResult`, `train_fold_detailed()`, `fit_fixed_epochs()`, non-finite-AP guard, optional deterministic setting; keep `train_fold()`/`fit_full()` behavior | `train_fold()` return type/values unchanged |
| `src/st1/train/loop.py` | Optionally expose additive fitting wrappers used by `nested.py`; do **not** change `run_cv()` | Legacy metrics/OOF files unchanged |
| `src/st1/infer/predict.py` | Add `load_threshold_artifact(..., strict=False)` and `MissingThresholdArtifactError`; keep `load_thresholds()` default | Historical runs still load |
| `scripts/04_predict.py` | Add optional `--require-calibration`; default legacy behavior | Historical inference unchanged |
| `configs/base.yaml` | Add nested protocol settings under `nested:` | Existing keys kept |
| `README.md` | Document new nested command and the distinction from legacy CV | No historical numbers changed |
| `docs/runbook.md` | Add nested-evaluation and final-fit workflow | Historical instructions remain |
| `docs/decisions.md` | Add ADR for inner-only calibration/fixed-epoch outer retraining | Supersede D6 wording with Phase 3 protocol, without rewriting history |
| `Makefile` | Optional `nested` target | Existing targets unchanged |
| `tests/test_metrics.py` | Add edge-case tests for no-positive/no-negative/undefined support | Existing tests unchanged |
| `tests/test_encoder_config.py` | Add fixed-epoch/AP-guard tests | Existing tests unchanged |

### 4.3 Leave untouched

- `src/st1/data/splits.py` — policy, `group_kfold_indices()`, `document_clusters()`,
  `audit_document_clusters()`, `grouped_multilabel_folds()` are sufficient.
- `src/st1/data/build.py`, `articles.py`, `readers.py`, `validate.py`.
- `src/st1/models/context.py`, `linear.py`.
- `src/st1/eval/official.py` unless the nonzero-return fix is explicitly included in the
  Build scope; if included, it is a defensive-only change.
- `src/st1/train/thresholds.py` (legacy re-export).
- `scripts/03_train.py`, `scripts/05_score.py`, `scripts/06_make_submission.py` defaults.
- `results/`, `results/kaggle/`, `submissions/`, historical logs and metrics.
- `tests/test_splits_clusters.py`, `tests/test_splits_multilabel.py`, `tests/test_splits.py`
  except for additive regression assertions if required; do not alter existing assertions.
- All datasets, parquet files, and model checkpoints.

---

## 5. Public APIs and function signatures

Signatures below are the implementation contract. Exact private helpers may vary, but
the public behavior and artifact schemas must not.

### 5.1 Row identity — `src/st1/data/identity.py`

```python
SCHEMA_VERSION = "st1.oof.identity.v1"

def make_row_id(doc_id: object, start: int, end: int, text_sha1: object) -> str:
    """Deterministic 16-hex-char SHA-1 of the canonical source-row fields."""

def add_row_identity(
    df: pd.DataFrame,
    *,
    source_index_column: str = "source_index",
    row_id_column: str = "row_id",
) -> pd.DataFrame:
    """Return a copy with stable row_id and source_index columns.

    source_index is the original DataFrame index as an integer (0..n-1 for
    canonical loaded data); row_id is deterministic from
    (doc_id, start, end, text_sha1). Duplicate row_id values raise ValueError.
    """

def validate_row_identity(
    df: pd.DataFrame,
    *,
    require_unique: bool = True,
) -> None:
    """Validate non-null, hashable, unique row_id/source_index and required columns."""
```

Rules:

- Required columns: `row_id`, `source_index`, `doc_id`, `para_idx`, `start`, `end`,
  `text_sha1`.
- `source_index` must be integer and unique in the canonical table.
- `row_id` is stable across row reordering and dataset reloads with the same content.
- Duplicate `(doc_id, start, end)` is already forbidden by the data audit; the identity
  validator re-asserts it.
- No gold labels are added to OOF prediction artifacts.

### 5.2 Calibration — `src/st1/eval/calibration.py`

```python
@dataclass(frozen=True)
class ThresholdCalibration:
    labels: tuple[str, ...]
    thresholds: tuple[float, ...]
    fallback_threshold: float
    objective: str                 # "micro_f1" | "macro_f1" | "blend"
    min_positives: int
    support: dict[str, int]        # inner-OOF positives per label
    status: dict[str, str]         # "tuned" | "fallback_low_support" | "fallback_undefined"
    calibrated_on: str             # "inner_oof" | "deployment_cv"
    n_rows: int
    score: float

def calibrate_thresholds(
    gold: Sequence[Sequence[str]],
    probabilities: np.ndarray,
    *,
    grid: Sequence[float],
    fallback_threshold: float = 0.5,
    min_positives: int = 10,
    objective: str = "micro_f1",
    max_passes: int = 2,
    labels: Sequence[str] = LABELS,
) -> ThresholdCalibration:
    """Coordinate ascent on an inner-OOF-only objective.

    Labels with support below min_positives, or with zero support, keep the
    fallback threshold and receive an explicit status. No outer-validation
    labels may be supplied through this API.
    """

@dataclass(frozen=True)
class ThresholdArtifact:
    schema_version: str            # "st1.thresholds.v1"
    labels: tuple[str, ...]
    thresholds: tuple[float, ...]
    fallback_threshold: float
    objective: str
    min_positives: int
    calibrated_on: str
    support: dict[str, int]
    status: dict[str, str]
    calibration_score: float
    n_rows: int
    run_id: str | None
    source_artifact_hashes: dict[str, str]

    def to_json(self) -> dict: ...
    @classmethod
    def from_json(cls, payload: dict) -> ThresholdArtifact: ...

def write_threshold_artifact(path: str | Path, artifact: ThresholdArtifact) -> Path: ...
def load_threshold_artifact(
    path: str | Path,
    *,
    require_calibrated: bool = False,
) -> ThresholdArtifact:
    """Validate schema, exact label order/set, finite thresholds in (0, 1],
    and calibration provenance. require_calibrated rejects "oof"/legacy sources."""
```

Calibration rules:

- Objective `micro_f1`: exact official-compatible micro F1 over 14 frames + implicit
  `None` (empty prediction list becomes `None`).
- Objective `macro_f1`: exact official-compatible macro F1.
- Objective `blend`: `0.5 * micro_f1 + 0.5 * macro_f1`, explicitly non-official and
  configurable; must be recorded as such.
- `min_positives` default for nested is **10**. Justification: total supports are 33
  (`Cultural_identity`) and 46 (`Public_opinion`); an 80% outer-train set yields roughly
  26 and 37 inner-OOF positives, so 10 is a defensible floor while retaining a guard
  against one-positive labels. Labels below the floor use fallback and are reported.
- Legacy `per_label_min_positives: 50` remains untouched for legacy `run_cv()`.
- `fallback_threshold` default for nested is **0.5** (neutral raw baseline). Legacy
  `checkpoint_threshold: 0.25` remains untouched.
- Coordinate ascent: for each eligible label, try every grid point; accept only a strict
  improvement greater than `1e-9`; tie-break to the candidate closest to the fallback,
  then to the smaller threshold. Run at most `max_passes` deterministic passes.
- No mutation of inputs; `gold` and `probabilities` are read-only.

### 5.3 Reporting — `src/st1/eval/reporting.py`

```python
@dataclass(frozen=True)
class MetricReport:
    micro_f1: float
    macro_f1: float
    macro_f1_defined: float
    n_examples: int
    n_labels_defined: int
    support: dict[str, int]
    per_label: pd.DataFrame

def evaluate_predictions(
    gold: Sequence[Sequence[str]],
    pred: Sequence[Sequence[str]],
    *,
    include_per_label: bool = True,
) -> MetricReport:
    """Official-compatible micro/macro plus defined-label diagnostics."""

def bootstrap_metric_ci(
    gold: Sequence[Sequence[str]],
    pred: Sequence[Sequence[str]],
    groups: Sequence[object],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    metrics: Sequence[str] = ("micro_f1", "macro_f1"),
) -> dict[str, dict[str, float]]:
    """Cluster-level percentile bootstrap; all rows in a sampled group travel together."""

def threshold_stability_table(
    artifacts: Sequence[ThresholdArtifact],
) -> pd.DataFrame:
    """Per-label mean/std/min/max and status counts across outer folds."""
```

Rules:

- `micro_f1` and `macro_f1` must remain exact official-compatible values.
- `macro_f1_defined` is computed only over classes with support > 0 (including `None`
  when support > 0). It is diagnostic, never labelled official.
- `support` includes all 14 frames plus `None`.
- `None` support is the count of gold rows with empty label lists.
- Bootstrap resamples **clusters/documents**, not paragraphs, to respect within-article
  correlation. Sampling is deterministic from `seed`; use `np.random.default_rng`.
- Empty input or fewer than two clusters raises a clear `ValueError`.

### 5.4 Nested orchestration — `src/st1/train/nested.py`

```python
@dataclass(frozen=True)
class CandidateSpec:
    name: str
    config: dict[str, Any]

@dataclass(frozen=True)
class NestedRunResult:
    run_dir: Path
    audit: ClusterAuditResult
    outer_metrics: dict[str, Any]
    inner_selection: dict[str, Any]
    threshold_artifact: ThresholdArtifact
    outer_predictions_path: Path
    manifest_path: Path

def run_nested_cv(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    run_dir: str | Path,
    candidates: Sequence[CandidateSpec],
    resume: bool = False,
    fit_final: bool = False,
    dry_run: bool = False,
) -> NestedRunResult:
    """Execute the nested protocol.

    dry_run builds identity, clusters, audit, and all split manifests, but performs
    no model fitting and writes no predictions. Outer validation labels are not read
    by candidate selection, threshold calibration, or epoch selection.
    """
```

Internal contracts:

```python
def prepare_nested_data(df, cfg) -> NestedData
def build_outer_splits(nested_data, cfg) -> list[FoldSplit]
def build_inner_splits(nested_data, outer_split, cfg) -> list[FoldSplit]
def train_candidate_inner(nested_data, outer_split, inner_splits, candidate, cfg) -> CandidateInnerResult
def select_candidate_and_epochs(candidate_results, cfg) -> SelectionResult
def retrain_outer_winner(...) -> OuterModelArtifact
def predict_and_freeze_outer(...) -> OuterPredictionArtifact
def aggregate_outer_results(...) -> NestedRunResult
```

`FoldSplit` must carry both local and canonical indices:

```python
@dataclass(frozen=True)
class FoldSplit:
    train_idx: np.ndarray   # positions into the active frame
    val_idx: np.ndarray     # positions into the active frame
    train_row_ids: tuple[str, ...]
    val_row_ids: tuple[str, ...]
```

When mapping inner indices back to the full table, use
`global_index = outer_train_idx[local_index]`; never assume positional equality.

### 5.5 Encoder fixed-epoch API — `src/st1/models/encoder.py`

```python
@dataclass(frozen=True)
class FoldTrainingResult:
    validation_probabilities: np.ndarray | None
    best_epoch: int
    trained_epochs: int
    history: tuple[dict[str, float], ...]
    ap_metric: float | None

def train_fold_detailed(
    cfg,
    *,
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    output_dir,
    train_groups=None,
) -> FoldTrainingResult:
    """Inner-fold training with epoch/AP history; legacy train_fold() delegates safely."""

def fit_fixed_epochs(
    cfg,
    *,
    texts,
    labels,
    epochs: int,
    output_dir,
    groups=None,
) -> Path:
    """Outer/final training without validation or early stopping; save model/tokenizer."""
```

Compatibility:

- `train_fold()` keeps its current signature and return value.
- `fit_full()` keeps its current behavior unless it is explicitly reimplemented on top of
  `fit_fixed_epochs` with identical median-epoch semantics.
- `fit_fixed_epochs()` must not accept `val_texts`/`val_labels`; this makes outer-label
  leakage structurally impossible.
- Save `best_epoch.json` for inner folds and `fixed_epoch.json` for outer/final fits.
- Save tokenizer/model metadata as the existing inference code expects.

### 5.6 Inference threshold API — `src/st1/infer/predict.py`

```python
class MissingThresholdArtifactError(FileNotFoundError): ...

def load_threshold_artifact(
    run_dir: str | Path,
    *,
    require_calibrated: bool = False,
) -> ThresholdArtifact:
    """Prefer nested threshold metadata; validate label order and provenance."""

def load_thresholds(run_dir: str | Path) -> list[float]:
    """Legacy-compatible list loader; unchanged default behavior."""
```

Rules:

- If `thresholds.json` contains the new rich schema, validate it and return its vector.
- If it contains legacy `{"thresholds": [...]}` and `require_calibrated=False`, accept it
  with a warning and record `calibrated_on="legacy"`.
- If missing and `require_calibrated=True`, raise `MissingThresholdArtifactError`.
- If missing and `require_calibrated=False`, preserve `[0.5]*14` for historical
  compatibility.
- Never silently reorder thresholds. If `labels` is present, it must equal `LABELS`
  exactly; otherwise raise `ValueError`.

### 5.7 Artifact helpers — `src/st1/train/artifacts.py`

```python
def sha256_file(path: str | Path) -> str: ...
def sha256_text(text: str) -> str: ...
def write_json_atomic(path: str | Path, payload: dict) -> Path: ...
def write_parquet_atomic(df: pd.DataFrame, path: str | Path) -> Path: ...
def load_json(path: str | Path) -> dict: ...
def make_manifest(*, schema_version: str, **fields) -> dict: ...
def verify_artifact_hashes(manifest: dict, root: Path) -> None: ...
```

Rules:

- Write to `path.with_suffix(path.suffix + ".tmp")`, flush, `os.replace` to the final path.
- `state.json` records completed units and artifact hashes.
- Resume refuses if `dataset_hash`, `config_hash`, candidate set, or split hash differs.
- Every artifact has a schema version and generator version.

---

## 6. Configuration schema with defaults and validation

Add the following under the existing `nested:` block in `configs/base.yaml`. Existing keys
remain and keep their meaning.

```yaml
nested:
  outer_folds: 5
  inner_folds: 3
  seeds: [42]
  cluster_documents: true
  cluster_jaccard: 0.4
  cluster_min_shared: 2

  # Phase 3A audit constraints (passed to audit_document_clusters).
  audit_max_hash_document_frequency: 2
  audit_max_cluster_size: 10
  audit_strict: false
  require_audit_pass: true
  allow_audit_violations: false

  # Split construction.
  split_stratify: true
  outer_n_restarts: 20
  inner_n_restarts: 20
  require_all_labels_in_every_outer_fold: false

  # Candidate selection uses inner-only scores.
  candidate_selection_metric: micro_f1
  candidate_selection_tiebreak: [macro_f1, name]

  # Threshold calibration uses inner OOF only.
  calibration:
    grid: null                  # null -> use thresholds.grid
    min_positives: 10
    fallback_threshold: 0.5
    objective: micro_f1         # micro_f1 | macro_f1 | blend
    max_passes: 2

  # Fixed-epoch outer retraining.
  fixed_epoch:
    aggregation: median         # median only; reserved for future values
    minimum: 1

  # Reporting.
  bootstrap:
    n_resamples: 2000
    confidence: 0.95
    unit: cluster
    seed: 42

  # Optional final inference fit; never used for the nested estimate.
  final_fit:
    enabled: false
    calibration: median_outer     # median_outer | deployment_cv
```

### 6.1 Validation rules

| Key | Rule |
|---|---|
| `outer_folds` | integer >= 2; <= number of clusters |
| `inner_folds` | integer >= 2; <= outer-train cluster count for every outer fold |
| `seeds` | non-empty list of unique integers |
| `cluster_documents` | must be `true` for nested; `false` is a clear configuration error |
| `cluster_jaccard` | real in `(0, 1]`; informational only |
| `cluster_min_shared` | integer >= 2; informational only |
| `audit_max_hash_document_frequency` | integer >= 1 |
| `audit_max_cluster_size` | integer >= 1 |
| `audit_strict` | bool; passed to `audit_document_clusters(strict=...)` |
| `require_audit_pass` | bool; if true, abort when `result.passed` is false even if `audit_strict` is false |
| `allow_audit_violations` | bool; explicit override, mutually exclusive with `require_audit_pass=true` |
| `split_stratify` | bool; true uses labels only for fold balance; false uses cluster-only round-robin |
| `outer_n_restarts` / `inner_n_restarts` | integer >= 1 |
| `candidate_selection_metric` | `micro_f1` or `macro_f1`; unknown values are errors |
| `calibration.grid` | null or list of real numbers in `(0, 1]` |
| `calibration.min_positives` | integer >= 0; 0 means tune every label with support > 0 |
| `calibration.fallback_threshold` | real in `(0, 1]` |
| `calibration.objective` | `micro_f1`, `macro_f1`, or `blend`; unknown values are errors |
| `calibration.max_passes` | integer >= 1 |
| `fixed_epoch.aggregation` | only `median` in this phase |
| `fixed_epoch.minimum` | integer >= 1 |
| `bootstrap.n_resamples` | integer >= 100 |
| `bootstrap.confidence` | real in `(0, 1)` |
| `bootstrap.unit` | only `cluster` in this phase |
| `final_fit.calibration` | `median_outer` or `deployment_cv` |

Configuration validation must run before any data loading/splitting and must raise
`ValueError` with the full dotted key path.

### 6.2 Config mapping to Phase 3A

| Config key | Function argument |
|---|---|
| `nested.audit_max_hash_document_frequency` | `audit_document_clusters(max_hash_document_frequency=...)` |
| `nested.audit_max_cluster_size` | `audit_document_clusters(max_cluster_size=...)` |
| `nested.audit_strict` | `audit_document_clusters(strict=...)` |
| `nested.cluster_jaccard` | `document_clusters(jaccard_threshold=...)` (informational) |
| `nested.cluster_min_shared` | `document_clusters(min_shared=...)` (informational) |

The orchestrator must record the full audit result in `cluster_audit.json` and must not
interpret `passed=True` as "no shared hashes". It must also record
`shared_hashes`, `hash_frequency_distribution`, `cluster_size_distribution`, and
`violations` even when passing.

---

## 7. Metric definitions and edge-case behavior

### 7.1 Official-compatible metric

For each example, an empty prediction list becomes `["None"]`; empty gold becomes
`["None"]`. Binarize over `LABELS + [NONE_LABEL]` (15 columns). Compute:

- `micro_f1 = f1_score(..., average="micro", zero_division=1)`
- `macro_f1 = f1_score(..., average="macro", zero_division=1)`

This is exactly the local official scorer implementation. Do not change it to
`zero_division=0` for the official report.

### 7.2 Defined-label diagnostic

`macro_f1_defined` averages only over classes whose gold support > 0. It prevents a
zero-support class from contributing a free `1.0` when both gold and prediction are empty.
It is reported separately and never substituted for `macro_f1`.

### 7.3 Edge cases

| Case | Official behavior | Required action |
|---|---|---|
| No gold positives, no predicted positives for a class | F1 = 1.0 under `zero_division=1` | Keep official value; `macro_f1_defined` may exclude it |
| No gold positives, predicted positives exist | F1 = 0.0 | Keep |
| Gold positives, no predicted positives | F1 = 0.0 | Keep |
| Empty gold row | Treated as `None` | Keep |
| Empty prediction row | Treated as `None` | Keep |
| Label absent from calibration subset | `status="fallback_undefined"`, fallback threshold | Never crash; report support 0 |
| Label has 1..9 positives | `status="fallback_low_support"` by default | Tune only if `min_positives` lowered deliberately |
| Label has >= min positives | `status="tuned"` | Coordinate ascent |
| All labels fallback | Return fallback vector and statuses | Do not raise |
| Empty OOF / no rows | Raise `ValueError` | Prevent meaningless metrics |
| Non-finite probability | Raise `ValueError` | Never silently clip |
| Threshold outside `(0, 1]` | Raise `ValueError` | Artifact validation |
| Wrong threshold count/label order | Raise `ValueError` | Artifact validation |

### 7.4 Reporting contract

Every number must carry an explicit label from this set:

- `inner_selection` — computed on inner OOF inside outer training.
- `threshold_calibration` — calibration diagnostic on inner OOF.
- `outer_nested` — untouched outer validation aggregate.
- `outer_raw_at_fallback` — outer predictions at fallback threshold, diagnostic.
- `official_heldout` — official scorer on a truly held-out gold file, if one exists.
- `legacy_tuned_oof` — historical/reproduction only; not an unbiased final estimate.

Reports must include:

- micro-F1, macro-F1, defined-label macro-F1;
- per-label precision/recall/F1/support;
- `None` support, predicted frameless rate, `None` F1;
- cluster-level bootstrap 95% CI for micro/macro;
- per-outer-fold scores and dispersion;
- threshold stability across outer folds;
- audit summary and split support table.

---

## 8. Nested evaluation protocol, step by step

### Step 0 — Resolve configuration and candidates

1. Load `configs/base.yaml` and the selected candidate config(s).
2. Validate all nested keys (Section 6.1).
3. Resolve paths, seeds, and run directory.
4. Record the exact resolved config, package versions, Python version, git SHA or
   `"unknown"`, and a config hash.
5. Candidate set is pre-declared. No outer-driven hyperparameter search is allowed.
   Existing experiment configs are candidates; do not invent new model families.

### Step 1 — Load and validate the canonical data

1. `load_dataset(path)`.
2. Keep the original `source_index`; do not silently reorder.
3. Select `is_labeled == True` rows for evaluation.
4. Validate `labels` vocabulary and `label_matrix` shape `(n, 14)`.
5. Add `row_id`/`source_index`; validate uniqueness.
6. Compute a dataset content hash from row ids, text hashes, doc ids, and labels.

### Step 2 — Build clusters and audit

1. `cluster_series = document_clusters(labeled_df, jaccard_threshold=..., min_shared=...)`.
2. Map cluster IDs onto every labeled row by `doc_id`.
3. Call `audit_document_clusters(labeled_df, cluster_series, max_hash_document_frequency=...,
   max_cluster_size=..., strict=cfg.nested.audit_strict)`.
4. If `strict=True` and it raises, capture `.result`, write `cluster_audit.json`, and abort.
5. If `strict=False`, write the result. If `not result.passed`:
   - abort when `require_audit_pass=true` or `allow_audit_violations=false`;
   - otherwise log a high-severity warning and continue only with the explicit override.
6. Always record shared hashes and cluster-size distributions. Never treat
   `passed=True` as "no duplicate relationships".

### Step 3 — Build outer folds

1. Build `groups = cluster_id` per labeled row.
2. Call `grouped_multilabel_folds(
     doc_ids=labeled["doc_id"].to_numpy(),
     label_matrix=Y,
     groups=groups,
     n_splits=outer_folds,
     seed=seed,
     n_restarts=outer_n_restarts,
   )` when `split_stratify=true`.
3. If `split_stratify=false`, use cluster-level round-robin over sorted cluster IDs.
4. Validate:
   - every row appears in exactly one outer validation fold;
   - outer train and validation are complementary and disjoint;
   - no cluster appears in both sides;
   - every fold is non-empty;
   - all cluster IDs from the audit are preserved.
5. Record per-fold document/paragraph/cluster/label-support tables.
6. If any outer fold has zero positives for a label, record a warning. Optionally fail
   when `require_all_labels_in_every_outer_fold=true`.
7. Freeze and hash the outer split manifest before any training.

### Step 4 — Build inner folds inside each outer training set

1. Use only `outer_train_idx` rows.
2. Build `groups = cluster_id[outer_train_idx]`.
3. Call `grouped_multilabel_folds` with `n_splits=inner_folds`, the same base seed plus a
   documented outer-fold offset, and `n_restarts=inner_n_restarts`.
4. Use the **same inner split for every candidate** within an outer fold so candidate
   comparisons are paired.
5. Map local inner indices back to canonical rows:
   `global = outer_train_idx[local]`.
6. Validate the same partition/no-cluster-leakage invariants as outer folds.
7. Record and hash the inner split manifest.

Recommended seed policy:

```text
inner_seed = base_seed + 1000 * outer_fold_index + 100000 * seed_index
```

No candidate index in the seed; candidates must see identical inner folds.

### Step 5 — Candidate inner training

For each candidate and each inner fold:

1. Train on `inner_train` only.
2. Validate on `inner_val` for epoch selection. This is allowed because inner validation
   is inside outer training.
3. Use `train_fold_detailed()` and record:
   - epoch history (train loss, val AP, val best micro-F1);
   - `best_epoch`;
   - validation probabilities from the best epoch;
   - AP guard result.
4. Assemble inner OOF probabilities for all outer-training rows. Every outer-training row
   must appear exactly once across inner validation folds.
5. Do not read or retain outer-validation labels in this stage.

AP guard:

- If `average_precision_score` is non-finite, set AP to `-1.0` and rely on a deterministic
  fallback ordering: lower train loss, then earlier epoch. Log the fallback.
- If a validation subset has no positive labels at all, record `ap_undefined`; do not
  silently accept a NaN.

### Step 6 — Inner threshold calibration

1. Use only the candidate's inner OOF probabilities and inner OOF gold labels.
2. Call `calibrate_thresholds()` with the configured grid, fallback, min positives,
   objective, and max passes.
3. Record thresholds, support, status, calibration score, and `calibrated_on="inner_oof"`.
4. Compute inner selection metrics at the calibrated thresholds and at fallback.
5. Do not use outer-validation labels anywhere in this step.

### Step 7 — Candidate and epoch selection

1. Score each candidate on the inner OOF using
   `candidate_selection_metric` (`micro_f1` by default).
2. Tie-break by the configured ordering (`macro_f1`, then candidate name).
3. Select one candidate per outer fold.
4. Collect the selected candidate's inner-fold `best_epoch` values.
5. Set `fixed_epochs = max(minimum, round(median(best_epochs)))`.
6. Record all best epochs and the chosen fixed count in `selected_candidate.json`.
7. If the candidate is `tfidf`, `fixed_epochs=1` and the epoch field is recorded as
   not applicable.
8. Never consult outer-validation labels or outer-validation metrics.

### Step 8 — Outer model retraining

1. Train the selected candidate on **all outer-training rows** using
   `fit_fixed_epochs(epochs=fixed_epochs)`.
2. No validation set, no early stopping, no outer-validation rows.
3. Save model/tokenizer or joblib artifact under the outer fold directory.
4. Compute and record the checkpoint SHA-256 and model metadata.
5. Write `fixed_epoch.json` with the chosen count, inner best epochs, and source hashes.

### Step 9 — Freeze and predict outer validation once

1. Load the saved outer model and the inner-calibrated threshold artifact.
2. Predict the outer-validation rows exactly once.
3. Write predictions to a temporary file, validate row identity/count/finiteness, then
   atomically publish.
4. Only after the prediction artifact is frozen and hashed, load outer-validation gold
   labels and compute outer metrics.
5. Store:
   - outer probabilities and predicted labels;
   - `micro_f1`, `macro_f1`, defined macro, per-label table, `None` behavior;
   - cluster bootstrap CI;
   - threshold artifact id and model artifact id.
6. Do not feed outer metrics back into any earlier stage.

### Step 10 — Aggregate nested estimate

1. Concatenate all outer-validation prediction rows.
2. Verify every canonical row appears exactly once across all outer folds.
3. Verify no row appears in more than one outer fold.
4. Compute aggregate official-compatible metrics and cluster bootstrap CI.
5. Report per-outer-fold dispersion and threshold stability.
6. Clearly label the aggregate as `outer_nested`, not “tuned OOF”.

### Step 11 — Optional final fit for inference

Only when `--fit-final` or `nested.final_fit.enabled=true`:

1. Choose the final candidate from aggregated **inner selection** results across outer
   folds, never from outer metrics.
2. Set final epochs to the median of the selected outer-fold fixed epochs.
3. Determine deployment thresholds:
   - default `median_outer`: element-wise median of the outer-fold calibrated
     thresholds; record it as deployment-only;
   - optional `deployment_cv`: run a grouped 3-fold CV on all labeled rows with the final
     candidate and fixed epochs, calibrate on that OOF, then refit on all rows. This is
     deployment calibration, not an evaluation estimate.
4. Train on all labeled rows for the chosen fixed epochs.
5. Write `model/` or `model.joblib`, `thresholds.json` (rich schema plus legacy
   `thresholds` key), `st1_meta.json`, and `nested_manifest.json`.
6. Verify `04_predict.py` can load the output without modification.

### Step 12 — Resumability and failure handling

- Each outer fold, candidate, and inner fold is a completion unit in `state.json`.
- A unit is complete only after its artifacts are atomically written and hashed.
- On resume, validate the dataset/config/split hashes; refuse to reuse mismatched work.
- A failed unit leaves prior completed units intact and exits nonzero with a clear error.
- No silent fallback from a failed candidate to another candidate on the outer fold.
- No silent threshold fallback in a nested run; fallback statuses are explicit.
- Interruptions must not leave partially written parquet/JSON files.

---

## 9. Leakage prevention guarantees

| Risk | Guarantee | Enforcement |
|---|---|---|
| Threshold tuning sees outer labels | Calibration API accepts only inner OOF data | Separate function; tests mutate outer labels and assert thresholds unchanged |
| Epoch selection sees outer labels | Outer retrain API has no validation arguments | `fit_fixed_epochs()` signature |
| Candidate selection sees outer labels | Selection consumes only inner OOF metrics | Split/selection manifests and tests |
| Duplicate cluster crosses folds | Folds group by `cluster_id` | Split validation; no cluster intersection |
| Document crosses folds | Groups are clusters containing documents | Split validation |
| OOF row duplication/missing | Exactly one prediction per row/stage | Schema validation; fail on duplicates/missing |
| OOF rows misaligned | `row_id` + `source_index` + `text_sha1` | Join validation against canonical data |
| Historical tuned OOF reused as nested | Separate artifact names and metric labels | Reporting contract |
| Outer metric influences later fitting | Outer predictions frozen before metric computation | Hash then evaluate |
| Split labels influence model fitting | Labels used only for fold balancing when `split_stratify=true` | Documented decision; optional cluster-only mode |
| Audit violations hidden | Audit result always persisted | `cluster_audit.json`; abort policy |
| `passed=True` misread as no duplicates | Always persist `shared_hashes` | Manifest and report |
| Final model contaminates estimate | Final fit is a separate optional step after nested aggregation | CLI separation and metric labels |

Additional invariants to assert in code:

```text
outer_train ∩ outer_val = ∅
clusters(outer_train) ∩ clusters(outer_val) = ∅
inner_train ∩ inner_val = ∅
inner_train ∪ inner_val = outer_train
clusters(inner_train) ∩ clusters(inner_val) = ∅
all outer rows appear exactly once
all inner OOF rows appear exactly once per candidate/outer fold
outer predictions are written before outer labels are read
```

---

## 10. Artifact schemas and provenance requirements

### 10.1 Run directory layout

```text
runs/<timestamp>_nested_<experiment>/
  manifest.json
  config.json
  state.json
  cluster_audit.json
  dataset_manifest.json
  split_manifest.parquet
  candidates.json
  inner/
    outer_00/
      candidate_<name>/
        inner_folds.json
        training_history.json
        inner_oof.parquet
        thresholds.json
        metrics.json
  outer/
    outer_00/
      selected_candidate.json
      fixed_epoch.json
      model/                    # or model.joblib
      thresholds.json
      predictions.parquet
      metrics.json
  oof/
    inner_oof.parquet
    outer_predictions.parquet
  nested_metrics.json
  thresholds.json
  per_label_outer.csv
  logs/
```

### 10.2 `split_manifest.parquet`

One row per canonical paragraph row per split assignment:

| Column | Type | Meaning |
|---|---|---|
| `row_id` | string | stable hash identity |
| `source_index` | int64 | original canonical row position |
| `doc_id` | string | article id |
| `para_idx` | int64 | dataset paragraph index |
| `cluster_id` | string | Any-Shared cluster |
| `seed` | int64 | protocol seed |
| `outer_fold` | int64 | outer validation fold |
| `inner_fold` | int64/null | inner validation fold; null for outer-only manifest |
| `split_role` | string | `outer_train`, `outer_val`, `inner_train`, `inner_val` |

Validation: no duplicate `(row_id, seed, outer_fold, split_role)`; every row appears once
per role partition.

### 10.3 `inner_oof.parquet` and `outer_predictions.parquet`

Common columns:

| Column | Type | Required |
|---|---|---|
| `schema_version` | string | yes |
| `row_id` | string | yes |
| `source_index` | int64 | yes |
| `doc_id` | string | yes |
| `para_idx` | int64 | yes |
| `start` | int64 | yes |
| `end` | int64 | yes |
| `text_sha1` | string | yes |
| `cluster_id` | string | yes |
| `seed` | int64 | yes |
| `outer_fold` | int64 | yes |
| `stage` | string | `inner_oof` or `outer_prediction` |
| `candidate` | string | yes |
| `inner_fold` | int64/null | inner OOF only |
| `prob_<label>` ×14 | float64 | yes |
| `predicted_labels` | list[string] | yes |
| `threshold_artifact_id` | string | yes |
| `model_artifact_id` | string | yes |

No gold labels are stored in prediction artifacts. Validation joins `row_id` to the
canonical dataset for scoring.

Rules:

- Probabilities finite and in `[0, 1]`.
- `predicted_labels` contains only `LABELS`, no `"None"` string.
- Exactly one inner OOF row per `(row_id, seed, outer_fold, candidate)`.
- Exactly one outer prediction row per `(row_id, seed, outer_fold)`.
- Every `row_id` exists in the canonical dataset and matches `doc_id`/`start`/`end`/
  `text_sha1`.
- Every `cluster_id` exists in `cluster_audit.json`.

### 10.4 `thresholds.json` / threshold artifact

```json
{
  "schema_version": "st1.thresholds.v1",
  "labels": [...14 labels...],
  "thresholds": [...14 floats...],
  "fallback_threshold": 0.5,
  "objective": "micro_f1",
  "min_positives": 10,
  "calibrated_on": "inner_oof",
  "support": {"Capacity_and_resources": 0, "...": 0},
  "status": {"Capacity_and_resources": "tuned", "...": "fallback_low_support"},
  "calibration_score": 0.0,
  "n_rows": 0,
  "run_id": "2026...",
  "source_artifact_hashes": {"inner_oof.parquet": "<sha256>"}
}
```

The file also keeps a top-level `"thresholds"` list for legacy `load_thresholds()`
compatibility. `calibrated_on` must be one of `inner_oof`, `deployment_cv`, or `legacy`;
`require_calibrated=True` rejects `legacy` and missing labels.

### 10.5 `manifest.json`

Required fields:

```json
{
  "schema_version": "st1.nested.manifest.v1",
  "generator_version": "...",
  "run_id": "...",
  "created_at_utc": "...",
  "git_sha": "unknown-or-sha",
  "python_version": "...",
  "package_versions": {"numpy": "...", "pandas": "...", "sklearn": "...", "torch": "...", "transformers": "..."},
  "config": {...},
  "config_hash": "...",
  "dataset": {"path": "...", "sha256": "...", "n_rows": 1036, "n_documents": 96},
  "cluster_audit": {"passed": true, "n_documents": 96, "n_clusters": 93, "n_shared_hashes": 7, "max_hash_frequency": 2, "violations": []},
  "candidates": [...],
  "seeds": [42],
  "outer_folds": 5,
  "inner_folds": 3,
  "split_manifest_sha256": "...",
  "artifacts": [{"path": "...", "sha256": "..."}],
  "status": "running|complete|failed",
  "failure": null
}
```

### 10.6 `state.json`

```json
{
  "schema_version": "st1.nested.state.v1",
  "config_hash": "...",
  "dataset_hash": "...",
  "split_hash": "...",
  "completed": [
    "outer_00/candidate_e2/inner_00",
    "outer_00/candidate_e2/inner_01",
    "outer_00/candidate_e2/calibration"
  ],
  "artifacts": {"path": "sha256"},
  "last_error": null
}
```

Resume rules:

- Refuse to resume if any of `config_hash`, `dataset_hash`, `split_hash`, seeds, or
  candidates differ.
- Recompute hashes of completed artifacts; if a file is missing/corrupt, mark the unit
  incomplete.
- Never reuse an outer prediction whose model/threshold hash does not match.

---

## 11. CLI and inference compatibility strategy

### 11.1 New CLI — `scripts/08_nested_eval.py`

Usage examples:

```bash
# Plan/audit only; no model fitting
python scripts/08_nested_eval.py --exp e2_xlmr_para --dry-run

# One candidate, full nested evaluation
python scripts/08_nested_eval.py --exp e2_xlmr_para --seed-index 0

# Two pre-declared candidates; selection uses inner OOF only
python scripts/08_nested_eval.py \
  --candidate e2_xlmr_para \
  --candidate e6_roberta_ctx

# Resume after interruption
python scripts/08_nested_eval.py --exp e6_roberta_ctx --resume

# Nested evaluation plus final inference model
python scripts/08_nested_eval.py --exp e6_roberta_ctx --fit-final
```

Arguments:

| Argument | Meaning |
|---|---|
| `--exp NAME` | single candidate shortcut |
| `--candidate NAME` (repeatable) | explicit candidate set; mutually exclusive with `--exp` |
| `--data PATH` | training parquet; default from config |
| `--data-root`, `--lang` | existing dataset resolution |
| `--seed-index INT` | choose from `nested.seeds` |
| `--outer-folds`, `--inner-folds` | explicit overrides; still validated |
| `--dry-run` | identity + clusters + audit + split manifests only |
| `--resume` | continue a matching run |
| `--force` | allow a new run despite an existing incomplete run |
| `--fit-final` | train the final inference model after nested evaluation |
| `--allow-audit-violations` | explicit override of `require_audit_pass` |
| `--strict-metrics` | require official scorer parity checks before writing final report |
| `--tag` | run-directory suffix |

Exit codes:

- `0`: success (including dry-run).
- `2`: audit gate failure.
- `3`: configuration/data/identity error.
- `4`: training/runtime failure.
- `5`: artifact validation/resume mismatch.

### 11.2 Legacy CLI compatibility

- `scripts/03_train.py` remains the legacy grouped-CV entry point. It continues to use
  `run_cv()` and the legacy `thresholds.json`/`cv_metrics.json` schema.
- `scripts/04_predict.py` remains compatible with historical and new run directories.
  Add optional `--require-calibration` for nested runs; without it, historical fallback
  behavior is preserved.
- `scripts/05_score.py` remains unchanged; optionally use the official scorer with
  `--scorer` and `--frames configs/labels.txt`.
- `scripts/06_make_submission.py` remains unchanged; it calls `04_predict.py` and works
  as soon as a nested run has a final model and thresholds.
- `Makefile` may add `nested` but existing targets remain.

### 11.3 Inference compatibility checks

Before loading a model for prediction:

1. `config.json` exists and parses.
2. `thresholds.json` exists; if `--require-calibration`, its schema/labels/provenance
   validate.
3. Model artifact exists: `model.joblib` or `model/`.
4. `st1_meta.json` has `max_length`; encoder predictor uses it.
5. Label order is exactly `LABELS`.
6. Historical runs without rich metadata load only in permissive mode and log a warning.

Clear error classes/messages:

- `MissingThresholdArtifactError`: "No calibration artifact found; run nested evaluation
  with --fit-final or pass --allow-default-thresholds."
- `IncompatibleThresholdArtifactError`: "Threshold labels do not match LABELS; expected
  ... got ..."
- `IncompatibleModelArtifactError`: "No model.joblib or model/ directory in ..."

### 11.4 Prediction row identity for inference

`04_predict.py` writes official TSVs by echoing the participant file; that remains
unchanged. The nested evaluation's OOF provenance is separate from inference. Optional
inference sidecar:

```json
{
  "run_id": "...",
  "model_artifact": "model/",
  "threshold_artifact": "thresholds.json",
  "participant": "...",
  "row_count": 558,
  "row_ids": ["..."],
  "created_at_utc": "..."
}
```

Do not add `None` to official TSVs; the writer already forbids it.

---

## 12. Unit, integration, and regression test plan

### 12.1 Identity and provenance

| Test | Assertion |
|---|---|
| `test_row_id_is_deterministic_and_order_invariant` | Same content in different row order yields same row_id |
| `test_row_id_changes_when_source_content_changes` | Changing text hash changes row_id |
| `test_duplicate_row_id_raises` | Duplicate `(doc_id,start,end,text_sha1)` rejected |
| `test_source_index_preserved` | Original index retained; no silent reordering |
| `test_oof_schema_rejects_duplicate_rows` | Duplicate `(row_id, seed, outer_fold, candidate)` rejected |
| `test_oof_schema_rejects_missing_rows` | Missing outer or inner rows detected |
| `test_oof_schema_rejects_bad_probabilities` | NaN/Inf/out-of-range rejected |
| `test_oof_does_not_contain_gold_labels` | No label columns in prediction artifacts |
| `test_identity_validation_does_not_mutate_frame` | Input frame unchanged |

### 12.2 Calibration and metrics

| Test | Assertion |
|---|---|
| `test_calibration_matches_official_metric_on_fixture` | Micro/macro equal scorer-compatible values |
| `test_calibration_micro_objective` | Selected thresholds improve micro on synthetic fixture |
| `test_calibration_macro_objective` | Macro objective selects expected thresholds |
| `test_calibration_blend_objective` | Blend is reported as non-official |
| `test_zero_support_label_uses_fallback_and_status` | Status `fallback_undefined`; no crash |
| `test_low_support_label_uses_fallback` | Status `fallback_low_support` |
| `test_rare_label_above_min_is_tuned` | `Cultural_identity`-style support tunes |
| `test_threshold_grid_boundary` | Candidate exactly at 0/1 rejected; 0.05/0.8 accepted |
| `test_calibration_is_deterministic` | Same inputs yield identical artifact |
| `test_calibration_does_not_mutate_inputs` | Gold/probability arrays unchanged |
| `test_threshold_artifact_roundtrip` | JSON roundtrip equal; label order preserved |
| `test_threshold_artifact_rejects_wrong_labels` | Clear `ValueError` |
| `test_threshold_artifact_rejects_outer_calibration` | `require_calibrated` rejects `outer_validation`/`oof` |
| `test_defined_macro_excludes_zero_support` | `macro_f1_defined` differs correctly |
| `test_no_positive_no_negative_f1_is_one` | Official `zero_division=1` behavior |
| `test_no_gold_positive_with_prediction_is_zero` | Correct zero F1 |
| `test_bootstrap_is_deterministic_and_cluster_level` | Same seed; all group rows travel together |
| `test_bootstrap_rejects_too_few_clusters` | Clear error |

### 12.3 Splits and audit

| Test | Assertion |
|---|---|
| `test_outer_folds_group_by_cluster` | No cluster/doc appears in both sides |
| `test_outer_folds_cover_every_row_once` | Exact partition |
| `test_inner_folds_group_by_cluster` | No cluster crosses inner sides |
| `test_inner_folds_are_subset_of_outer_train` | All inner rows in outer train |
| `test_inner_split_same_for_all_candidates` | Paired candidate comparison |
| `test_split_is_deterministic` | Same seed/restarts yields identical arrays |
| `test_split_support_table_matches_labels` | Per-fold support computed correctly |
| `test_nested_calls_audit_before_splitting` | Fake audit records call order |
| `test_audit_violation_blocks_when_required` | Raises before training |
| `test_audit_pass_still_reports_shared_hashes` | Manifest contains shared hashes |
| `test_config_keys_map_to_audit_arguments` | Correct kwargs forwarded |
| `test_any_shared_policy_unchanged` | Cluster assignment equals `document_clusters()` directly |

### 12.4 Nested orchestration and leakage

Use a fake/tiny trainer to keep tests fast and CPU-only.

| Test | Assertion |
|---|---|
| `test_outer_labels_do_not_affect_calibration` | Mutating outer labels leaves inner thresholds unchanged |
| `test_outer_labels_do_not_affect_candidate_selection` | Selection identical after outer label mutation |
| `test_outer_labels_do_not_affect_fixed_epoch` | Chosen epoch identical after mutation |
| `test_outer_metrics_computed_after_freeze` | Metrics function cannot run before prediction hash exists |
| `test_each_row_predicted_once_per_outer_fold` | Exact counts |
| `test_no_cluster_crosses_outer_fold` | Constructed duplicate cluster kept together |
| `test_retrain_uses_fixed_epochs` | Fake trainer receives exact `fixed_epochs` |
| `test_fixed_epoch_is_median_of_inner_best_epochs` | Correct median and minimum |
| `test_candidate_tiebreak_is_deterministic` | Macro then name |
| `test_resume_skips_completed_units` | Fake trainer call count |
| `test_resume_rejects_changed_config` | `ArtifactMismatchError` |
| `test_interrupted_artifact_is_not_considered_complete` | Corrupt file re-runs unit |
| `test_failed_candidate_does_not_fall_back` | Nonzero/failed result |
| `test_final_fit_is_optional_and_separate` | No final model by default |
| `test_legacy_run_cv_unchanged` | Synthetic output equals pre-change fixture |
| `test_group_kfold_indices_unchanged` | Existing tests plus direct fixture |

### 12.5 CLI and integration

| Test | Assertion |
|---|---|
| `test_nested_cli_dry_run` | Builds audit/splits, no model files |
| `test_nested_cli_tfidf_tiny_pipeline` | Full tiny synthetic nested run succeeds |
| `test_nested_cli_encoder_is_not_run_without_gpu` | Tiny pipeline uses tfidf; encoder path mocked |
| `test_predict_accepts_nested_run` | `04_predict.py` loads model + thresholds |
| `test_predict_requires_calibration_flag` | Missing artifact raises with flag |
| `test_predict_legacy_run_still_works` | Historical-style thresholds accepted |
| `test_submission_after_final_fit` | Writer/validator/package work |
| `test_invalid_nested_config_raises` | Dotted key path in message |
| `test_audit_failure_exit_code` | Exit code 2 |
| `test_resume_mismatch_exit_code` | Exit code 5 |

### 12.6 Regression gates

- `python -m pytest tests/test_splits_clusters.py tests/test_splits_multilabel.py tests/test_splits.py -o addopts="" -q`
  must remain green.
- `python -m pytest -o addopts="" -q` must remain green.
- Ruff on all changed/new Python files must pass.
- `tests/test_metrics.py` official-scorer parity must remain exact.
- No historical artifact or dataset file may change.

---

## 13. Acceptance criteria for every major component

### 13.1 Identity and OOF provenance

- [ ] Every canonical labeled row has exactly one stable `row_id` and `source_index`.
- [ ] Duplicate/missing/misaligned OOF rows are rejected.
- [ ] Prediction artifacts contain no gold labels.
- [ ] Every prediction traces to exactly one source row, cluster, fold, candidate, and seed.
- [ ] Artifact roundtrip and hash validation pass.

### 13.2 Metrics and reporting

- [ ] Official-compatible micro/macro F1 match the local scorer fixture exactly.
- [ ] `None` empty-list behavior matches the scorer.
- [ ] Defined-label macro and support tables are reported separately.
- [ ] No-positive/no-negative/undefined-support cases have explicit tests.
- [ ] Cluster bootstrap is deterministic and cluster-level.

### 13.3 Threshold calibration

- [ ] Calibration runs only on inner OOF.
- [ ] Labels below the support floor use explicit fallback statuses.
- [ ] `Cultural_identity` and `Public_opinion` are handled according to configured support.
- [ ] Objective is configurable and recorded; blend is marked non-official.
- [ ] Threshold artifact validates schema, labels, range, and provenance.
- [ ] No outer labels are accepted by the calibration API.

### 13.4 Splits and Phase 3A integration

- [ ] `document_clusters()` and `audit_document_clusters()` are called before splitting.
- [ ] Audit config keys map correctly.
- [ ] Audit violations block unless explicitly overridden.
- [ ] `passed=True` does not suppress shared-hash reporting.
- [ ] Outer/inner folds group by cluster; no cluster crosses folds.
- [ ] Any-Shared policy and `group_kfold_indices()` are unchanged.

### 13.5 Nested orchestration

- [ ] Outer validation is predicted once and never used for selection/calibration/epochs.
- [ ] Candidate selection uses only inner OOF.
- [ ] Outer retraining uses fixed epochs derived only from inner best epochs.
- [ ] Every outer-training row appears exactly once in inner OOF.
- [ ] Every canonical row appears exactly once in outer predictions.
- [ ] Per-fold and aggregate metrics are clearly labelled.
- [ ] Resumability and failure handling are tested.
- [ ] Legacy `run_cv()` output is unchanged.

### 13.6 CLI and inference

- [ ] `08_nested_eval.py --dry-run` works without training.
- [ ] Full tiny TF-IDF nested run works on CPU.
- [ ] `04_predict.py` can load nested run artifacts.
- [ ] Missing/incompatible calibration artifacts fail clearly in strict mode.
- [ ] Historical run directories still load in permissive mode.
- [ ] Submission writer/validator/package still pass.

### 13.7 Documentation and scope

- [ ] `docs/PHASE_3_MASTER_IMPLEMENTATION_PLAN.md` exists.
- [ ] README/runbook/decisions document the new command and the distinction from legacy CV.
- [ ] Historical E2–E6 results remain untouched and are never called unbiased.
- [ ] No dataset or checkpoint is committed.

---

## 14. Risks, trade-offs, and unresolved decisions

### 14.1 Risks and trade-offs

1. **Compute cost.** For 2 candidates, 5 outer × 3 inner × 2 = 30 inner fits plus 5 outer
   retrains. At 8 epochs on 1,036 rows this is substantial but feasible on a GPU; CPU
   transformer training is impractical. Resumability and `--dry-run` are mandatory.
2. **Fixed-epoch approximation.** Median inner best epoch on ~75% of the data may not be
   optimal for the full outer training set. It is defensible and leakage-free; log all
   inner epochs so the choice is auditable.
3. **Rare-label instability.** With 33 and 46 positives, even inner OOF calibration is
   noisy. Lowering `min_positives` to 10 enables tuning but may overfit thresholds;
   fallback statuses and confidence intervals are required.
4. **Stratified splitting uses labels.** `grouped_multilabel_folds` uses aggregate label
   counts to balance folds. This is fold design, not model fitting, but it is not
   label-blind. If a maximally strict interpretation is required, use
   `split_stratify=false` and accept rarer-label imbalance.
5. **Macro metric ambiguity.** Official macro includes zero-support classes with
   `zero_division=1`; defined-label macro is more informative but not official. Report both.
6. **Threshold stability.** Calibrated thresholds may vary across outer folds; report
   mean/std and do not hide instability.
7. **Final deployment thresholds.** Median outer thresholds are simple but based on
   ~80% training subsets. A dedicated deployment CV is better calibrated but costs extra
   fits. This is a configurable choice.
8. **Historical artifacts.** E2–E6 lack weights and row-level provenance; they cannot be
   re-evaluated under the nested protocol without retraining. Keep them as historical
   evidence only.
9. **No dev gold.** The nested estimate is the only current unbiased internal estimate;
   official held-out scoring remains impossible until gold is released.
10. **No `.git`.** Git SHA will be `"unknown"`. Record dataset/config/artifact hashes
    instead.
11. **Windows file permissions.** Use atomic writes and the approved temp base directory
    for tests to avoid the known pytest permission issue.

### 14.2 Unresolved decisions for Build owner

| Decision | Recommended default | Alternative |
|---|---|---|
| Official ranking objective | Report micro and macro; primary `micro_f1` | `macro_f1` or `blend` |
| `calibration.min_positives` | 10 | Keep 50 for strict rarity guard |
| `calibration.fallback_threshold` | 0.5 | 0.25 (legacy start) |
| Calibration objective | `micro_f1` | `macro_f1`, `blend` |
| Outer split stratification | `split_stratify=true` | Cluster-only round-robin |
| Number of seeds | `[42]` | Multiple seeds, higher cost |
| Candidate set | Existing E2/E6 configs | Single candidate only |
| Final thresholds | `median_outer` | `deployment_cv` |
| Audit violations | Abort by default | Explicit `--allow-audit-violations` |
| Final model fit | Optional `--fit-final` | Always fit after nested run |

No unresolved decision may be silently hard-coded; each must be recorded in
`manifest.json`.

---

## 15. Recommended implementation order within the single Build phase

### Stage 0 — Baseline freeze

1. Record current test/Ruff baselines.
2. Copy this plan to `docs/PHASE_3_MASTER_IMPLEMENTATION_PLAN.md`.
3. Confirm no historical artifact/dataset changes.

### Stage 1 — Config and identity

1. Add nested config keys and validation.
2. Implement `src/st1/data/identity.py`.
3. Tests for identity, config validation, and no mutation.
4. Gate: identity/config tests + full suite.

### Stage 2 — Metrics, calibration, reporting

1. Add official-compatible edge-case/defined-macro helpers.
2. Implement `calibration.py`.
3. Implement `reporting.py` and bootstrap.
4. Tests for parity, rare labels, fallbacks, artifacts, bootstrap.
5. Gate: metrics/calibration/reporting tests + existing metrics tests.

### Stage 3 — Artifact/manifest layer

1. Implement atomic JSON/parquet writes, hashing, state/manifest helpers.
2. Tests for atomicity, resume validation, schema versions.
3. Gate: artifact tests.

### Stage 4 — Encoder fixed-epoch support

1. Add `FoldTrainingResult`, `train_fold_detailed()`, `fit_fixed_epochs()`.
2. Add AP non-finite guard.
3. Keep `train_fold()`/`fit_full()` behavior identical.
4. Tests for epoch history, fixed epochs, no-validation guarantee.
5. Gate: encoder tests + regression.

### Stage 5 — Nested splits and audit integration

1. Implement `prepare_nested_data`, outer/inner split builders, audit call.
2. Implement split manifests and support tables.
3. Tests for cluster grouping, determinism, audit gate.
4. Gate: nested split/audit tests.

### Stage 6 — Nested orchestration

1. Implement candidate inner training, calibration, selection, fixed-epoch retrain,
   outer freeze/predict, aggregation.
2. Implement resumability/failure handling.
3. Fake/tiny trainer tests for leakage and protocol invariants.
4. Gate: nested orchestration tests + full suite.

### Stage 7 — CLI and inference

1. Implement `scripts/08_nested_eval.py`.
2. Add strict threshold loading and `--require-calibration`.
3. Add tiny CPU integration test and historical compatibility test.
4. Gate: CLI/inference/submission tests.

### Stage 8 — Reporting, docs, final verification

1. Write final reports/manifests and threshold stability tables.
2. Update README/runbook/decisions.
3. Run complete test suite, Ruff, config parsing, artifact validation.
4. Confirm no training/CV/OOF/threshold/inference/GPU was run outside intended Build
   verification. (Planning itself ran none.)
5. Gate: all acceptance criteria and regression gates.

### Stage 9 — Stop

Do not begin any Phase 4 work. Do not re-run historical experiments. Do not overwrite
E2–E6 artifacts.

---

## 16. Final confirmations for this planning phase

- **Files modified during planning:** only the staging copy of this planning document at
  `C:\Users\Shehab\.opencode\plan\PHASE_3_MASTER_IMPLEMENTATION_PLAN.md`. Build Mode must
  copy it to `docs/PHASE_3_MASTER_IMPLEMENTATION_PLAN.md`.
- **No source, config, test, dataset, checkpoint, submission, historical result, or
  artifact file was modified.**
- **No model training, CV, nested CV, OOF generation, threshold optimization, inference,
  submission generation, GPU initialization, model loading, dataset rebuild, or dataset
  download was performed.**
- **Read-only inspection performed:** repository source, tests, configs, docs, historical
  artifacts, and the local official scorer source.
- **Existing verification baseline:** 157 passed, 1 skipped; Ruff passed; reference
  temporary dataset 96 documents / 93 clusters / 7 shared hashes.
- **Policy preserved:** Any-Shared Hash, transitive components, `group_kfold_indices()`
  unchanged, legacy `run_cv()` behavior unchanged unless an explicitly justified additive
  compatibility layer is introduced.
- **Historical experiments:** E2–E6 remain untouched and are not presented as unbiased
  evaluation results.

**Final status: Phase 3 Master Planning complete; Phase 4 Unified Build not started.**
