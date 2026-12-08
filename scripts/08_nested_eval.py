"""Leakage-safe nested evaluation for Subtask 1.

Usage:
    python scripts/08_nested_eval.py --exp e2_xlmr_para --dry-run
    python scripts/08_nested_eval.py --exp e2_xlmr_para
    python scripts/08_nested_eval.py --candidate e2_xlmr_para --candidate e6_roberta_ctx
    python scripts/08_nested_eval.py --exp e2_xlmr_para --resume
    python scripts/08_nested_eval.py --run runs/20261207-..._nested_e2 --resume
    python scripts/08_nested_eval.py --exp e6_roberta_ctx --fit-final
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: E402,F401

from st1.data.build import load_dataset  # noqa: E402
from st1.eval.official import run_official_scorer  # noqa: E402
from st1.eval.reporting import evaluate_predictions  # noqa: E402
from st1.train.artifacts import ArtifactMismatchError  # noqa: E402
from st1.train.nested import (  # noqa: E402
    CandidateSpec,
    NestedAuditError,
    load_nested_settings,
    record_validation_result,
    run_nested_cv,
)
from st1.utils.config import (  # noqa: E402
    load_config,
    new_run_dir,
    resolve_data_root,
    resolve_path,
)
from st1.utils.logging import get_logger  # noqa: E402

log = get_logger("st1.nested.cli")

EXIT_OK = 0
EXIT_AUDIT = 2
EXIT_CONFIG = 3
EXIT_RUNTIME = 4
EXIT_ARTIFACT = 5


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", default=None, help="Single candidate config name")
    parser.add_argument(
        "--candidate",
        action="append",
        default=None,
        help="Candidate config name; repeat for a pre-declared candidate set",
    )
    parser.add_argument("--data", default=None, help="Path to the training parquet")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--lang", default="EN")
    parser.add_argument("--run", default=None, help="Existing run directory (for --resume)")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Move an existing non-resumed --run directory aside and start fresh",
    )
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--outer-folds", type=int, default=None)
    parser.add_argument("--inner-folds", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Build audit and splits only")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--fit-final",
        action="store_true",
        help="Train the deployment model after nested evaluation",
    )
    parser.add_argument(
        "--allow-audit-violations",
        action="store_true",
        help="Explicitly continue when the cluster audit reports violations",
    )
    parser.add_argument(
        "--strict-metrics",
        action="store_true",
        help="Recompute aggregate metrics and fail on any mismatch",
    )
    parser.add_argument(
        "--scorer",
        default=None,
        help="Path to scorer-subtask-1.py for an official parity check",
    )
    parser.add_argument(
        "--frames",
        default="configs/labels.txt",
        help="Frame list passed to the official scorer",
    )
    parser.add_argument("--tag", default=None, help="Run-directory suffix")
    return parser


def _resolve_data_path(cfg: dict, args) -> Path:
    processed = resolve_path(
        cfg.get("paths", {}).get("processed"), Path("data/processed")
    )
    if args.data:
        return Path(args.data)
    return processed / f"{args.lang.lower()}_st1_train.parquet"


def _report_audit(audit) -> None:
    log.error(
        "cluster audit blocked the run: %d documents, %d clusters, %d violation(s)",
        audit.n_documents,
        audit.n_clusters,
        len(audit.violations),
    )
    for violation in audit.violations:
        log.error("  - %s", violation)
    log.error(
        "shared hashes: %d (passed=True never means 'no duplicates')",
        len(audit.shared_hashes),
    )


def _strict_metric_check(df, result) -> None:
    import pandas as pd

    from st1.data.identity import add_row_identity

    predictions = pd.read_parquet(result.outer_predictions_path)
    canonical = add_row_identity(df.reset_index(drop=True))
    if "is_labeled" in canonical.columns:
        canonical = canonical.loc[canonical["is_labeled"].astype(bool)]
    gold_by_id = dict(
        zip(canonical["row_id"].tolist(), canonical["labels"].tolist(), strict=True)
    )
    gold = [gold_by_id[row_id] for row_id in predictions["row_id"]]
    report = evaluate_predictions(gold, predictions["predicted_labels"].tolist())
    if abs(report.micro_f1 - result.outer_metrics["micro_f1"]) > 1e-9:
        raise ValueError("aggregate micro-F1 mismatch in strict metric check")
    if abs(report.macro_f1 - result.outer_metrics["macro_f1"]) > 1e-9:
        raise ValueError("aggregate macro-F1 mismatch in strict metric check")


def _write_scoring_tsv(path: Path, rows, labels) -> Path:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row, row_labels in zip(rows, labels, strict=True):
            handle.write(f"{row.doc_id}\t{int(row.start)}\t{int(row.end)}")
            cleaned = [label for label in row_labels if label]
            if cleaned:
                handle.write("\t" + "\t".join(cleaned))
            handle.write("\n")
    return path


def _official_metric_check(df, result, *, scorer: Path, frames: Path) -> None:
    import pandas as pd

    from st1.data.identity import add_row_identity

    predictions = pd.read_parquet(result.outer_predictions_path)
    canonical = add_row_identity(df.reset_index(drop=True))
    if "is_labeled" in canonical.columns:
        canonical = canonical.loc[canonical["is_labeled"].astype(bool)]
    gold_by_id = dict(
        zip(canonical["row_id"].tolist(), canonical["labels"].tolist(), strict=True)
    )

    temp_dir = result.run_dir / "strict_metrics"
    temp_dir.mkdir(parents=True, exist_ok=True)
    gold_path = _write_scoring_tsv(
        temp_dir / "gold.tsv",
        predictions.itertuples(index=False),
        [gold_by_id[row_id] for row_id in predictions["row_id"]],
    )
    pred_path = _write_scoring_tsv(
        temp_dir / "predictions.tsv",
        predictions.itertuples(index=False),
        predictions["predicted_labels"].tolist(),
    )
    official = run_official_scorer(
        scorer,
        gold_path=gold_path,
        pred_path=pred_path,
        frames_path=frames,
    )
    for metric in ("micro_f1", "macro_f1"):
        expected = float(result.outer_metrics[metric])
        actual = float(official[metric])
        if abs(actual - expected) > 1e-6:
            raise ValueError(
                f"official scorer {metric} mismatch: local={expected}, official={actual}"
            )
    log.info(
        "official scorer parity confirmed: micro-F1=%.4f macro-F1=%.4f",
        official["micro_f1"],
        official["macro_f1"],
    )


def _latest_run_dir(cfg: dict, suffix: str) -> Path | None:
    runs_dir = resolve_path(cfg.get("paths", {}).get("runs"), Path("runs"))
    candidates = [
        path
        for path in runs_dir.glob(f"*_{suffix}")
        if path.is_dir() and (path / "state.json").exists()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: (path.stat().st_mtime, path.name))


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    if args.exp and args.candidate:
        parser.error("--exp and --candidate are mutually exclusive")
    names = [args.exp] if args.exp else list(args.candidate or [])
    if not names:
        parser.error("provide --exp or at least one --candidate")
    if args.dry_run and args.fit_final:
        parser.error("--dry-run and --fit-final are mutually exclusive")
    if args.force and not args.run:
        parser.error("--force requires --run")
    if args.dry_run and args.strict_metrics:
        parser.error("--dry-run and --strict-metrics are mutually exclusive")

    overrides: dict = {}
    nested_overrides: dict = {}
    if args.outer_folds is not None:
        nested_overrides["outer_folds"] = args.outer_folds
    if args.inner_folds is not None:
        nested_overrides["inner_folds"] = args.inner_folds
    if nested_overrides:
        overrides["nested"] = nested_overrides

    try:
        run_cfg = load_config(None, overrides=overrides)
        settings = load_nested_settings(run_cfg)
        candidate_configs = [load_config(name, overrides=overrides) for name in names]
    except (FileNotFoundError, ValueError, TypeError) as exc:
        log.error("configuration error: %s", exc)
        return EXIT_CONFIG

    candidates = [
        CandidateSpec(name=name, config=config)
        for name, config in zip(names, candidate_configs, strict=True)
    ]

    data_path = _resolve_data_path(run_cfg, args)
    data_root = resolve_data_root(run_cfg, args.data_root)
    if not data_path.exists():
        log.error(
            "missing %s (data root: %s); run scripts/02_build_dataset.py first",
            data_path,
            data_root,
        )
        return EXIT_CONFIG
    try:
        df = load_dataset(data_path)
    except Exception as exc:  # noqa: BLE001 - data loading is untrusted
        log.error("could not load dataset: %s", exc)
        return EXIT_CONFIG

    if args.run:
        run_dir = Path(args.run)
        if args.resume:
            if not run_dir.exists():
                log.error("run directory does not exist: %s", run_dir)
                return EXIT_CONFIG
        elif run_dir.exists() and any(run_dir.iterdir()):
            if not args.force:
                log.error(
                    "run directory already exists: %s; pass --resume or --force",
                    run_dir,
                )
                return EXIT_CONFIG
            stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            backup = run_dir.with_name(f"{run_dir.name}.bak-{stamp}")
            run_dir.rename(backup)
            log.warning("moved existing run directory to %s", backup)
    elif args.resume:
        suffix = args.tag or names[0]
        run_dir = _latest_run_dir(run_cfg, suffix)
        if run_dir is None:
            log.error("no resumable run directory found for suffix %r", suffix)
            return EXIT_CONFIG
        log.info("resuming latest matching run: %s", run_dir)
    else:
        try:
            run_dir = new_run_dir(run_cfg, tag=args.tag or names[0])
        except OSError as exc:
            log.error("could not create run directory: %s", exc)
            return EXIT_CONFIG

    log.info("candidates: %s", ", ".join(names))
    log.info("run dir:    %s", run_dir)
    log.info(
        "protocol:   %d outer x %d inner folds, seeds=%s, dry_run=%s, fit_final=%s",
        settings.outer_folds,
        settings.inner_folds,
        list(settings.seeds),
        args.dry_run,
        args.fit_final,
    )

    try:
        result = run_nested_cv(
            df,
            run_cfg,
            run_dir=run_dir,
            candidates=candidates,
            resume=args.resume,
            fit_final=args.fit_final,
            dry_run=args.dry_run,
            seed_index=args.seed_index,
            data_path=str(data_path),
            allow_audit_violations=args.allow_audit_violations,
            strict_metrics_pending=args.strict_metrics,
        )
    except NestedAuditError as exc:
        _report_audit(exc.audit)
        return EXIT_AUDIT
    except ArtifactMismatchError as exc:
        log.error("artifact/resume mismatch: %s", exc)
        return EXIT_ARTIFACT
    except (ValueError, FileNotFoundError) as exc:
        log.error("configuration or data error: %s", exc)
        return EXIT_CONFIG
    except Exception as exc:  # noqa: BLE001 - report and exit nonzero
        log.error("nested evaluation failed: %s", exc)
        traceback.print_exc()
        return EXIT_RUNTIME

    if args.dry_run:
        log.info("dry run complete: %s", result.manifest_path)
        return EXIT_OK

    if args.strict_metrics:
        scorer_path = (
            resolve_path(args.scorer, Path(args.scorer)) if args.scorer else None
        )
        official_parity = "UNVERIFIED"
        try:
            _strict_metric_check(df, result)
            if scorer_path is not None:
                _official_metric_check(
                    df,
                    result,
                    scorer=scorer_path,
                    frames=resolve_path(args.frames, Path(args.frames)),
                )
                official_parity = "checked_against_provided_scorer"
            else:
                log.warning(
                    "strict-metrics ran local parity only; pass --scorer for an "
                    "official scorer parity check (leaderboard objective remains UNVERIFIED)"
                )
        except Exception as exc:  # noqa: BLE001
            message = f"{type(exc).__name__}: {exc}"
            log.error("strict metric check failed: %s", message)
            try:
                record_validation_result(
                    result.run_dir,
                    strict_metrics_requested=True,
                    passed=False,
                    error=message,
                    scorer=str(scorer_path) if scorer_path is not None else None,
                    official_parity=official_parity,
                )
            except Exception:  # noqa: BLE001 - never mask the scoring failure
                log.exception("could not record the strict-metric failure")
            return EXIT_RUNTIME
        record_validation_result(
            result.run_dir,
            strict_metrics_requested=True,
            passed=True,
            scorer=str(scorer_path) if scorer_path is not None else None,
            official_parity=official_parity,
        )

    metrics = result.outer_metrics or {}
    log.info(
        "outer estimate: micro-F1=%.4f macro-F1=%.4f macro-F1(defined)=%.4f",
        metrics.get("micro_f1", float("nan")),
        metrics.get("macro_f1", float("nan")),
        metrics.get("macro_f1_defined", float("nan")),
    )
    log.info("artifacts: %s", result.run_dir)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
