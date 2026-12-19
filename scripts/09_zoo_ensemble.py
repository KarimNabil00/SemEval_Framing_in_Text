"""Model Zoo + Ensemble experiment for SemEval-2027 Task 9 Subtask 1.

Usage:
    python scripts/09_zoo_ensemble.py --dry-run
    python scripts/09_zoo_ensemble.py --candidate e2_xlmr_para --candidate e3_xlmr_title
    python scripts/09_zoo_ensemble.py --experiment configs/experiment/model_zoo_ensemble.yaml
    python scripts/09_zoo_ensemble.py --run runs/zoo/<run_id> --resume
    python scripts/09_zoo_ensemble.py --profile cpu --candidate e2_xlmr_para --dry-run
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: E402,F401

from st1.data.build import load_dataset  # noqa: E402
from st1.redact import redact_secrets  # noqa: E402
from st1.train.artifacts import ArtifactMismatchError, load_json  # noqa: E402
from st1.train.nested import NestedAuditError  # noqa: E402
from st1.utils.config import load_config, resolve_path  # noqa: E402
from st1.utils.logging import get_logger  # noqa: E402
from st1.zoo.artifacts import create_unique_run_dir  # noqa: E402
from st1.zoo.config import (  # noqa: E402
    DEFAULT_EXPERIMENT_CONFIG,
    detect_runtime,
    load_experiment_config,
)
from st1.zoo.paths import ensure_writable_output, validate_run_tag  # noqa: E402
from st1.zoo.protocol import run_zoo_ensemble  # noqa: E402

log = get_logger("st1.zoo.cli")

EXIT_OK = 0
EXIT_AUDIT = 2
EXIT_CONFIG = 3
EXIT_RUNTIME = 4
EXIT_ARTIFACT = 5


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        default=DEFAULT_EXPERIMENT_CONFIG,
        help="Experiment config path or config name under configs/experiment/",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        default=None,
        help="Candidate id to include; repeat to restrict the pre-declared set",
    )
    parser.add_argument("--data", default=None, help="Path to the processed training parquet")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--lang", default="EN")
    parser.add_argument("--run", default=None, help="Explicit run directory")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--profile",
        default=None,
        help="Force a resource profile name from the experiment config (e.g. cpu, t4_16gb)",
    )
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--allow-audit-violations", action="store_true")
    parser.add_argument("--tag", default=None, help="Run-directory tag")
    parser.add_argument(
        "--runs-root",
        default=None,
        help="Root directory for new run directories (default: <paths.runs>/zoo)",
    )
    parser.add_argument(
        "--list-config",
        action="store_true",
        help="Print the resolved experiment configuration/fingerprint and exit",
    )
    return parser


def _resolve_data_path(cfg: dict, args) -> Path:
    processed = resolve_path(
        cfg.get("paths", {}).get("processed"), Path("data/processed")
    )
    if args.data:
        return Path(args.data)
    return processed / f"{args.lang.lower()}_st1_train.parquet"


def _latest_resumable_run(root: Path, config_fingerprint: str, tag: str | None) -> Path | None:
    if not root.is_dir():
        return None
    hits = []
    for candidate in root.iterdir():
        if not candidate.is_dir() or not (candidate / "state.json").is_file():
            continue
        if tag and tag not in candidate.name:
            continue
        config_path = candidate / "experiment_config.json"
        if not config_path.is_file():
            continue
        try:
            payload = load_json(config_path)
        except Exception:  # noqa: BLE001
            continue
        if payload.get("config_fingerprint") == config_fingerprint:
            hits.append(candidate)
    if not hits:
        return None
    return max(hits, key=lambda path: (path.stat().st_mtime, path.name))


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    runtime = detect_runtime()
    try:
        experiment = load_experiment_config(
            args.experiment,
            runtime=runtime,
            profile_override=args.profile,
            candidate_subset=args.candidate,
        )
    except (FileNotFoundError, ValueError, TypeError) as exc:
        log.error("configuration error: %s", redact_secrets(exc))
        return EXIT_CONFIG

    if args.list_config:
        import json

        print(json.dumps(experiment.config_payload, indent=2, sort_keys=True))
        return EXIT_OK

    run_cfg = load_config(None)
    data_path = _resolve_data_path(run_cfg, args)
    if not data_path.exists():
        log.error(
            "missing %s; build the processed dataset (scripts/02_build_dataset.py) first",
            data_path,
        )
        return EXIT_CONFIG
    try:
        df = load_dataset(data_path)
    except Exception as exc:  # noqa: BLE001
        log.error("could not load dataset: %s", redact_secrets(exc))
        return EXIT_CONFIG

    try:
        run_tag = validate_run_tag(args.tag)
    except ValueError as exc:
        log.error("configuration error: %s", exc)
        return EXIT_CONFIG

    try:
        runs_base_raw = (
            Path(args.runs_root)
            if args.runs_root
            else resolve_path(run_cfg.get("paths", {}).get("runs"), Path("runs")) / "zoo"
        )
        runs_base = ensure_writable_output(runs_base_raw, label="runs root")
        if args.run:
            run_dir = ensure_writable_output(args.run, label="run directory")
            if args.resume:
                if not run_dir.exists():
                    log.error("run directory does not exist: %s", run_dir)
                    return EXIT_CONFIG
            elif run_dir.exists() and any(run_dir.iterdir()):
                log.error(
                    "run directory already exists: %s; pass --resume or choose a new --run",
                    run_dir,
                )
                return EXIT_CONFIG
        elif args.resume:
            candidate_run = _latest_resumable_run(
                runs_base, experiment.config_fingerprint, run_tag
            )
            if candidate_run is None:
                log.error(
                    "no resumable run directory with matching configuration fingerprint "
                    "under %s",
                    runs_base,
                )
                return EXIT_CONFIG
            run_dir = ensure_writable_output(candidate_run, label="resume run directory")
            log.info("resuming latest matching run: %s", run_dir)
        else:
            try:
                run_dir = create_unique_run_dir(
                    runs_base,
                    run_id=(
                        f"zoo-{run_tag}"
                        if run_tag
                        else None
                    ),
                )
            except (OSError, ValueError) as exc:
                log.error("could not create run directory: %s", exc)
                return EXIT_CONFIG
    except ValueError as exc:
        log.error("configuration error: %s", exc)
        return EXIT_CONFIG

    log.info("experiment config: %s", experiment.config_path)
    log.info("config fingerprint: %s", experiment.config_fingerprint)
    log.info("resource profile: %s", experiment.resource_profile.name)
    log.info("candidates: %s", ", ".join(c.name for c in experiment.candidates))
    log.info("run dir: %s", run_dir)
    log.info(
        "protocol: %d outer x %d inner folds, seed(s)=%s",
        experiment.nested_settings.outer_folds,
        experiment.nested_settings.inner_folds,
        list(experiment.nested_settings.seeds),
    )

    try:
        result = run_zoo_ensemble(
            df,
            experiment,
            run_dir=run_dir,
            resume=args.resume,
            dry_run=args.dry_run,
            data_path=str(data_path),
            allow_audit_violations=args.allow_audit_violations,
            seed_index=args.seed_index,
        )
    except NestedAuditError as exc:
        log.error(
            "cluster audit blocked the run: %d documents, %d clusters, %d violation(s)",
            exc.audit.n_documents,
            exc.audit.n_clusters,
            len(exc.audit.violations),
        )
        for violation in exc.audit.violations:
            log.error("  - %s", violation)
        return EXIT_AUDIT
    except ArtifactMismatchError as exc:
        log.error("artifact/resume mismatch: %s", redact_secrets(exc))
        return EXIT_ARTIFACT
    except (ValueError, FileNotFoundError) as exc:
        log.error("configuration or data error: %s", redact_secrets(exc))
        return EXIT_CONFIG
    except Exception as exc:  # noqa: BLE001
        log.error("zoo ensemble failed: %s", redact_secrets(exc))
        traceback.print_exc()
        return EXIT_RUNTIME

    if args.dry_run:
        log.info("dry run complete: %s", result.manifest_path)
        return EXIT_OK

    headline = result.summary.get("headline_metrics", {})
    log.info(
        "status: %s | ensemble outer micro-F1=%.4f macro-F1=%.4f",
        result.summary.get("status"),
        float(headline.get("ensemble_micro_f1", float("nan"))),
        float(headline.get("ensemble_macro_f1", float("nan"))),
    )
    log.info("artifacts: %s", result.run_dir)
    log.info("report: %s", result.report_path)
    log.info("manifest: %s", result.manifest_path)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
