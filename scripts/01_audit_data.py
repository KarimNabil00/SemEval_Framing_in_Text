"""Audit the released corpus before training: shapes, labels, offsets, leakage.

Usage:
    python scripts/01_audit_data.py --data-root "D:/NLP project/data-fourth-batch-russian-2026_11_1"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: E402,F401

from st1.constants import LABELS  # noqa: E402
from st1.data.build import build_split, dataset_stats, resolve_sources  # noqa: E402
from st1.data.validate import validate_offsets  # noqa: E402
from st1.utils.config import load_config, resolve_data_root  # noqa: E402
from st1.utils.logging import get_logger  # noqa: E402

log = get_logger("st1.audit")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None, help="Release root that contains the numbered folders")
    parser.add_argument("--lang", default="EN")
    parser.add_argument("--out", default=None, help="Optional JSON report path")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["train", "dev"],
        help="Splits to audit; use 'train' when no dev release is mounted",
    )
    args = parser.parse_args()

    cfg = load_config(None)
    data_root = resolve_data_root(cfg, args.data_root)
    log.info("data root: %s", data_root)

    specs = resolve_sources(data_root, args.lang, sources=tuple(args.sources))
    report: dict[str, dict] = {}

    for name, spec in specs.items():
        frame = build_split(spec)
        stats = dataset_stats(frame)
        stats["offset_check"] = validate_offsets(frame, spec.root / "raw-documents")
        report[name] = stats

        log.info("=== %s (%s) ===", name, spec.root)
        if stats["labeled_paragraphs"]:
            log.info(
                "%d rows | %d docs | %d paragraphs | %.1f%% frameless",
                stats["rows"],
                stats["documents"],
                stats["paragraphs"],
                100 * stats["frameless_rate"],
            )
        else:
            log.info(
                "%d rows | %d docs | %d paragraphs (unlabelled input)",
                stats["rows"],
                stats["documents"],
                stats["paragraphs"],
            )
        log.info(
            "paragraphs/doc: mean %.1f, median %.1f, max %d",
            stats["paragraphs_per_document"]["mean"],
            stats["paragraphs_per_document"]["median"],
            stats["paragraphs_per_document"]["max"],
        )
        log.info(
            "offset mismatches: %d / %d",
            stats["offset_check"]["mismatches"],
            stats["offset_check"]["checked"],
        )
        for example in stats["offset_check"]["examples"][:3]:
            log.warning("  offset: %s", example)

    if "train" in report:
        train_counts = report["train"]["label_counts"]
        log.info("=== label distribution (train) ===")
        for label in LABELS:
            count = train_counts[label]
            share = 100 * count / max(report["train"]["paragraphs"], 1)
            log.info("  %-48s %4d  %5.1f%%", label, count, share)
        log.info("  %-48s %4d  %5.1f%%", "None", report["train"]["frameless_paragraphs"],
                 100 * report["train"]["frameless_rate"])

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        log.info("report written to %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
