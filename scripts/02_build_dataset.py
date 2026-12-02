"""Build the canonical parquet tables consumed by every model.

Usage:
    python scripts/02_build_dataset.py --data-root "D:/NLP project/data-fourth-batch-russian-2026_11_1"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: E402,F401

from st1.data.build import build_dataset  # noqa: E402
from st1.utils.config import load_config, resolve_data_root, resolve_path  # noqa: E402
from st1.utils.logging import get_logger  # noqa: E402

log = get_logger("st1.build")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--lang", default="EN")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--sources", nargs="+", default=["train", "dev"])
    args = parser.parse_args()

    cfg = load_config(None)
    data_root = resolve_data_root(cfg, args.data_root)
    out_dir = resolve_path(
        args.out_dir or cfg.get("paths", {}).get("processed"), Path("data/processed")
    )
    log.info("data root: %s", data_root)
    log.info("output:    %s", out_dir)

    built = build_dataset(
        data_root, lang=args.lang, out_dir=out_dir, sources=tuple(args.sources)
    )
    for name, frame in built.items():
        log.info("%s: %d rows, %d docs", name, len(frame), frame["doc_id"].nunique())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
