"""Train one experiment: grouped CV, threshold tuning, optional full-data fit.

Usage:
    python scripts/03_train.py --exp e1_tfidf
    python scripts/03_train.py --exp e4_xlmr_ctx --folds 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: E402,F401

from st1.data.build import load_dataset  # noqa: E402
from st1.train.loop import run_cv, train_full  # noqa: E402
from st1.utils.config import (  # noqa: E402
    load_config,
    new_run_dir,
    resolve_data_root,
    resolve_path,
)
from st1.utils.logging import get_logger  # noqa: E402
from st1.utils.seed import set_seed  # noqa: E402

log = get_logger("st1.train")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True, help="Config name in configs/exp, e.g. e1_tfidf")
    parser.add_argument("--data", default=None, help="Path to the train parquet")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--lang", default="EN")
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-full", action="store_true", help="Skip the final full-data fit")
    parser.add_argument("--tag", default=None, help="Override the run directory suffix")
    args = parser.parse_args()

    cfg = load_config(args.exp)
    overrides = {}
    if args.folds is not None:
        overrides.setdefault("train", {})["num_folds"] = args.folds
    if args.seed is not None:
        overrides["seed"] = args.seed
    if overrides:
        cfg = load_config(args.exp, overrides=overrides)

    set_seed(int(cfg.get("seed", 42)))

    data_root = resolve_data_root(cfg, args.data_root)
    processed = resolve_path(cfg.get("paths", {}).get("processed"), Path("data/processed"))
    data_path = Path(args.data) if args.data else processed / f"{args.lang.lower()}_st1_train.parquet"
    if not data_path.exists():
        raise SystemExit(
            f"Missing {data_path}. Run scripts/02_build_dataset.py first "
            f"(data root: {data_root})."
        )

    log.info("experiment: %s", args.exp)
    log.info("data:       %s", data_path)
    train_df = load_dataset(data_path)

    run_dir = new_run_dir(cfg, tag=args.tag or args.exp)
    log.info("run dir:    %s", run_dir)

    result = run_cv(train_df, cfg, run_dir=run_dir)
    (run_dir / "thresholds.json").write_text(
        json.dumps({"thresholds": result["thresholds"]["thresholds"], "tuned_on": "oof"}, indent=2),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    if not args.no_full:
        log.info("fitting on all labelled rows for inference")
        artifact = train_full(train_df, cfg, run_dir=run_dir)
        log.info("saved model: %s", artifact)

    log.info("done: micro-F1=%.4f macro-F1=%.4f",
             result["oof_tuned"]["micro_f1"], result["oof_tuned"]["macro_f1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
