"""
Phase 2 – Baseline Training Scripts.

Runs both baseline conditions in a single command:
  1. Standard (random sampling, no curriculum)
  2. Naive CL  (static easy-to-hard ordering with linear pacing)

This script delegates to train_pudf.py's `train()` function with the
appropriate strategy flag, so the experimental setup is identical.

Usage:
  cd /home/students/code/pudf_vision
  python phase2_pudf_train/train_baseline.py --config config.yaml
  python phase2_pudf_train/train_baseline.py --config config.yaml --only baseline
  python phase2_pudf_train/train_baseline.py --config config.yaml --only naive_cl
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_logger, load_config
from phase2_pudf_train.train_pudf import train


def main():
    parser = argparse.ArgumentParser(description="Run baseline training conditions")
    parser.add_argument("--config",     default="config.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs",     type=int, default=None)
    parser.add_argument(
        "--only",
        choices=["baseline", "naive_cl"],
        default=None,
        help="Run only one condition (default: run both)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["training"]["num_epochs"] = args.epochs

    base_dir   = Path(args.output_dir or cfg["output_dir"])
    conditions = (
        [args.only] if args.only else ["baseline", "naive_cl"]
    )

    for strategy in conditions:
        output_dir = base_dir / f"train_{strategy}"
        output_dir.mkdir(parents=True, exist_ok=True)

        log_file = str(output_dir / "train.log")
        logger   = get_logger(f"train_{strategy}", log_file=log_file)
        logger.info(f"\n{'#'*60}")
        logger.info(f"# Running condition: {strategy}")
        logger.info(f"{'#'*60}")

        best = train(cfg, strategy, output_dir, logger)
        logger.info(f"Finished {strategy}: best_val_acc={best:.2f}%")


if __name__ == "__main__":
    main()
