from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from baseline.clean_contact.config import load_config  # noqa: E402
from .evaluate import run_evaluate
from .train import run_train

TIME_LIMIT_EXIT_CODE = 75


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def main(argv: list[str] | None = None) -> None:
    _setup_logging()
    parser = argparse.ArgumentParser(description="Fair GraphEC (ESM-3 + 3D Graph) baseline CLI for CaTree.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train GraphEC Stage 1 (GraphEC-AS) + Stage 2 (GraphEC)")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--profile", default=None)
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument("--resume", nargs="?", const="last", default=None)
    p_train.add_argument("--dry-run", action="store_true")

    p_eval = sub.add_parser("evaluate", help="Evaluate GraphEC on test/ext2025/ext2026")
    p_eval.add_argument("--config", required=True)
    p_eval.add_argument("--profile", default=None)
    p_eval.add_argument("--checkpoint", default=None)
    p_eval.add_argument("--benchmarks", nargs="+", default=["test", "ext2025", "ext2026"])
    p_eval.add_argument("--device", default=None)
    p_eval.add_argument("--output-dir", default=None)
    p_eval.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    cfg = load_config(args.config, profile=args.profile)

    if args.command == "train":
        result = run_train(
            cfg,
            dry_run=args.dry_run,
            epochs_override=args.epochs,
            resume_checkpoint=args.resume,
        )
        if str(result.get("status", "")) == "time_limit_reached":
            sys.exit(TIME_LIMIT_EXIT_CODE)
    elif args.command == "evaluate":
        run_evaluate(
            cfg,
            checkpoint=args.checkpoint,
            benchmarks=args.benchmarks,
            device_override=args.device,
            output_dir=args.output_dir,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
