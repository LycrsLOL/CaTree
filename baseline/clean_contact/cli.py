from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from .config import load_config


def _setup_logging(log_dir: str | None, run_name: str, *, enabled_file: bool = True) -> Path | None:
    rank = int(os.environ.get("RANK", "0"))
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    log_path: Path | None = None
    if enabled_file and log_dir and rank == 0:
        out_dir = Path(log_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = out_dir / f"{run_name}_{stamp}.log"
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    return log_path


def cmd_prepare_features(args: argparse.Namespace) -> None:
    from .train import prepare_all_features

    config = load_config(args.config, profile=args.profile)
    _setup_logging(None, "prepare_features", enabled_file=False)
    prepare_all_features(
        config,
        device_override=args.device,
        distributed_override=args.distributed,
    )


def cmd_train(args: argparse.Namespace) -> None:
    from .train import run_train

    config = load_config(args.config, profile=args.profile)
    run_name = str((config.get("run") or {}).get("name") or "clean_contact")
    log_dir = None if args.dry_run else (config.get("runtime_outputs") or {}).get("log_dir")
    _setup_logging(log_dir, run_name, enabled_file=not args.dry_run)
    run_train(
        config,
        dry_run=args.dry_run,
        prepare_only=args.prepare_only,
        epochs_override=args.epochs,
        device_override=args.device,
        distributed_override=args.distributed,
        resume=args.resume,
    )


def cmd_evaluate(args: argparse.Namespace) -> None:
    from .evaluate import run_evaluate

    config = load_config(args.config, profile=args.profile)
    run_name = str((config.get("run") or {}).get("name") or "clean_contact")
    log_dir = None if args.dry_run else (config.get("runtime_outputs") or {}).get("log_dir")
    _setup_logging(log_dir, f"eval_{run_name}", enabled_file=not args.dry_run)
    run_evaluate(
        config,
        checkpoint=args.checkpoint,
        benchmarks=args.benchmarks,
        device_override=args.device,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
    )


def cmd_summarize_seeds(args: argparse.Namespace) -> None:
    from .evaluate import summarize_clean_contact_seeds

    _setup_logging(None, "summarize_seeds", enabled_file=False)
    res = summarize_clean_contact_seeds(
        args.output_root,
        seeds=args.seeds,
        benchmarks=args.benchmarks,
    )
    print(res["native"]["markdown"], end="")
    print(f"Saved Native JSON: {res['native']['output_json']}")
    print(f"Saved Native Markdown: {res['native']['output_md']}")
    print(f"Saved Calibrated JSON: {res['calibrated']['output_json']}")
    print(f"Saved Calibrated Markdown: {res['calibrated']['output_md']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clean_contact", description="Fair JCIM CLEAN-Contact Baseline for CaTree")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-features", help="Pre-extract and cache frozen embeddings/contact features.")
    p_prep.add_argument("--config", required=True)
    p_prep.add_argument("--profile")
    p_prep.add_argument("--device")
    p_prep.add_argument("--distributed", action=argparse.BooleanOptionalAction, default=None)
    p_prep.set_defaults(func=cmd_prepare_features)

    p_tr = sub.add_parser("train", help="Train CLEAN-Contact on a CaTree seed split.")
    p_tr.add_argument("--config", required=True)
    p_tr.add_argument("--profile")
    p_tr.add_argument("--epochs", type=int)
    p_tr.add_argument("--device")
    p_tr.add_argument("--distributed", action=argparse.BooleanOptionalAction, default=None)
    p_tr.add_argument("--resume", action="store_true")
    p_tr.add_argument("--prepare-only", action="store_true")
    p_tr.add_argument("--dry-run", action="store_true")
    p_tr.set_defaults(func=cmd_train)

    p_ev = sub.add_parser("evaluate", help="Evaluate a trained CLEAN-Contact checkpoint on test, ext2025, ext2026.")
    p_ev.add_argument("--config", required=True)
    p_ev.add_argument("--profile")
    p_ev.add_argument("--checkpoint")
    p_ev.add_argument("--benchmarks", nargs="+", default=["test", "ext2025", "ext2026"])
    p_ev.add_argument("--output-dir")
    p_ev.add_argument("--device")
    p_ev.add_argument("--dry-run", action="store_true")
    p_ev.set_defaults(func=cmd_evaluate)

    p_sum = sub.add_parser("summarize-seeds", help="Aggregate 3-seed mean +/- std summaries.")
    p_sum.add_argument("--output-root", required=True)
    p_sum.add_argument("--seeds", nargs="+", default=["seed41", "seed42", "seed43"])
    p_sum.add_argument("--benchmarks", nargs="+", default=["test", "ext2025", "ext2026"])
    p_sum.set_defaults(func=cmd_summarize_seeds)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
