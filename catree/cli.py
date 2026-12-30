from __future__ import annotations

import argparse
import logging
import os
import sys
import time

from .config import list_config_profiles, load_config
from .run_artifacts import (
    apply_training_artifact_routing,
    detect_tee_log_path,
    finalize_training_run_artifacts,
)
from .utils import setup_logging

TIME_LIMIT_EXIT_CODE = 75


def load_runtime_config(args: argparse.Namespace, fallback_name: str) -> dict:
    config = load_config(args.config, profile=getattr(args, "profile", None))
    tee_log_path = None
    if fallback_name == "train":
        tee_log_path = detect_tee_log_path((config.get("runtime_outputs", {}) or {}).get("log_dir"))
        if tee_log_path is not None:
            apply_training_artifact_routing(config, tee_log_path)
    run_name = (
        (config.get("run", {}) or {}).get("name")
        or config.get("_profile")
        or config.get("mode")
        or fallback_name
    )
    internal_log_dir = None if tee_log_path is not None else (config.get("runtime_outputs", {}) or {}).get("log_dir")
    log_path = setup_logging(internal_log_dir, str(run_name))
    config.setdefault("run", {})["internal_log_path"] = str(log_path or "")
    logging.info(
        "Command initialized | command=%s config=%s profile=%s log=%s tee_log=%s artifact_tag=%s artifact_dir=%s",
        fallback_name,
        args.config,
        config.get("_profile", ""),
        log_path or "",
        tee_log_path or "",
        (config.get("run", {}) or {}).get("artifact_tag", ""),
        (config.get("run", {}) or {}).get("artifact_dir", ""),
    )
    return config


def cmd_train(args: argparse.Namespace) -> None:
    from .training.train import run_train

    config = load_runtime_config(args, "train")
    if os.environ.get("RANK", "0") == "0":
        logging.info(
            "Train runtime | pid=%s rank=%s dataset=%s dry_run=%s resume=%s init_checkpoint=%s",
            os.getpid(),
            os.environ.get("RANK", "0"),
            args.dataset,
            args.dry_run,
            args.resume,
            args.init_checkpoint,
        )
    try:
        result = run_train(
            config,
            dry_run=args.dry_run,
            limit=args.limit,
            epochs_override=args.epochs,
            device_override=args.device,
            repair_labels=args.repair_labels,
            distributed=args.distributed,
            resume_checkpoint=args.resume,
            init_checkpoint=args.init_checkpoint,
        )
    except Exception:
        if os.environ.get("RANK", "0") == "0":
            logging.exception("Train command failed | config=%s", args.config)
            sys.stdout.flush()
            sys.stderr.flush()
            time.sleep(0.25)
            finalize_training_run_artifacts(
                config,
                None,
                status="failed",
                error="See the tagged tee/internal logs for the exception traceback.",
            )
        raise
    if os.environ.get("RANK", "0") == "0":
        print(result)
        sys.stdout.flush()
        sys.stderr.flush()
        time.sleep(0.25)
        artifacts = finalize_training_run_artifacts(
            config,
            result,
            status=str(result.get("status", "completed")),
        )
        if artifacts:
            logging.info("Tagged training artifacts finalized: %s", artifacts)
    if str(result.get("status", "")) == "time_limit_reached":
        sys.exit(TIME_LIMIT_EXIT_CODE)


def cmd_evaluate(args: argparse.Namespace) -> None:
    from .training.evaluate import run_evaluate, run_evaluate_all

    if getattr(args, "all_profiles", False):
        profiles = list_config_profiles(args.config)
        if not profiles:
            raise ValueError(f"No profiles defined in {args.config}")
        setup_logging(None, "evaluate_all", timestamped=False)
        run_evaluate_all(
            args.config,
            profiles,
            checkpoint=args.checkpoint,
            dry_run=args.dry_run,
            output_dir=args.output_dir,
        )
        return
    config = load_runtime_config(args, "evaluate")
    run_evaluate(
        config,
        checkpoint=args.checkpoint,
        dry_run=args.dry_run,
        output_dir=args.output_dir,
    )


def cmd_summarize_seeds(args: argparse.Namespace) -> None:
    from .training.evaluate import summarize_seed_evaluations

    summary = summarize_seed_evaluations(
        args.output_root,
        seeds=args.seeds,
        benchmarks=args.benchmarks,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    print(summary["markdown"], end="")
    print(f"Saved JSON: {summary['output_json']}")
    print(f"Saved Markdown: {summary['output_md']}")


def cmd_build_graphs(args: argparse.Namespace) -> None:
    from .dataloader.prepare_graphs import prepare_graphs_without_completion

    config = load_runtime_config(args, "build_graphs")
    summary = prepare_graphs_without_completion(
        config,
        dataset=args.dataset,
        limit=args.limit,
        workers=args.workers,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
    print(summary)


def cmd_predict(args: argparse.Namespace) -> None:
    from .inference import run_predict

    setup_logging(None, "predict", timestamped=False)
    result = run_predict(
        checkpoints=args.checkpoint,
        fasta=args.fasta,
        sequence=args.sequence,
        protein_id=args.protein_id,
        pdb=args.pdb,
        pdb_dir=args.pdb_dir,
        thresholds_paths=args.thresholds,
        embeddings_pt=args.embeddings_pt,
        esm3_model=args.esm3_model,
        esm3_weights=args.esm3_weights,
        device=args.device,
        cutoff=args.cutoff,
        min_coverage=args.min_coverage,
        top_k=args.top_k,
        output_json=args.output,
        output_tsv=args.output_tsv,
    )
    print(f"CaTree Prediction Summary (n={result['num_proteins']}, HVR={result['hierarchy_violation_rate']:.4%})")
    for rec in result["predictions"]:
        ec4_str = ";".join(f"{x['ec']}({x['probability']:.3f})" for x in rec["predicted"]["ec4"]) or "<none>"
        ec3_str = ";".join(x["ec"] for x in rec["predicted"]["ec3"]) or "<none>"
        margin_str = "NA" if rec["ec4_sibling_logit_margin"] is None else f"{rec['ec4_sibling_logit_margin']:.2f}"
        print(
            f"  {rec['protein_id']} | len={rec['sequence_length']} cov={rec['structure_coverage']:.2%} "
            f"| EC3={ec3_str} | EC4={ec4_str} | Delta_z_sib={margin_str}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="catree")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train")
    p.add_argument("--config", default="configs/train.yaml")
    p.add_argument("--profile")
    p.add_argument(
        "--dataset",
        choices=("train",),
        default="train",
        help="Training dataset key (uses the configured 'train' dataset).",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--device")
    p.add_argument("--repair-labels", action="store_true")
    p.add_argument("--distributed", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument(
        "--resume",
        nargs="?",
        const="last",
        default=None,
        help="Resume from a checkpoint path; with no value, resumes from storage.checkpoint_dir/last.pt.",
    )
    p.add_argument(
        "--init-checkpoint",
        help="Load model weights from this checkpoint and start a fresh training history at epoch 1.",
    )
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate")
    p.add_argument("--config", default="configs/evaluate.yaml")
    p.add_argument("--profile")
    p.add_argument("--all-profiles", action="store_true", help="Evaluate all profiles defined in the evaluate config in a single pass.")
    p.add_argument("--checkpoint")
    p.add_argument("--output-dir", help="Optional override directory for writing evaluation JSON outputs.")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("summarize-seeds")
    p.add_argument(
        "--output-root",
        default="outputs/catree/full",
        help="Root directory containing per-seed subdirectories (e.g. seed41/metrics, seed42/metrics, seed43/metrics).",
    )
    p.add_argument("--seeds", nargs="+", default=["seed41", "seed42", "seed43"])
    p.add_argument("--benchmarks", nargs="+", default=["test", "ext2025", "ext2026"])
    p.add_argument("--output-json")
    p.add_argument("--output-md")
    p.set_defaults(func=cmd_summarize_seeds)

    p = sub.add_parser("build-graphs")
    p.add_argument("--config", default="configs/train.yaml")
    p.add_argument("--profile")
    p.add_argument("--dataset", default="train")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_build_graphs)

    p = sub.add_parser(
        "predict",
        help="End-to-end EC1-EC4 prediction from raw FASTA sequence(s) and PDB/mmCIF 3D structure(s).",
    )
    p.add_argument("--fasta", help="Path to input FASTA file (single or multi-sequence).")
    p.add_argument("--sequence", help="Raw amino acid sequence string (alternative to --fasta).")
    p.add_argument("--protein-id", default="query", help="Protein identifier when using --sequence.")
    p.add_argument("--pdb", help="Path to PDB or mmCIF structure file (for single-protein prediction).")
    p.add_argument("--pdb-dir", help="Directory containing <id>.pdb / <id>.cif / AF-<id>-F1-model_v*.cif files.")
    p.add_argument(
        "--checkpoint",
        nargs="+",
        required=True,
        help="One or more trained CaTree checkpoint files (e.g. Seed 41-43 best.pt for ensembling).",
    )
    p.add_argument(
        "--thresholds",
        nargs="+",
        help="Optional calibrated threshold JSON file(s) matching --checkpoint (otherwise read from checkpoint).",
    )
    p.add_argument(
        "--embeddings-pt",
        help="Optional precomputed [L, 1536] residue embedding .pt file (or directory of <id>.pt) to skip ESM-3.",
    )
    p.add_argument(
        "--esm3-model",
        default="esm3_sm_open_v1",
        help="ESM-3 open-weights identifier (default: esm3_sm_open_v1, 1.4B, sequence track only).",
    )
    p.add_argument(
        "--esm3-weights",
        help="Optional local path to esm3_sm_open_v1.pth for offline inference.",
    )
    p.add_argument("--device", default="auto", help="Execution device: auto, cuda, or cpu.")
    p.add_argument("--cutoff", type=float, default=10.0, help="C-alpha 3D contact graph cutoff radius in Angstroms.")
    p.add_argument("--min-coverage", type=float, default=0.8, help="Minimum structure-to-sequence coverage.")
    p.add_argument("--top-k", type=int, default=5, help="Number of top EC4 candidates to report per protein.")
    p.add_argument("--output", "--output-json", dest="output", help="Optional path to write structured JSON predictions.")
    p.add_argument("--output-tsv", help="Optional path to write tabular TSV predictions.")
    p.set_defaults(func=cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
