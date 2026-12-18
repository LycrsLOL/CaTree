from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .config import ensure_output_dirs, validate_storage_paths
from .data import load_matched_datasets
from .decoding import (
    calibrate_global_micro_f1_thresholds,
    decode_clean_max_separation,
    decode_with_calibrated_thresholds,
)
from .features import load_concat_modalities
from .metrics import (
    compute_extended_jcim_metrics,
    compute_catree_micro_metrics,
    format_evaluation_result,
    summarize_seed_evaluations,
)
from .model import (
    FeatureStandardizer,
    build_clean_contact_model,
    compute_distances_np,
    project_features,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from catree.dataloader.ec_labels import LEVELS  # noqa: E402


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_checkpoint_compatibility(
    config: dict[str, Any],
    checkpoint_payload: dict[str, Any],
    label_maps: dict[str, dict[str, int]],
) -> None:
    """Exact CaTree cross-seed leakage guard: verify train CSV and label_maps match."""
    ckpt_cfg = checkpoint_payload.get("config")
    if isinstance(ckpt_cfg, dict):
        ckpt_csv = ((ckpt_cfg.get("datasets") or {}).get("train") or {}).get("csv")
        eval_csv = ((config.get("datasets") or {}).get("train") or {}).get("csv")
        if ckpt_csv and eval_csv:
            p_ckpt = Path(str(ckpt_csv))
            p_eval = Path(str(eval_csv))
            same = (
                p_ckpt.resolve() == p_eval.resolve()
                if (p_ckpt.exists() and p_eval.exists())
                else str(p_ckpt) == str(p_eval)
            )
            if not same:
                raise ValueError(
                    "Cross-seed checkpoint mismatch detected! "
                    f"Checkpoint trained on {ckpt_csv}, but evaluation config uses {eval_csv}."
                )
    ckpt_lmaps = checkpoint_payload.get("label_maps")
    if isinstance(ckpt_lmaps, dict):
        for lv in LEVELS:
            if lv in ckpt_lmaps and ckpt_lmaps[lv] != label_maps.get(lv):
                raise ValueError(
                    f"Checkpoint label_maps[{lv!r}] does not match evaluation label_maps[{lv!r}]."
                )


def _output_filename_for_dataset(dataset: str) -> str:
    if dataset == "test":
        return "evaluation_test_best.json"
    if dataset == "val":
        return "evaluation_val_best.json"
    return f"evaluation_{dataset}.json"


def _expected_count_for_dataset(dataset: str) -> int | None:
    return {"test": 2800, "val": 2800, "ext2025": 143, "ext2026": 295}.get(dataset)


def run_evaluate(
    config: dict[str, Any],
    *,
    checkpoint: str | None = None,
    benchmarks: Sequence[str] = ("test", "ext2025", "ext2026"),
    device_override: str | None = None,
    output_dir: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, dict[str, Any]]:
    """Evaluate a CLEAN-Contact checkpoint on test, ext2025, and ext2026 in one pass.

    Zero-leakage JCIM protocol:
      1. EC4 centroids and FeatureStandardizer are loaded strictly from the training checkpoint.
      2. For the CaTree-matched calibrated protocol, per-level scalar global Micro-F1 thresholds
         are calibrated strictly on the matching seed's validation split (val).
      3. Every benchmark is evaluated with BOTH:
         - Native CLEAN-Contact ``max_separation`` (saved in primary CaTree-compatible JSONs so
           ``catree.cli summarize-seeds`` aggregates directly), AND
         - CaTree-matched ``val_calibrated_global_micro_f1`` + ``val_calibrated_top_down``
           (embedded in ``decoding_comparison`` AND saved under ``metrics_calibrated/``).
      4. Full per-protein prediction arrays (.npz) are saved for downstream significance testing.
    """
    validate_storage_paths(config)
    storage_cfg = config.get("storage") or {}
    train_cfg = config.get("train") or {}
    metrics_cfg = config.get("metrics") or {}
    ckpt_path = Path(checkpoint or (Path(storage_cfg["checkpoint_dir"]) / "best.pt"))

    bundle = load_matched_datasets(config, include_external=True, verify_catree_artifacts=True)
    label_maps = bundle["label_maps"]
    parent_child_maps = bundle["parent_child_maps"]
    splits = bundle["splits"]

    bench_list = [str(b) for b in benchmarks]
    for b in bench_list:
        if b not in splits:
            raise KeyError(f"Unknown benchmark {b!r}. Available: {sorted(splits.keys())}")
        exp_n = _expected_count_for_dataset(b)
        if exp_n is not None and splits[b].num_samples != exp_n:
            raise RuntimeError(
                f"Benchmark {b!r} size mismatch: expected {exp_n}, found {splits[b].num_samples}"
            )

    if dry_run:
        results = {}
        for b in bench_list:
            sp = splits[b]
            results[b] = {
                "status": "dry_run",
                "dataset": b,
                "checkpoint": str(ckpt_path),
                "checkpoint_exists": ckpt_path.is_file(),
                "num_graphs": sp.num_samples,
                "num_classes": {lv: len(label_maps[lv]) for lv in LEVELS},
                "label_coverage": sp.label_coverage,
                "split_path_sha256": sp.split_path_sha256,
            }
        logging.info("[CLEAN-Contact] EVAL DRY RUN PASSED:\n%s", json.dumps(results, indent=2, ensure_ascii=False))
        return results

    ensure_output_dirs(config)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device(str(device_override or train_cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")))
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    _validate_checkpoint_compatibility(config, ckpt, label_maps)

    ckpt_cfg = ckpt.get("config") if isinstance(ckpt.get("config"), dict) else config
    model_cfg = ckpt_cfg.get("model") or config.get("model") or {}
    seq_dim = int(ckpt["seq_dim"])
    struct_dim = int(ckpt.get("struct_dim", 2048))
    out_dim = int(ckpt.get("out_dim", int(model_cfg.get("out_dim", 256))))
    ec_order = list(ckpt["ec_order"])
    ec4_map = label_maps["ec4"]
    centers = ckpt["ec_centers"].to(device=device, dtype=torch.float32)

    standardizer = FeatureStandardizer.from_state_dict(ckpt["standardizer_state_dict"])
    model = build_clean_contact_model(model_cfg, seq_dim=seq_dim, struct_dim=struct_dim).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    top_k_maxsep = int(metrics_cfg.get("maxsep_top_k", 10))
    thr_steps = int(metrics_cfg.get("threshold_steps", 181))
    thr_min = float(metrics_cfg.get("threshold_min", 0.05))
    thr_max = float(metrics_cfg.get("threshold_max", 0.95))
    seed = int(train_cfg.get("seed", 42))
    ckpt_sha = _sha256_file(ckpt_path)

    # Step 1: Run inference on validation split ONCE to calibrate CaTree-matched global_micro_f1 thresholds
    val_sp = splits["val"]
    x_val_raw, _, _ = load_concat_modalities(
        sequences=val_sp.sequences,
        graph_paths=val_sp.graph_paths,
        config=ckpt_cfg,
        device=device,
    )
    x_val_std = torch.from_numpy(standardizer.transform(x_val_raw)).to(device=device, dtype=torch.float32)
    val_proj = project_features(model, x_val_std, out_dim=out_dim)
    val_dists = compute_distances_np(val_proj, centers)
    _, val_scores = decode_clean_max_separation(val_dists, ec_order, ec4_map, label_maps, top_k=top_k_maxsep)
    val_thresholds = calibrate_global_micro_f1_thresholds(
        val_sp.targets,
        val_scores,
        steps=thr_steps,
        min_threshold=thr_min,
        max_threshold=thr_max,
    )
    logging.info(
        "[CLEAN-Contact] Calibrated validation global_micro_f1 thresholds (n=%d): %s",
        val_sp.num_samples,
        {lv: round(val_thresholds[lv], 4) for lv in LEVELS},
    )

    metrics_dir = Path(output_dir) if output_dir is not None else Path(storage_cfg["metrics_dir"])
    metrics_cal_dir = metrics_dir.parent / "metrics_calibrated"
    preds_dir = Path(storage_cfg["predictions_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_cal_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    for b in bench_list:
        sp = splits[b]
        if b == "val":
            dists = val_dists
        else:
            x_raw, _, _ = load_concat_modalities(
                sequences=sp.sequences,
                graph_paths=sp.graph_paths,
                config=ckpt_cfg,
                device=device,
            )
            x_std = torch.from_numpy(standardizer.transform(x_raw)).to(device=device, dtype=torch.float32)
            proj = project_features(model, x_std, out_dim=out_dim)
            dists = compute_distances_np(proj, centers)

        # Decoding 1: Native CLEAN-Contact maximum-separation (+ ancestor union -> 0% violation)
        preds_ms, scores = decode_clean_max_separation(
            dists, ec_order, ec4_map, label_maps, top_k=top_k_maxsep
        )
        # Decoding 2: CaTree-matched validation-calibrated global_micro_f1 thresholds
        preds_cal = decode_with_calibrated_thresholds(
            scores, val_thresholds, parent_child_maps, top_down=False
        )
        # Decoding 3: CaTree-matched validation-calibrated top-down hierarchical thresholds (0% violation)
        preds_td = decode_with_calibrated_thresholds(
            scores, val_thresholds, parent_child_maps, top_down=True
        )

        metric_prefix = b if b != "val" else "val"
        metrics_ms, micro_ms = compute_catree_micro_metrics(
            sp.targets, scores, preds_ms, parent_child_maps, metric_prefix=metric_prefix
        )
        metrics_cal, micro_cal = compute_catree_micro_metrics(
            sp.targets, scores, preds_cal, parent_child_maps, metric_prefix=metric_prefix, thresholds=val_thresholds
        )
        metrics_td, micro_td = compute_catree_micro_metrics(
            sp.targets, scores, preds_td, parent_child_maps, metric_prefix=metric_prefix, thresholds=val_thresholds
        )

        extended_ms = compute_extended_jcim_metrics(sp.targets, scores, preds_ms)
        extended_cal = compute_extended_jcim_metrics(sp.targets, scores, preds_cal)

        # Save per-protein prediction bundle (.npz) for paired significance tests (e.g., McNemar / bootstrap)
        np.savez_compressed(
            preds_dir / f"predictions_{b}.npz",
            identifiers=np.asarray(sp.identifiers, dtype=str),
            graph_paths=np.asarray(sp.graph_paths, dtype=str),
            distances_ec4=dists.astype(np.float32),
            **{f"prob_{lv}": scores[lv].astype(np.float32) for lv in LEVELS},
            **{f"pred_maxsep_{lv}": preds_ms[lv].astype(np.uint8) for lv in LEVELS},
            **{f"pred_calibrated_{lv}": preds_cal[lv].astype(np.uint8) for lv in LEVELS},
            **{f"pred_topdown_{lv}": preds_td[lv].astype(np.uint8) for lv in LEVELS},
            **{f"target_{lv}": sp.targets[lv].astype(np.uint8) for lv in LEVELS},
        )

        out_fname = _output_filename_for_dataset(b)
        out_path_ms = metrics_dir / out_fname
        out_path_cal = metrics_cal_dir / out_fname

        common_base = {
            "status": "completed",
            "model": "CLEAN-Contact",
            "seq_encoder": str(ckpt.get("seq_encoder", (ckpt_cfg.get("features") or {}).get("seq_encoder", "esm3"))),
            "feature_norm": standardizer.mode,
            "dataset": b,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "checkpoint_epoch": int(ckpt.get("epoch", 0)),
            "num_graphs": sp.num_samples,
            "num_classes": {lv: len(label_maps[lv]) for lv in LEVELS},
            "label_coverage": sp.label_coverage,
            "metric_prefix": metric_prefix,
            "split_path_sha256": sp.split_path_sha256,
        }

        payload_ms = {
            **common_base,
            "protocol": {
                "name": f"clean_contact_maxsep_{b}",
                "evaluation_standard": ["micro_precision", "micro_recall", "micro_f1"],
                "expected_num_graphs": _expected_count_for_dataset(b),
                "threshold_source": "native_max_separation",
                "threshold_mode": "max_separation",
                "hierarchy_postprocess": "ancestor_union_from_ec4",
                "model_selection_source": "validation",
                "test_used_for_model_selection": False,
                "seed": seed,
                "validation_split_path_sha256": val_sp.split_path_sha256,
            },
            "micro_summary": micro_ms,
            "metrics": metrics_ms,
            "extended_jcim_metrics": extended_ms,
            "decoding_comparison": {
                "max_separation": micro_ms,
                "val_calibrated_global_micro_f1": micro_cal,
                "val_calibrated_top_down": micro_td,
                "val_calibrated_thresholds": val_thresholds,
            },
            "output_path": str(out_path_ms),
        }
        out_path_ms.write_text(json.dumps(payload_ms, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

        payload_cal = {
            **common_base,
            "protocol": {
                "name": f"clean_contact_calibrated_{b}",
                "evaluation_standard": ["micro_precision", "micro_recall", "micro_f1"],
                "expected_num_graphs": _expected_count_for_dataset(b),
                "threshold_source": "validation" if b != "val" else "evaluation_dataset",
                "threshold_mode": "global_micro_f1",
                "hierarchy_postprocess": "none",
                "model_selection_source": "validation",
                "test_used_for_model_selection": False,
                "seed": seed,
                "threshold_calibration_sample_count": val_sp.num_samples,
                "validation_split_path_sha256": val_sp.split_path_sha256,
            },
            "micro_summary": micro_cal,
            "metrics": metrics_cal,
            "extended_jcim_metrics": extended_cal,
            "output_path": str(out_path_cal),
        }
        out_path_cal.write_text(json.dumps(payload_cal, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

        logging.info("[CLEAN-Contact | Native max_separation]\n%s", format_evaluation_result(payload_ms))
        logging.info("[CLEAN-Contact | CaTree-matched val_calibrated global_micro_f1]\n%s", format_evaluation_result(payload_cal))
        results[b] = payload_ms

    return results


def summarize_clean_contact_seeds(
    output_root: str | Path,
    *,
    seeds: Sequence[str] = ("seed41", "seed42", "seed43"),
    benchmarks: Sequence[str] = ("test", "ext2025", "ext2026"),
) -> dict[str, Any]:
    """Aggregate 3-seed mean +/- std for BOTH native max_separation and CaTree-matched calibrated protocols."""
    root = Path(output_root)
    native_summary = summarize_seed_evaluations(
        root,
        seeds=list(seeds),
        benchmarks=list(benchmarks),
        output_json=root / "seed_summary.json",
        output_md=root / "seed_summary.md",
    )

    # Also aggregate calibrated metrics_calibrated/ across seeds using the exact same CaTree logic
    cal_bench_summaries: dict[str, Any] = {}
    for benchmark in benchmarks:
        per_seed: dict[str, dict[str, dict[str, float]]] = {}
        for seed in seeds:
            cal_dir = root / str(seed) / "metrics_calibrated"
            cand = cal_dir / _output_filename_for_dataset(benchmark)
            if not cand.is_file():
                continue
            payload = json.loads(cand.read_text(encoding="utf-8"))
            from catree.training.evaluate import _extract_benchmark_metrics  # noqa: E402

            extracted = _extract_benchmark_metrics(payload)
            if extracted:
                per_seed[str(seed)] = extracted

        aggregate: dict[str, Any] = {}
        from catree.training.evaluate import _mean_std  # noqa: E402

        for group in (*LEVELS, "mean", "overall"):
            if not any(group in per_seed[s] for s in per_seed):
                continue
            aggregate[group] = {
                key: _mean_std([per_seed[s][group][key] for s in per_seed if group in per_seed[s]])
                for key in ("micro_precision", "micro_recall", "micro_f1")
            }
        if any("hierarchy" in per_seed[s] for s in per_seed):
            aggregate["hierarchy"] = {
                key: _mean_std([per_seed[s]["hierarchy"][key] for s in per_seed if "hierarchy" in per_seed[s]])
                for key in ("consistency", "violation_rate")
            }
        cal_bench_summaries[benchmark] = {"per_seed": per_seed, "aggregate": aggregate}

    from catree.training.evaluate import format_seed_summary_markdown  # noqa: E402

    cal_summary: dict[str, Any] = {
        "output_root": str(root),
        "decoding_protocol": "val_calibrated_global_micro_f1",
        "seeds": list(seeds),
        "benchmarks": cal_bench_summaries,
    }
    cal_md = format_seed_summary_markdown(cal_summary).replace(
        "# CaTree Multi-Seed Evaluation Summary",
        "# CLEAN-Contact Multi-Seed Evaluation Summary (CaTree-Matched Val-Calibrated Thresholds)",
    )
    (root / "seed_summary_calibrated.json").write_text(
        json.dumps(cal_summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    (root / "seed_summary_calibrated.md").write_text(cal_md, encoding="utf-8")

    # Relabel native markdown header cleanly while preserving exact CaTree table schema
    native_md_path = root / "seed_summary.md"
    if native_md_path.is_file():
        txt = native_md_path.read_text(encoding="utf-8").replace(
            "# CaTree Multi-Seed Evaluation Summary",
            "# CLEAN-Contact Multi-Seed Evaluation Summary (Native Maximum Separation)",
        )
        native_md_path.write_text(txt, encoding="utf-8")

    return {
        "native": native_summary,
        "calibrated": {
            "output_json": str(root / "seed_summary_calibrated.json"),
            "output_md": str(root / "seed_summary_calibrated.md"),
            "markdown": cal_md,
        },
    }
