from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch

from ..config import ensure_dirs, load_config
from ..dataloader.ec_labels import LEVELS, parse_ec_list
from ..dataloader.label_repair import dataset_graph_dir, graph_path_for_row, read_csv_rows
from .train import (
    DistributedContext,
    _collect_validation_outputs,
    _compute_micro_validation_metrics,
    _compute_validation_metrics,
    _configure_cpu_threads,
    _existing_graph_index,
    _format_metric,
    _label_supports_from_csv,
    _load_label_maps,
    _make_loader,
    _make_loss,
    _make_model,
    _metric_config,
    _resolve_amp_dtype,
    _resolve_device,
    _supervised_ec_value,
    _thresholds_from_payload,
    load_or_create_splits,
)


FORMAL_TEST_PROTOCOL = "formal_test_v1"
_CALIBRATED_MODES = {"global", "global_micro_f1", "micro", "micro_f1", "auto", "per_class", "per_class_f1"}


def _external_graph_paths(config: dict, dataset: str) -> list[str]:
    rows = read_csv_rows(config["datasets"][dataset]["csv"])
    graph_dir = dataset_graph_dir(config, dataset)
    existing_names, existing_lower_map = _existing_graph_index(graph_dir)
    paths: list[str] = []
    seen: set[str] = set()
    for row in rows:
        graph_path = graph_path_for_row(
            config,
            dataset,
            row,
            existing_names=existing_names,
            existing_lower_map=existing_lower_map,
        )
        if graph_path is None:
            continue
        path_str = str(graph_path)
        if path_str in seen:
            continue
        if graph_path.name in existing_names:
            seen.add(path_str)
            paths.append(path_str)
    return paths


def _evaluation_paths(config: dict, dataset: str) -> list[str]:
    if dataset in {"train", "val", "test"}:
        return load_or_create_splits(config)[dataset]
    return _external_graph_paths(config, dataset)


def _dataset_label_coverage(
    config: dict,
    dataset: str,
    paths: list[str],
    label_maps: dict[str, dict[str, int]],
) -> dict[str, dict[str, int]]:
    """Audit ground-truth EC label coverage vs. the model's training label vocabulary."""
    source_dataset = "train" if dataset in {"train", "val", "test"} else dataset
    dataset_cfg = (config.get("datasets", {}) or {}).get(source_dataset) or {}
    csv_path = dataset_cfg.get("csv")
    if not csv_path or not Path(csv_path).exists():
        return {}
    graph_dir = dataset_graph_dir(config, source_dataset)
    existing_names, existing_lower_map = _existing_graph_index(graph_dir)
    wanted = set(paths)
    rows_by_path: dict[str, list[dict[str, str]]] = {}
    for row in read_csv_rows(csv_path):
        graph_path = graph_path_for_row(
            config,
            source_dataset,
            row,
            existing_names=existing_names,
            existing_lower_map=existing_lower_map,
        )
        if graph_path is not None and str(graph_path) in wanted:
            rows_by_path.setdefault(str(graph_path), []).append(row)

    coverage: dict[str, dict[str, int]] = {}
    for level in LEVELS:
        vocab = set(label_maps.get(level, {}).keys())
        annotated_rows = 0
        in_vocab_rows = 0
        oov_only_rows = 0
        all_classes: set[str] = set()
        for path in paths:
            level_labels: set[str] = set()
            for row in rows_by_path.get(path, []):
                for parsed in parse_ec_list(_supervised_ec_value(row)):
                    lbl = getattr(parsed, level)
                    if lbl is not None:
                        level_labels.add(lbl)
            if level_labels:
                annotated_rows += 1
                all_classes.update(level_labels)
                if level_labels & vocab:
                    in_vocab_rows += 1
                else:
                    oov_only_rows += 1
        in_vocab_classes = len(all_classes & vocab)
        coverage[level] = {
            "total_rows": len(paths),
            "annotated_rows": annotated_rows,
            "in_vocab_rows": in_vocab_rows,
            "oov_only_rows": oov_only_rows,
            "partial_or_unannotated_rows": len(paths) - annotated_rows,
            "unique_classes": len(all_classes),
            "in_vocab_classes": in_vocab_classes,
            "unseen_classes": len(all_classes) - in_vocab_classes,
        }
    return coverage


def _validate_checkpoint_compatibility(
    config: dict,
    checkpoint_payload: dict,
    label_maps: dict[str, dict[str, int]],
) -> None:
    eval_config = config.get("evaluate", {}) or {}
    ckpt_cfg = checkpoint_payload.get("config")
    if isinstance(ckpt_cfg, dict) and not bool(eval_config.get("allow_cross_seed_checkpoint", False)):
        ckpt_csv = ((ckpt_cfg.get("datasets") or {}).get("train") or {}).get("csv")
        eval_csv = ((config.get("datasets") or {}).get("train") or {}).get("csv")
        if ckpt_csv and eval_csv:
            ckpt_path = Path(str(ckpt_csv))
            eval_path = Path(str(eval_csv))
            same_csv = (
                ckpt_path.resolve() == eval_path.resolve()
                if (ckpt_path.exists() and eval_path.exists())
                else str(ckpt_path) == str(eval_path)
            )
            if not same_csv:
                ckpt_seed = (ckpt_cfg.get("train") or {}).get("seed")
                eval_seed = (config.get("train") or {}).get("seed")
                raise ValueError(
                    "Checkpoint training dataset does not match evaluation config: "
                    f"checkpoint was trained on {ckpt_csv} (seed={ckpt_seed}), "
                    f"but evaluation config uses {eval_csv} (seed={eval_seed}). "
                    "Use the matching per-seed evaluation config (e.g. configs/evaluate_seed41.yaml) "
                    "to prevent train/val/test leakage across seeds."
                )

    ckpt_label_maps = checkpoint_payload.get("label_maps")
    if isinstance(ckpt_label_maps, dict):
        for level in LEVELS:
            if level in ckpt_label_maps and ckpt_label_maps[level] != label_maps.get(level):
                raise ValueError(
                    f"Checkpoint label_maps[{level!r}] (n={len(ckpt_label_maps[level])}) does not match "
                    f"evaluation label_maps[{level!r}] (n={len(label_maps.get(level, {}))})."
                )


def _resolve_eval_metric_config(config: dict, checkpoint_payload: dict | None = None) -> dict[str, object]:
    metric_config = _metric_config(config)
    eval_config = config.get("evaluate", {}) or {}
    ckpt_metrics: dict[str, object] = {}
    if isinstance(checkpoint_payload, dict):
        ckpt_cfg = checkpoint_payload.get("config")
        if isinstance(ckpt_cfg, dict) and isinstance(ckpt_cfg.get("metrics"), dict):
            ckpt_metrics = ckpt_cfg["metrics"]

    if eval_config.get("hierarchy_postprocess") is not None:
        metric_config["hierarchy_postprocess"] = str(eval_config["hierarchy_postprocess"]).lower()
    elif ckpt_metrics.get("hierarchy_postprocess"):
        ckpt_hp = str(ckpt_metrics["hierarchy_postprocess"]).lower()
        if ckpt_hp != str(metric_config.get("hierarchy_postprocess", "none")).lower():
            metric_config["hierarchy_postprocess"] = ckpt_hp
            logging.info(
                "Inherited metrics.hierarchy_postprocess=%s from checkpoint config",
                metric_config["hierarchy_postprocess"],
            )

    for key, cast in (
        ("hierarchy_fallback_top1_ec1", bool),
        ("hierarchy_fallback_margin_ratio", float),
        ("hierarchy_fallback_min_prob", float),
        ("hierarchy_fallback_min_prob_ratio", float),
        ("joint_threshold_optimization", bool),
        ("joint_threshold_ec4_weight", float),
        ("joint_threshold_rounds", int),
    ):
        if eval_config.get(key) is not None:
            metric_config[key] = cast(eval_config[key])
        elif key in ckpt_metrics:
            metric_config[key] = cast(ckpt_metrics[key])
    return metric_config


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_list_sha256(paths: list[str]) -> str:
    payload = "\n".join(sorted(str(Path(path)) for path in paths)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _rename_validation_metrics(metrics: dict[str, float], dataset: str) -> dict[str, float]:
    prefix = f"{dataset}_"
    return {
        (prefix + key.removeprefix("val_")) if key.startswith("val_") else key: value
        for key, value in metrics.items()
    }


def _micro_summary(metrics: dict[str, float], metric_prefix: str) -> dict[str, object]:
    levels: dict[str, dict[str, float]] = {}
    for level in LEVELS:
        p = f"{metric_prefix}_{level}"
        if f"{p}_f1_micro" not in metrics:
            continue
        levels[level] = {
            "micro_precision": float(metrics.get(f"{p}_precision_micro", 0.0)),
            "micro_recall": float(metrics.get(f"{p}_recall_micro", 0.0)),
            "micro_f1": float(metrics.get(f"{p}_f1_micro", 0.0)),
            "threshold": float(metrics.get(f"{p}_threshold_mean", 0.5)),
            "eligible_samples": int(metrics.get(f"{p}_eligible_sample_count", 0)),
            "tp": int(metrics.get(f"{p}_tp", 0)),
            "fp": int(metrics.get(f"{p}_fp", 0)),
            "fn": int(metrics.get(f"{p}_fn", 0)),
        }
    return {
        "standard": ["micro_precision", "micro_recall", "micro_f1"],
        "levels": levels,
        "mean": {
            "micro_precision": float(metrics.get(f"{metric_prefix}_mean_precision_micro", 0.0)),
            "micro_recall": float(metrics.get(f"{metric_prefix}_mean_recall_micro", 0.0)),
            "micro_f1": float(metrics.get(f"{metric_prefix}_mean_f1_micro", 0.0)),
        },
        "overall": {
            "micro_precision": float(metrics.get(f"{metric_prefix}_overall_precision_micro", 0.0)),
            "micro_recall": float(metrics.get(f"{metric_prefix}_overall_recall_micro", 0.0)),
            "micro_f1": float(metrics.get(f"{metric_prefix}_overall_f1_micro", 0.0)),
        },
        "hierarchy": {
            "violation_rate": float(metrics.get(f"{metric_prefix}_hierarchy_violation_rate", 0.0)),
            "consistency": float(metrics.get(f"{metric_prefix}_hierarchy_consistency", 1.0)),
        },
    }


def _metric_prefix(result: dict[str, object], metrics: dict[str, object]) -> str:
    configured = str(result.get("metric_prefix") or "").strip()
    if configured:
        return configured
    dataset = str(result.get("dataset") or "").strip()
    if dataset and any(str(key).startswith(f"{dataset}_") for key in metrics):
        return dataset
    return "val"


def format_evaluation_result(result: dict[str, object]) -> str:
    """Format the CLI evaluation result centered on Micro Precision, Micro Recall, Micro F1."""
    status = str(result.get("status", "completed")).replace("_", " ")
    class_counts = result.get("num_classes", {})
    if isinstance(class_counts, dict):
        classes = " ".join(f"{level}={class_counts.get(level, 0)}" for level in LEVELS)
    else:
        classes = str(class_counts)
    lines = [
        f"Evaluation {status}",
        f"  dataset    | {result.get('dataset', '-')}",
        f"  graphs     | {result.get('num_graphs', 0)}",
        f"  classes    | {classes}",
        f"  checkpoint | {result.get('checkpoint', '-')}",
    ]
    protocol = result.get("protocol")
    if isinstance(protocol, dict):
        lines.append(
            "  protocol   | "
            f"{protocol.get('name', '-')} "
            f"standard=Micro-P/R/F1 "
            f"thresholds={protocol.get('threshold_source', '-')} "
            f"mode={protocol.get('threshold_mode', '-')}"
        )

    metrics = result.get("metrics")
    if isinstance(metrics, dict):
        metric_prefix = _metric_prefix(result, metrics)
        lines.append("Metrics (Micro Precision / Micro Recall / Micro F1)")
        for level in LEVELS:
            prefix = f"{metric_prefix}_{level}"
            if f"{prefix}_f1_micro" not in metrics:
                continue
            lines.append(
                f"  {level.upper():<7} | "
                f"Micro P={_format_metric(metrics.get(f'{prefix}_precision_micro'))}  "
                f"Micro R={_format_metric(metrics.get(f'{prefix}_recall_micro'))}  "
                f"Micro F1={_format_metric(metrics.get(f'{prefix}_f1_micro'))}  "
                f"thr={_format_metric(metrics.get(f'{prefix}_threshold_mean'))}  "
                f"n={int(metrics.get(f'{prefix}_eligible_sample_count', 0))}"
            )
        if f"{metric_prefix}_mean_f1_micro" in metrics:
            lines.append(
                "  MEAN    | "
                f"Micro P={_format_metric(metrics.get(f'{metric_prefix}_mean_precision_micro'))}  "
                f"Micro R={_format_metric(metrics.get(f'{metric_prefix}_mean_recall_micro'))}  "
                f"Micro F1={_format_metric(metrics.get(f'{metric_prefix}_mean_f1_micro'))}"
            )
        if f"{metric_prefix}_overall_f1_micro" in metrics:
            lines.append(
                "  OVERALL | "
                f"Micro P={_format_metric(metrics.get(f'{metric_prefix}_overall_precision_micro'))}  "
                f"Micro R={_format_metric(metrics.get(f'{metric_prefix}_overall_recall_micro'))}  "
                f"Micro F1={_format_metric(metrics.get(f'{metric_prefix}_overall_f1_micro'))}"
            )
        if f"{metric_prefix}_hierarchy_violation_rate" in metrics or f"{metric_prefix}_hierarchy_consistency" in metrics:
            lines.append(
                "  HIER    | "
                f"violation={_format_metric(metrics.get(f'{metric_prefix}_hierarchy_violation_rate'))}  "
                f"consistency={_format_metric(metrics.get(f'{metric_prefix}_hierarchy_consistency'))}"
            )

    if result.get("output_path"):
        lines.append(f"  output     | {result['output_path']}")
    return "\n".join(lines)


def _calibrate_validation_thresholds(
    model: torch.nn.Module,
    val_paths: list[str],
    config: dict,
    criterion,
    device: torch.device,
    distributed: DistributedContext,
    label_maps: dict[str, dict[str, int]],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    class_supports: dict[str, object],
    metric_config: dict[str, object],
    *,
    amp: bool,
    amp_dtype: torch.dtype,
    eval_batch_size: int,
) -> tuple[dict[str, float | object], int]:
    calibration_loader, _ = _make_loader(
        val_paths,
        config,
        shuffle=False,
        distributed=distributed,
        batch_size_override=eval_batch_size,
        label_maps=label_maps,
        dataset_name="train",
    )
    calibration_payload = _collect_validation_outputs(
        model,
        calibration_loader,
        criterion,
        device,
        distributed,
        progress_label="Validation threshold calibration",
        amp=amp,
        amp_dtype=amp_dtype,
    )
    calibration_metric_config = dict(metric_config)
    calibration_metric_config["threshold_calibration_fraction"] = 0.0
    threshold_overrides, calibration_count = _thresholds_from_payload(
        calibration_payload,
        parent_child_maps,
        calibration_metric_config,
        class_supports,
        progress_label="Validation threshold calibration",
    )
    logging.info("Evaluation thresholds calibrated from full validation split: graphs=%s", calibration_count)
    return threshold_overrides, calibration_count


def run_evaluate(
    config: dict,
    checkpoint: str | None = None,
    dry_run: bool = False,
    *,
    output_dir: str | Path | None = None,
    _shared_context: dict[str, object] | None = None,
) -> dict[str, object]:
    ensure_dirs(config)
    eval_config = config.get("evaluate", {}) or {}
    train_config = config.get("train", {}) or {}
    _configure_cpu_threads(train_config)
    dataset = str(eval_config.get("dataset", "test"))
    protocol_name = str(eval_config.get("protocol", "standard_evaluation"))
    formal_test = protocol_name == FORMAL_TEST_PROTOCOL
    checkpoint_path = Path(checkpoint or eval_config.get("checkpoint") or Path(config["storage"]["checkpoint_dir"]) / "best.pt")
    label_maps, parent_child_maps = (
        (_shared_context["label_maps"], _shared_context["parent_child_maps"])
        if _shared_context is not None
        else _load_label_maps(config)
    )
    paths = _evaluation_paths(config, dataset)
    if not paths:
        raise RuntimeError(f"No graph files found for evaluation dataset: {dataset}")
    expected_num_graphs = eval_config.get("expected_num_graphs")
    if formal_test:
        if dataset != "test":
            raise ValueError(f"{FORMAL_TEST_PROTOCOL} requires evaluate.dataset=test, got {dataset!r}")
        if expected_num_graphs is None:
            raise ValueError(f"{FORMAL_TEST_PROTOCOL} requires evaluate.expected_num_graphs")
    if expected_num_graphs is not None and len(paths) != int(expected_num_graphs):
        raise RuntimeError(
            f"Evaluation split size mismatch for {dataset}: expected {int(expected_num_graphs)}, found {len(paths)}"
        )

    metric_config = (
        dict(_shared_context["metric_config"])
        if _shared_context is not None and "metric_config" in _shared_context
        else _resolve_eval_metric_config(config)
    )
    threshold_mode = str(metric_config.get("threshold_mode", "global_micro_f1")).lower()
    metric_profile = str(metric_config.get("profile", "micro")).strip().lower()
    micro_only = metric_profile in {"micro", "micro_prf1", "prf1"}
    label_coverage = _dataset_label_coverage(config, dataset, paths, label_maps)

    protocol = {
        "name": protocol_name,
        "evaluation_standard": ["micro_precision", "micro_recall", "micro_f1"],
        "expected_num_graphs": int(expected_num_graphs) if expected_num_graphs is not None else None,
        "threshold_source": "validation" if dataset != "val" else "evaluation_dataset",
        "threshold_mode": threshold_mode,
        "hierarchy_postprocess": str(metric_config.get("hierarchy_postprocess", "none")).lower(),
        "model_selection_source": "validation",
        "test_used_for_model_selection": False,
        "seed": int(train_config.get("seed", 42)),
    }
    metric_prefix = dataset if dataset not in {"val"} else "val"
    result_base = {
        "status": "dry_run" if dry_run else "completed",
        "dataset": dataset,
        "checkpoint": str(checkpoint_path),
        "num_graphs": len(paths),
        "num_classes": {level: len(label_maps[level]) for level in LEVELS},
        "label_coverage": label_coverage,
        "metric_prefix": metric_prefix,
        "protocol": protocol,
        "split_path_sha256": _path_list_sha256(paths),
    }
    logging.info("Evaluation selected: dataset=%s graphs=%s checkpoint=%s", dataset, len(paths), checkpoint_path)
    if dry_run:
        logging.info("%s", format_evaluation_result(result_base))
        return result_base
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    default_output_filename = (
        f"evaluation_{dataset}_{checkpoint_path.stem}.json"
        if formal_test
        else f"evaluation_{dataset}.json"
    )
    output_filename = str(eval_config.get("output_filename") or default_output_filename)
    if Path(output_filename).name != output_filename:
        raise ValueError("evaluate.output_filename must be a file name without directories")
    target_metrics_dir = Path(output_dir) if output_dir is not None else Path(config["storage"]["metrics_dir"])
    out_path = target_metrics_dir / output_filename
    allow_overwrite = bool(eval_config.get("allow_overwrite", not formal_test))
    if out_path.exists() and not allow_overwrite:
        raise FileExistsError(
            f"Evaluation output already exists and allow_overwrite=false: {out_path}"
        )

    distributed = DistributedContext(enabled=False)
    device = _resolve_device(train_config, eval_config.get("device"), distributed)
    amp = bool(train_config.get("amp", torch.cuda.is_available())) and device.type == "cuda"
    amp_dtype = _resolve_amp_dtype(train_config, device) if amp else torch.float32
    eval_batch_size = int(
        eval_config.get("batch_size")
        or train_config.get("eval_batch_size")
        or max(int(train_config.get("batch_size", 32)) * 2, 32)
    )

    if _shared_context is not None:
        split_paths = _shared_context["split_paths"]
        class_supports = _shared_context["class_supports"]
        criterion = _shared_context["criterion"]
        model = _shared_context["model"]
        threshold_overrides = _shared_context.get("threshold_overrides")
        calibration_count = int(_shared_context.get("calibration_count", 0))
    else:
        split_paths = load_or_create_splits(config)
        class_supports = _label_supports_from_csv(config, label_maps, split_paths["train"])
        num_classes = {level: len(label_maps[level]) for level in LEVELS}
        criterion = _make_loss(config, parent_child_maps, class_supports, num_classes=num_classes).to(device)
        checkpoint_payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
        _validate_checkpoint_compatibility(config, checkpoint_payload, label_maps)
        metric_config = _resolve_eval_metric_config(config, checkpoint_payload)
        protocol["hierarchy_postprocess"] = str(metric_config.get("hierarchy_postprocess", "none")).lower()
        model_cfg = dict(config)
        ckpt_cfg = checkpoint_payload.get("config")
        if isinstance(ckpt_cfg, dict):
            if ckpt_cfg.get("model"):
                model_cfg["model"] = ckpt_cfg["model"]
            if ckpt_cfg.get("graph"):
                model_cfg["graph"] = ckpt_cfg["graph"]
        model = _make_model(model_cfg, label_maps, parent_child_maps).to(device)
        state_dict = checkpoint_payload.get("model_state_dict", checkpoint_payload)
        model.load_state_dict(state_dict)
        threshold_overrides = None
        calibration_count = 0
        if dataset != "val" and threshold_mode in _CALIBRATED_MODES:
            threshold_overrides, calibration_count = _calibrate_validation_thresholds(
                model,
                split_paths["val"],
                config,
                criterion,
                device,
                distributed,
                label_maps,
                parent_child_maps,
                class_supports,
                metric_config,
                amp=amp,
                amp_dtype=amp_dtype,
                eval_batch_size=eval_batch_size,
            )

    if formal_test and threshold_overrides is None:
        raise RuntimeError(
            f"{FORMAL_TEST_PROTOCOL} requires validation-calibrated thresholds"
        )

    loader_dataset_name = "train" if dataset in {"train", "val", "test"} else dataset
    loader, _ = _make_loader(
        paths,
        config,
        shuffle=False,
        distributed=distributed,
        batch_size_override=eval_batch_size,
        label_maps=label_maps,
        dataset_name=loader_dataset_name,
    )
    evaluation_payload = _collect_validation_outputs(
        model,
        loader,
        criterion,
        device,
        distributed,
        progress_label=f"{dataset} inference",
        amp=amp,
        amp_dtype=amp_dtype,
    )
    if micro_only:
        raw_metrics, _ = _compute_micro_validation_metrics(
            evaluation_payload,
            parent_child_maps,
            class_supports,
            metric_config,
            threshold_overrides=threshold_overrides,
        )
    else:
        raw_metrics = _compute_validation_metrics(
            evaluation_payload,
            parent_child_maps,
            class_supports,
            metric_config,
            threshold_overrides=threshold_overrides,
            progress_label=f"{dataset} metrics",
        )

    metrics = _rename_validation_metrics(raw_metrics, metric_prefix) if metric_prefix != "val" else raw_metrics
    protocol["threshold_calibration_sample_count"] = int(calibration_count)
    protocol["validation_split_path_sha256"] = _path_list_sha256(split_paths["val"])
    output = {
        **result_base,
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "micro_summary": _micro_summary(metrics, metric_prefix),
        "metrics": metrics,
        "output_path": str(out_path),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2),
        encoding="utf-8",
    )
    logging.info("%s", format_evaluation_result(output))
    return output


def run_evaluate_all(
    config_path: str | Path,
    profiles: list[str],
    checkpoint: str | None = None,
    dry_run: bool = False,
    *,
    output_dir: str | Path | None = None,
) -> dict[str, dict[str, object]]:
    """Evaluate multiple benchmark profiles while loading the model and calibrating validation thresholds once."""
    if not profiles:
        return {}
    first_cfg = load_config(config_path, profile=profiles[0])
    if dry_run:
        return {
            profile: run_evaluate(
                load_config(config_path, profile=profile),
                checkpoint=checkpoint,
                dry_run=True,
                output_dir=output_dir,
            )
            for profile in profiles
        }

    eval_config = first_cfg.get("evaluate", {}) or {}
    train_config = first_cfg.get("train", {}) or {}
    _configure_cpu_threads(train_config)
    checkpoint_path = Path(checkpoint or eval_config.get("checkpoint") or Path(first_cfg["storage"]["checkpoint_dir"]) / "best.pt")
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    distributed = DistributedContext(enabled=False)
    device = _resolve_device(train_config, eval_config.get("device"), distributed)
    amp = bool(train_config.get("amp", torch.cuda.is_available())) and device.type == "cuda"
    amp_dtype = _resolve_amp_dtype(train_config, device) if amp else torch.float32
    eval_batch_size = int(
        eval_config.get("batch_size")
        or train_config.get("eval_batch_size")
        or max(int(train_config.get("batch_size", 32)) * 2, 32)
    )

    label_maps, parent_child_maps = _load_label_maps(first_cfg)
    split_paths = load_or_create_splits(first_cfg)
    class_supports = _label_supports_from_csv(first_cfg, label_maps, split_paths["train"])
    num_classes = {level: len(label_maps[level]) for level in LEVELS}
    criterion = _make_loss(first_cfg, parent_child_maps, class_supports, num_classes=num_classes).to(device)
    checkpoint_payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    _validate_checkpoint_compatibility(first_cfg, checkpoint_payload, label_maps)
    model_cfg = dict(first_cfg)
    ckpt_cfg = checkpoint_payload.get("config")
    if isinstance(ckpt_cfg, dict):
        if ckpt_cfg.get("model"):
            model_cfg["model"] = ckpt_cfg["model"]
        if ckpt_cfg.get("graph"):
            model_cfg["graph"] = ckpt_cfg["graph"]
    model = _make_model(model_cfg, label_maps, parent_child_maps).to(device)
    state_dict = checkpoint_payload.get("model_state_dict", checkpoint_payload)
    model.load_state_dict(state_dict)

    metric_config = _resolve_eval_metric_config(first_cfg, checkpoint_payload)
    threshold_mode = str(metric_config.get("threshold_mode", "global_micro_f1")).lower()
    threshold_overrides = None
    calibration_count = 0
    if threshold_mode in _CALIBRATED_MODES:
        threshold_overrides, calibration_count = _calibrate_validation_thresholds(
            model,
            split_paths["val"],
            first_cfg,
            criterion,
            device,
            distributed,
            label_maps,
            parent_child_maps,
            class_supports,
            metric_config,
            amp=amp,
            amp_dtype=amp_dtype,
            eval_batch_size=eval_batch_size,
        )

    shared_context = {
        "label_maps": label_maps,
        "parent_child_maps": parent_child_maps,
        "split_paths": split_paths,
        "class_supports": class_supports,
        "criterion": criterion,
        "model": model,
        "metric_config": metric_config,
        "threshold_overrides": threshold_overrides,
        "calibration_count": calibration_count,
    }
    results: dict[str, dict[str, object]] = {}
    for profile in profiles:
        cfg = load_config(config_path, profile=profile)
        results[profile] = run_evaluate(
            cfg,
            checkpoint=str(checkpoint_path),
            dry_run=False,
            output_dir=output_dir,
            _shared_context=shared_context,
        )
    return results


def _benchmark_candidate_filenames(benchmark: str) -> tuple[str, ...]:
    if benchmark == "test":
        return ("evaluation_test_best.json", "evaluation_test.json")
    return (f"evaluation_{benchmark}.json", f"evaluation_{benchmark}_best.json")


def _extract_benchmark_metrics(payload: dict[str, object]) -> dict[str, dict[str, float]]:
    micro = payload.get("micro_summary")
    if not isinstance(micro, dict):
        return {}
    out: dict[str, dict[str, float]] = {}
    levels = micro.get("levels") or {}
    if isinstance(levels, dict):
        for level in LEVELS:
            entry = levels.get(level)
            if isinstance(entry, dict):
                out[level] = {
                    "micro_precision": float(entry.get("micro_precision", 0.0)),
                    "micro_recall": float(entry.get("micro_recall", 0.0)),
                    "micro_f1": float(entry.get("micro_f1", 0.0)),
                    "eligible_samples": float(entry.get("eligible_samples", 0)),
                }
    for group in ("mean", "overall"):
        entry = micro.get(group)
        if isinstance(entry, dict):
            out[group] = {
                "micro_precision": float(entry.get("micro_precision", 0.0)),
                "micro_recall": float(entry.get("micro_recall", 0.0)),
                "micro_f1": float(entry.get("micro_f1", 0.0)),
            }
    hier = micro.get("hierarchy")
    if isinstance(hier, dict):
        out["hierarchy"] = {
            "consistency": float(hier.get("consistency", 1.0)),
            "violation_rate": float(hier.get("violation_rate", 0.0)),
        }
    return out


def _mean_std(values: list[float]) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()) if arr.size else 0.0,
        "std": float(arr.std(ddof=1)) if arr.size >= 2 else 0.0,
    }


def format_seed_summary_markdown(summary: dict[str, object]) -> str:
    seeds = list(summary.get("seeds") or [])
    benchmarks = summary.get("benchmarks") or {}
    lines = [
        f"# CaTree Multi-Seed Evaluation Summary ({', '.join(str(s) for s in seeds)})",
        "",
    ]
    for bench_name, bench_data in benchmarks.items():
        if not isinstance(bench_data, dict):
            continue
        agg = bench_data.get("aggregate") or {}
        per_seed = bench_data.get("per_seed") or {}
        found_seeds = list(per_seed.keys())
        lines.append(f"## Benchmark: `{bench_name}` (seeds={len(found_seeds)}/{len(seeds)})")
        lines.append("")
        if not found_seeds:
            lines.append("_No evaluation results found._")
            lines.append("")
            continue
        lines.append("| Level / Group | Micro P (mean ± std) | Micro R (mean ± std) | Micro F1 (mean ± std) |")
        lines.append("| --- | --- | --- | --- |")
        for group in (*LEVELS, "mean", "overall"):
            g = agg.get(group)
            if not isinstance(g, dict):
                continue
            p = g["micro_precision"]
            r = g["micro_recall"]
            f1 = g["micro_f1"]
            lines.append(
                f"| `{group.upper()}` | {p['mean']:.4f} ± {p['std']:.4f} | "
                f"{r['mean']:.4f} ± {r['std']:.4f} | {f1['mean']:.4f} ± {f1['std']:.4f} |"
            )
        hier = agg.get("hierarchy")
        if isinstance(hier, dict):
            c = hier["consistency"]
            v = hier["violation_rate"]
            lines.append(
                f"\nHierarchy: consistency = `{c['mean']:.4f} ± {c['std']:.4f}`, "
                f"violation_rate = `{v['mean']:.4f} ± {v['std']:.4f}`"
            )
        lines.append("")
        lines.append("| Seed | EC1 F1 | EC2 F1 | EC3 F1 | EC4 F1 | Mean F1 | Overall F1 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for seed_name in found_seeds:
            s = per_seed[seed_name]
            vals = [
                f"{s.get(k, {}).get('micro_f1', 0.0):.4f}"
                for k in (*LEVELS, "mean", "overall")
            ]
            lines.append(f"| `{seed_name}` | " + " | ".join(vals) + " |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def summarize_seed_evaluations(
    output_root: str | Path,
    *,
    seeds: list[str] | tuple[str, ...] = ("seed41", "seed42", "seed43"),
    benchmarks: list[str] | tuple[str, ...] = ("test", "ext2025", "ext2026"),
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> dict[str, object]:
    """Aggregate evaluation JSON files across multiple seeds and compute mean ± std."""
    root = Path(output_root)
    bench_summaries: dict[str, object] = {}
    for benchmark in benchmarks:
        per_seed: dict[str, dict[str, dict[str, float]]] = {}
        source_files: dict[str, str] = {}
        missing_seeds: list[str] = []
        for seed in seeds:
            metrics_dir = root / seed / "metrics"
            found_path: Path | None = None
            for candidate in _benchmark_candidate_filenames(benchmark):
                p = metrics_dir / candidate
                if p.exists():
                    found_path = p
                    break
            if found_path is None:
                missing_seeds.append(seed)
                continue
            payload = json.loads(found_path.read_text(encoding="utf-8"))
            per_seed[seed] = _extract_benchmark_metrics(payload)
            source_files[seed] = str(found_path)

        aggregate: dict[str, dict[str, dict[str, float | int]]] = {}
        for group in (*LEVELS, "mean", "overall"):
            keys = ("micro_precision", "micro_recall", "micro_f1")
            if any(group in seed_data for seed_data in per_seed.values()):
                aggregate[group] = {
                    metric_key: _mean_std(
                        [
                            float(seed_data[group][metric_key])
                            for seed_data in per_seed.values()
                            if group in seed_data and metric_key in seed_data[group]
                        ]
                    )
                    for metric_key in keys
                }
        if any("hierarchy" in seed_data for seed_data in per_seed.values()):
            aggregate["hierarchy"] = {
                metric_key: _mean_std(
                    [
                        float(seed_data["hierarchy"][metric_key])
                        for seed_data in per_seed.values()
                        if "hierarchy" in seed_data and metric_key in seed_data["hierarchy"]
                    ]
                )
                for metric_key in ("consistency", "violation_rate")
            }

        bench_summaries[benchmark] = {
            "found_seeds": list(per_seed.keys()),
            "missing_seeds": missing_seeds,
            "source_files": source_files,
            "per_seed": per_seed,
            "aggregate": aggregate,
        }

    summary: dict[str, object] = {
        "output_root": str(root),
        "seeds": list(seeds),
        "benchmarks": bench_summaries,
    }
    markdown = format_seed_summary_markdown(summary)
    json_path = Path(output_json) if output_json is not None else root / "seed_summary.json"
    md_path = Path(output_md) if output_md is not None else root / "seed_summary.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    summary["output_json"] = str(json_path)
    summary["output_md"] = str(md_path)
    summary["markdown"] = markdown
    return summary
