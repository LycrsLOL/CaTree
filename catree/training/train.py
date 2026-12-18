from __future__ import annotations

import copy
import csv
import fnmatch
import json
import logging
import math
import os
import random
import shutil
import signal
import sys
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
import torch.distributed as dist
from sklearn.metrics import average_precision_score
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler
from torch.utils.data.distributed import DistributedSampler

try:
    from torch_geometric.loader import DataLoader
except Exception:  # pragma: no cover
    DataLoader = None

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(iterable, *args, **kwargs):
        return iterable

from ..config import ensure_dirs
from ..dataloader.dataset import ThinGraphDataset
from ..dataloader.ec_labels import LEVELS, encode_ec_values, parse_ec_list, split_ec_tokens
from ..dataloader.label_repair import (
    build_current_label_maps,
    dataset_graph_dir,
    graph_path_for_row,
    normalize_split_name,
    read_csv_rows,
    repair_graph_labels,
    save_label_maps,
)
from ..dataloader.pdb_quality import rank_pdb_candidate_groups
from .losses import HierarchicalECLoss
from .metrics import (
    apply_hierarchy_probability_gate,
    apply_hierarchy_threshold_gate,
    apply_top_down_threshold_decode,
    bootstrap_ci,
    build_metric_cache,
    class_frequency_bucket_metrics,
    closed_set_metrics,
    hierarchical_metrics,
    hierarchy_violation_rate,
    micro_prf1_metrics,
    multifunctional_metrics,
    multilabel_metrics,
    optimize_global_threshold,
    optimize_joint_top_down_thresholds,
    optimize_micro_f1_threshold,
    optimize_per_class_thresholds,
    parent_child_consistency_rate,
    single_label_metrics,
    topk_metrics,
)
from ..models import CaTree
from ..run_artifacts import (
    artifact_filename,
    synchronize_training_artifact_config,
    training_artifact_context,
    write_training_run_inputs,
)
from ..utils import write_json


SPLIT_NAMES = ("train", "val", "test")
ECLabel = tuple[str, str]
_PROB_HIERARCHY_POSTPROCESS_MODES = {"min_parent", "multiply_parent", "mask_parent"}
_TOP_DOWN_THRESHOLD_MODES = {"top_down_threshold", "top_down"}


@dataclass(frozen=True)
class DistributedContext:
    enabled: bool
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    backend: str = ""

    @property
    def is_main(self) -> bool:
        return self.rank == 0


class WeightedEpochSampler(Sampler[int]):
    def __init__(
        self,
        weights: torch.Tensor,
        *,
        num_replicas: int = 1,
        rank: int = 0,
        replacement: bool = True,
        seed: int = 0,
    ) -> None:
        if weights.dim() != 1 or weights.numel() == 0:
            raise ValueError("WeightedEpochSampler requires a non-empty 1D weight tensor")
        self.weights = weights.detach().cpu().double().clamp_min(0.0)
        if float(self.weights.sum()) <= 0.0:
            raise ValueError("WeightedEpochSampler weights must contain at least one positive value")
        self.num_replicas = max(int(num_replicas), 1)
        self.rank = int(rank)
        self.replacement = bool(replacement)
        self.seed = int(seed)
        self.epoch = 0
        self.num_samples = int(math.ceil(self.weights.numel() / self.num_replicas))

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch * self.num_replicas + self.rank)
        yield from torch.multinomial(
            self.weights,
            self.num_samples,
            replacement=self.replacement,
            generator=generator,
        ).tolist()

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_cpu_threads(train_config: dict) -> None:
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(hard, 65536) if hard != resource.RLIM_INFINITY else 65536
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass
    cpu_threads = int(train_config.get("cpu_threads", 0) or 0)
    if cpu_threads > 0:
        torch.set_num_threads(cpu_threads)
    cpu_interop_threads = int(train_config.get("cpu_interop_threads", cpu_threads) or 0)
    if cpu_interop_threads > 0:
        try:
            torch.set_num_interop_threads(cpu_interop_threads)
        except RuntimeError:
            logging.debug("Torch interop thread count was already initialized; keeping the existing value.")


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def _distributed_requested(train_config: dict, distributed_override: bool | None) -> bool:
    if distributed_override is not None:
        return distributed_override
    configured = train_config.get("distributed", "auto")
    if isinstance(configured, str) and configured.lower() == "auto":
        return _env_int("WORLD_SIZE", 1) > 1
    return bool(configured)


def _init_distributed(train_config: dict, distributed_override: bool | None) -> DistributedContext:
    if not _distributed_requested(train_config, distributed_override):
        return DistributedContext(enabled=False)

    rank = _env_int("RANK", 0)
    local_rank = _env_int("LOCAL_RANK", rank)
    world_size = _env_int("WORLD_SIZE", 1)
    backend = str(train_config.get("dist_backend") or ("nccl" if torch.cuda.is_available() else "gloo"))
    if backend == "nccl" and not torch.cuda.is_available():
        backend = "gloo"
    if torch.cuda.is_available():
        visible_device_count = torch.cuda.device_count()
        if local_rank >= visible_device_count:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<all>")
            raise RuntimeError(
                "Invalid distributed CUDA launch: "
                f"LOCAL_RANK={local_rank}, but PyTorch sees only {visible_device_count} visible CUDA device(s) "
                f"(CUDA_VISIBLE_DEVICES={visible}). "
                "Set torchrun --nproc_per_node to the number of visible GPUs, or expose more GPUs."
            )
        torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        timeout_seconds = float(train_config.get("dist_timeout_seconds", 7200))
        dist.init_process_group(
            backend=backend,
            init_method=str(train_config.get("dist_url", "env://")),
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=timeout_seconds),
        )
    return DistributedContext(
        enabled=True,
        rank=dist.get_rank(),
        local_rank=local_rank,
        world_size=dist.get_world_size(),
        backend=backend,
    )


def _barrier(distributed: DistributedContext) -> None:
    if distributed.enabled and dist.is_initialized():
        if distributed.backend == "nccl" and torch.cuda.is_available():
            dist.barrier(device_ids=[distributed.local_rank])
        else:
            dist.barrier()


def _cleanup_distributed(distributed: DistributedContext) -> None:
    if distributed.enabled and dist.is_initialized():
        dist.destroy_process_group()


def _log_main(distributed: DistributedContext, message: str, *args) -> None:
    if distributed.is_main:
        logging.info(message, *args)


def _terminal_main(distributed: DistributedContext, message: str, *args) -> None:
    if not (distributed.is_main and sys.stderr.isatty()):
        return
    text = message % args if args else message
    if hasattr(tqdm, "write"):
        tqdm.write(text, file=sys.stderr)
    else:
        print(text, file=sys.stderr, flush=True)


def _progress_bar_enabled(distributed: DistributedContext) -> bool:
    progress_flag = os.environ.get("CATREE_PROGRESS")
    if progress_flag is None:
        enabled = True
    else:
        enabled = str(progress_flag).strip().lower() in {"1", "true", "yes", "on"}
    return enabled and distributed.is_main and sys.stderr.isatty()


def _progress_mode(distributed: DistributedContext, log_interval: int) -> str:
    if _progress_bar_enabled(distributed):
        return "tty-bar"
    if log_interval > 0:
        return f"log-every-{log_interval}-batches"
    return "epoch-only"


class _NoopProgress:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        return None

    def set_description_str(self, description: str) -> None:
        return None

    def update(self, n: int = 1) -> None:
        return None


def _metric_progress_enabled(metric_config: dict[str, object]) -> bool:
    progress_flag = metric_config.get("progress", True)
    if isinstance(progress_flag, str):
        progress_flag = progress_flag.strip().lower() in {"1", "true", "yes", "on"}
    return bool(progress_flag) and sys.stderr.isatty()


def _make_metric_progress(metric_config: dict[str, object], *, label: str, total: int):
    if total <= 0 or not _metric_progress_enabled(metric_config):
        return _NoopProgress()
    try:
        return tqdm(
            total=total,
            desc=label,
            unit="step",
            dynamic_ncols=True,
            leave=True,
            file=sys.stderr,
        )
    except TypeError:
        return _NoopProgress()


def _set_metric_progress(progress, description: str) -> None:
    if hasattr(progress, "set_description_str"):
        progress.set_description_str(description)


def _safe_ratio(numerator: float | int | np.integer, denominator: float | int | np.integer) -> float:
    denominator = float(denominator)
    return 0.0 if denominator == 0.0 else float(numerator) / denominator


def _safe_average_precision_torch(y_true: np.ndarray, y_prob: np.ndarray, device: torch.device) -> float:
    true_tensor = torch.as_tensor(y_true, device=device).reshape(-1) > 0
    score_tensor = torch.as_tensor(y_prob, dtype=torch.float32, device=device).reshape(-1)
    score_tensor = torch.nan_to_num(score_tensor, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
    if score_tensor.numel() == 0:
        return 0.0
    positive_count = float(true_tensor.sum().item())
    if positive_count <= 0:
        return 0.0

    order = torch.argsort(score_tensor, descending=True)
    sorted_scores = score_tensor[order]
    sorted_true = true_tensor[order].to(torch.float64)

    threshold_ends = torch.ones(sorted_scores.numel(), dtype=torch.bool, device=device)
    threshold_ends[:-1] = sorted_scores[:-1] != sorted_scores[1:]
    threshold_idxs = torch.nonzero(threshold_ends, as_tuple=False).flatten()

    true_positives = torch.cumsum(sorted_true, dim=0)[threshold_idxs]
    precision = true_positives / (threshold_idxs.to(torch.float64) + 1.0)
    recall = true_positives / positive_count
    previous_recall = torch.cat((torch.zeros(1, dtype=torch.float64, device=device), recall[:-1]))
    value = torch.sum((recall - previous_recall) * precision)
    numeric = float(value.detach().cpu())
    return numeric if math.isfinite(numeric) else 0.0


def _safe_average_precision(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    device: torch.device | None = None,
) -> float:
    y_true = (np.asarray(y_true) > 0).astype(np.int64)
    y_prob = np.nan_to_num(np.asarray(y_prob, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)
    if y_true.size == 0 or int(y_true.sum()) == 0:
        return 0.0
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        try:
            return _safe_average_precision_torch(y_true, y_prob, device)
        except Exception as exc:
            logging.warning("Falling back to CPU average precision after CUDA metric failure: %s", exc)
    try:
        value = float(average_precision_score(y_true.ravel(), y_prob.ravel()))
    except Exception:
        return 0.0
    return value if math.isfinite(value) else 0.0


def _threshold_values_for_metrics(threshold: float | np.ndarray, n_classes: int) -> np.ndarray:
    values = np.asarray(threshold, dtype=np.float64)
    if values.ndim == 0 or values.size == 1:
        return np.full((1, int(n_classes)), float(values.reshape(-1)[0]), dtype=np.float64)
    values = values.reshape(-1)
    if values.size != int(n_classes):
        raise ValueError(f"threshold has {values.size} value(s), expected 1 or {n_classes}")
    return values.reshape(1, int(n_classes))


def _core_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float | np.ndarray,
    *,
    device: torch.device,
    y_pred_override: np.ndarray | None = None,
    class_support: np.ndarray | None = None,
    low_max_support: int = 50,
    progress=None,
    progress_label: str | None = None,
) -> dict[str, float]:
    progress_label = progress_label or "core ML f1"
    _set_metric_progress(progress, progress_label)
    y_true = (np.asarray(y_true) > 0).astype(np.int64)
    y_prob = np.nan_to_num(np.asarray(y_prob, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)
    if y_prob.ndim != 2 or y_prob.shape[1] == 0:
        if progress is not None:
            progress.update(2)
        return {
            "f1_macro": 0.0,
            "f1_macro_observed": 0.0,
            "observed_class_count": 0.0,
            "f1_micro": 0.0,
            "precision_macro": 0.0,
            "precision_macro_observed": 0.0,
            "precision_micro": 0.0,
            "recall_macro": 0.0,
            "recall_macro_observed": 0.0,
            "recall_micro": 0.0,
            "auprc_micro": 0.0,
        }
    y_pred = (
        (y_prob >= _threshold_values_for_metrics(threshold, y_prob.shape[1])).astype(np.int64)
        if y_pred_override is None
        else (np.asarray(y_pred_override) > 0).astype(np.int64)
    )
    true_bool = y_true.astype(bool)
    pred_bool = y_pred.astype(bool)
    tp = np.count_nonzero(true_bool & pred_bool, axis=0)
    fp = np.count_nonzero(~true_bool & pred_bool, axis=0)
    fn = np.count_nonzero(true_bool & ~pred_bool, axis=0)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fp) != 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fn) != 0)
    f1 = np.divide(2.0 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) != 0)
    tp_total = int(tp.sum())
    fp_total = int(fp.sum())
    fn_total = int(fn.sum())
    precision_micro = _safe_ratio(tp_total, tp_total + fp_total)
    recall_micro = _safe_ratio(tp_total, tp_total + fn_total)
    precision_macro = float(precision.mean()) if precision.size else 0.0
    recall_macro = float(recall.mean()) if recall.size else 0.0
    f1_macro = float(f1.mean()) if f1.size else 0.0
    f1_micro = _safe_ratio(2.0 * precision_micro * recall_micro, precision_micro + recall_micro)
    observed = y_true.sum(axis=0) > 0
    unobserved = ~observed
    unobserved_label_fp_count = int(y_pred[:, unobserved].sum()) if unobserved.any() else 0
    predicted_positive_count = int(y_pred.sum())
    support = np.asarray(class_support if class_support is not None else y_true.sum(axis=0), dtype=np.float64)
    buckets = {
        "low": (support > 0) & (support <= int(low_max_support)),
        "high": support > int(low_max_support),
    }
    if progress is not None:
        progress.update(1)
    _set_metric_progress(progress, progress_label.replace("ML f1", "AUPRC"))
    auprc_micro = _safe_average_precision(y_true, y_prob, device=device)
    if progress is not None:
        progress.update(1)
    metrics = {
        "f1_macro": f1_macro,
        "f1_macro_observed": float(f1[observed].mean()) if observed.any() else 0.0,
        "observed_class_count": float(observed.sum()),
        "unobserved_class_count": float(unobserved.sum()),
        "class_coverage": _safe_ratio(observed.sum(), y_true.shape[1]),
        "unobserved_label_fp_count": float(unobserved_label_fp_count),
        "unobserved_label_fp_rate": _safe_ratio(unobserved_label_fp_count, predicted_positive_count),
        "unobserved_label_prediction_per_sample": _safe_ratio(unobserved_label_fp_count, y_true.shape[0]),
        "f1_micro": f1_micro,
        "precision_macro": precision_macro,
        "precision_macro_observed": float(precision[observed].mean()) if observed.any() else 0.0,
        "precision_micro": precision_micro,
        "recall_macro": recall_macro,
        "recall_macro_observed": float(recall[observed].mean()) if observed.any() else 0.0,
        "recall_micro": recall_micro,
        "auprc_micro": auprc_micro,
    }
    for name, mask in buckets.items():
        class_count = int(mask.sum())
        observed_mask = mask & observed
        observed_class_count = int(observed_mask.sum())
        bucket_tp = int(tp[mask].sum())
        bucket_fp = int(fp[mask].sum())
        bucket_fn = int(fn[mask].sum())
        bucket_precision = _safe_ratio(bucket_tp, bucket_tp + bucket_fp)
        bucket_recall = _safe_ratio(bucket_tp, bucket_tp + bucket_fn)
        metrics[f"{name}_class_count"] = float(class_count)
        metrics[f"{name}_observed_class_count"] = float(observed_class_count)
        metrics[f"{name}_class_coverage"] = _safe_ratio(observed_class_count, class_count)
        metrics[f"{name}_f1_macro"] = float(f1[mask].mean()) if mask.any() else 0.0
        metrics[f"{name}_f1_macro_observed"] = (
            float(f1[observed_mask].mean()) if observed_mask.any() else 0.0
        )
        metrics[f"{name}_precision_macro"] = float(precision[mask].mean()) if mask.any() else 0.0
        metrics[f"{name}_precision_macro_observed"] = (
            float(precision[observed_mask].mean()) if observed_mask.any() else 0.0
        )
        metrics[f"{name}_precision_micro"] = bucket_precision
        metrics[f"{name}_recall_macro"] = float(recall[mask].mean()) if mask.any() else 0.0
        metrics[f"{name}_recall_macro_observed"] = (
            float(recall[observed_mask].mean()) if observed_mask.any() else 0.0
        )
        metrics[f"{name}_recall_micro"] = bucket_recall
        metrics[f"{name}_f1_micro"] = _safe_ratio(
            2.0 * bucket_precision * bucket_recall,
            bucket_precision + bucket_recall,
        )
        metrics[f"{name}_auprc_micro"] = (
            _safe_average_precision(y_true[:, mask], y_prob[:, mask], device=device)
            if mask.any()
            else 0.0
        )
    return metrics


def _core_single_label_f1_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    progress=None,
    progress_label: str | None = None,
) -> dict[str, float]:
    progress_label = progress_label or "core SL f1"
    _set_metric_progress(progress, progress_label)
    y_true = (np.asarray(y_true) > 0).astype(np.int64)
    y_prob = np.nan_to_num(np.asarray(y_prob, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)
    sample_count = int(y_true.shape[0]) if y_true.ndim == 2 else 0
    eligible = y_true.sum(axis=1) == 1 if y_true.ndim == 2 else np.zeros(0, dtype=bool)
    single_count = int(eligible.sum())
    metrics = {
        "single_label_sample_count": float(single_count),
        "single_label_accuracy": 0.0,
        "single_label_precision_macro": 0.0,
        "single_label_precision_micro": 0.0,
        "single_label_precision_weighted": 0.0,
        "single_label_recall_macro": 0.0,
        "single_label_recall_micro": 0.0,
        "single_label_recall_weighted": 0.0,
        "single_label_f1_macro": 0.0,
        "single_label_f1_micro": 0.0,
        "single_label_f1_weighted": 0.0,
    }
    if single_count > 0 and y_prob.ndim == 2 and y_prob.shape[1] > 0:
        true_index = np.argmax(y_true[eligible], axis=1)
        predicted_index = np.argmax(y_prob[eligible], axis=1)
        class_count = int(y_prob.shape[1])
        correct = true_index == predicted_index
        true_counts = np.bincount(true_index, minlength=class_count).astype(np.float64)
        pred_counts = np.bincount(predicted_index, minlength=class_count).astype(np.float64)
        true_positive = np.bincount(true_index[correct], minlength=class_count).astype(np.float64)
        precision = np.divide(true_positive, pred_counts, out=np.zeros_like(true_positive), where=pred_counts != 0)
        recall = np.divide(true_positive, true_counts, out=np.zeros_like(true_positive), where=true_counts != 0)
        f1 = np.divide(2.0 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) != 0)
        observed_labels = np.unique(true_index)
        accuracy = float(np.mean(correct))
        support = true_counts[observed_labels] if observed_labels.size else np.array([], dtype=np.float64)
        support_total = float(support.sum())
        metrics["single_label_accuracy"] = accuracy
        metrics["single_label_precision_macro"] = float(precision[observed_labels].mean()) if observed_labels.size else 0.0
        metrics["single_label_precision_micro"] = accuracy
        metrics["single_label_precision_weighted"] = (
            float(np.average(precision[observed_labels], weights=support)) if support_total > 0.0 else 0.0
        )
        metrics["single_label_recall_macro"] = float(recall[observed_labels].mean()) if observed_labels.size else 0.0
        metrics["single_label_recall_micro"] = accuracy
        metrics["single_label_recall_weighted"] = (
            float(np.average(recall[observed_labels], weights=support)) if support_total > 0.0 else 0.0
        )
        metrics["single_label_f1_macro"] = float(f1[observed_labels].mean()) if observed_labels.size else 0.0
        metrics["single_label_f1_micro"] = accuracy
        metrics["single_label_f1_weighted"] = (
            float(np.average(f1[observed_labels], weights=support)) if support_total > 0.0 else 0.0
        )
    if progress is not None:
        progress.update(1)
    return metrics


def _format_metric(value: object, *, precision: int = 4) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(numeric):
        return "-"
    return f"{numeric:.{precision}f}"


def _format_epoch_metrics(
    metrics: dict[str, float],
    *,
    monitor_metric: str,
    source: str,
) -> str:
    epoch = int(metrics.get("epoch", 0))
    status = str(metrics.get("metrics_status", "")).lower()
    is_micro = status == "micro"
    is_core = status == "core"
    lines = [
        f"Epoch {epoch:03d} metrics [{source}]",
        "  loss      | "
        f"train={_format_metric(metrics.get('train_loss'))} "
        f"val={_format_metric(metrics.get('val_loss'))}",
    ]
    if is_micro:
        lines.append(
            "  selection | "
            f"{monitor_metric}={_format_metric(metrics.get(monitor_metric))} "
            f"mean_micro_f1={_format_metric(metrics.get('val_mean_f1_micro'))} "
            f"overall_micro_f1={_format_metric(metrics.get('val_overall_f1_micro'))}"
        )
        for level in LEVELS:
            prefix = f"val_{level}"
            if f"{prefix}_f1_micro" not in metrics:
                continue
            lines.append(
                f"  {level.upper():<9} | "
                f"Micro P={_format_metric(metrics.get(f'{prefix}_precision_micro'))} "
                f"Micro R={_format_metric(metrics.get(f'{prefix}_recall_micro'))} "
                f"Micro F1={_format_metric(metrics.get(f'{prefix}_f1_micro'))} "
                f"thr={_format_metric(metrics.get(f'{prefix}_threshold_mean'))} "
                f"n={int(metrics.get(f'{prefix}_eligible_sample_count', 0))}"
            )
        lines.append(
            "  MEAN      | "
            f"Micro P={_format_metric(metrics.get('val_mean_precision_micro'))} "
            f"Micro R={_format_metric(metrics.get('val_mean_recall_micro'))} "
            f"Micro F1={_format_metric(metrics.get('val_mean_f1_micro'))}"
        )
        lines.append(
            "  OVERALL   | "
            f"Micro P={_format_metric(metrics.get('val_overall_precision_micro'))} "
            f"Micro R={_format_metric(metrics.get('val_overall_recall_micro'))} "
            f"Micro F1={_format_metric(metrics.get('val_overall_f1_micro'))}"
        )
        if "val_hierarchy_violation_rate" in metrics or "val_hierarchy_consistency" in metrics:
            lines.append(
                "  HIERARCHY | "
                f"violation={_format_metric(metrics.get('val_hierarchy_violation_rate'))} "
                f"consistency={_format_metric(metrics.get('val_hierarchy_consistency'))}"
            )
        return "\n".join(lines)
    if not is_core:
        lines.append(
            "  selection | "
            f"{monitor_metric}={_format_metric(metrics.get(monitor_metric))} "
            f"ec4_auprc={_format_metric(metrics.get('val_ec4_auprc_micro'))} "
            f"mean_f1={_format_metric(metrics.get('val_mean_f1_micro'))} "
            f"mean_fmax={_format_metric(metrics.get('val_mean_fmax'))}"
        )
    lines.append(
        "  samples   | "
        f"calibration={int(metrics.get('val_calibration_sample_count', 0))} "
        f"evaluation={int(metrics.get('val_evaluation_sample_count', 0))} "
        f"threshold_cv_folds={int(metrics.get('val_threshold_cv_folds', 0))}"
    )
    if is_core:
        lines.append(
            "  selection | "
            f"{monitor_metric}={_format_metric(metrics.get(monitor_metric))} "
            f"core_select={_format_metric(metrics.get('val_core_selection_score'))} "
            f"profile={metrics.get('metrics_profile', '-')}"
        )
        for level in LEVELS:
            prefix = f"val_{level}"
            if f"{prefix}_f1_macro" not in metrics:
                continue
            lines.append(
                f"  {level:<9} | "
                f"auprc={_format_metric(metrics.get(f'{prefix}_auprc_micro'))} "
                f"ML f1={_format_metric(metrics.get(f'{prefix}_f1_micro'))}/"
                f"{_format_metric(metrics.get(f'{prefix}_f1_macro'))} "
                f"p/r={_format_metric(metrics.get(f'{prefix}_precision_micro'))}/"
                f"{_format_metric(metrics.get(f'{prefix}_recall_micro'))} "
                f"observed_macro={_format_metric(metrics.get(f'{prefix}_f1_macro_observed'))} "
                f"SL f1={_format_metric(metrics.get(f'{prefix}_single_label_f1_micro'))}/"
                f"{_format_metric(metrics.get(f'{prefix}_single_label_f1_macro'))} "
                f"p/r={_format_metric(metrics.get(f'{prefix}_single_label_precision_macro'))}/"
                f"{_format_metric(metrics.get(f'{prefix}_single_label_recall_macro'))}"
            )
            lines.append(
                "             | "
                f"low/high observed_macro="
                f"{_format_metric(metrics.get(f'{prefix}_low_f1_macro_observed'))}/"
                f"{_format_metric(metrics.get(f'{prefix}_high_f1_macro_observed'))} "
                f"micro={_format_metric(metrics.get(f'{prefix}_low_f1_micro'))}/"
                f"{_format_metric(metrics.get(f'{prefix}_high_f1_micro'))} "
                f"low_p/r={_format_metric(metrics.get(f'{prefix}_low_precision_micro'))}/"
                f"{_format_metric(metrics.get(f'{prefix}_low_recall_micro'))}"
            )
            lines.append(
                "             | "
                f"coverage(low/high)={_format_metric(metrics.get(f'{prefix}_low_class_coverage'))}/"
                f"{_format_metric(metrics.get(f'{prefix}_high_class_coverage'))} "
                f"unobserved_fp_rate={_format_metric(metrics.get(f'{prefix}_unobserved_label_fp_rate'))}"
            )
        return "\n".join(lines)
    for level in LEVELS:
        prefix = f"val_{level}"
        lines.append(
            f"  {level:<9} | "
            f"ML f1={_format_metric(metrics.get(f'{prefix}_f1_micro'))}/"
            f"{_format_metric(metrics.get(f'{prefix}_f1_macro'))} "
            f"obs_macro={_format_metric(metrics.get(f'{prefix}_f1_macro_observed'))} "
            f"p/r={_format_metric(metrics.get(f'{prefix}_precision_micro'))}/"
            f"{_format_metric(metrics.get(f'{prefix}_recall_micro'))} "
            f"auprc={_format_metric(metrics.get(f'{prefix}_auprc_micro'))} "
            f"fmax={_format_metric(metrics.get(f'{prefix}_fmax'))} "
            f"thr={_format_metric(metrics.get(f'{prefix}_threshold_mean'))}"
        )
        if f"{prefix}_single_label_sample_count" in metrics:
            lines.append(
                "             | "
                f"SL n={int(metrics.get(f'{prefix}_single_label_sample_count', 0))} "
                f"acc={_format_metric(metrics.get(f'{prefix}_single_label_accuracy'))} "
                f"f1={_format_metric(metrics.get(f'{prefix}_single_label_f1_macro'))}/"
                f"{_format_metric(metrics.get(f'{prefix}_single_label_f1_weighted'))} "
                f"mcc={_format_metric(metrics.get(f'{prefix}_single_label_mcc'))} "
                f"top1={_format_metric(metrics.get(f'{prefix}_single_label_top1_accuracy'))}"
            )
        lines.append(
            "             | "
            f"low/high observed_macro="
            f"{_format_metric(metrics.get(f'{prefix}_low_f1_macro_observed'))}/"
            f"{_format_metric(metrics.get(f'{prefix}_high_f1_macro_observed'))} "
            f"micro={_format_metric(metrics.get(f'{prefix}_low_f1_micro'))}/"
            f"{_format_metric(metrics.get(f'{prefix}_high_f1_micro'))} "
            f"low_p/r={_format_metric(metrics.get(f'{prefix}_low_precision_micro'))}/"
            f"{_format_metric(metrics.get(f'{prefix}_low_recall_micro'))}"
        )
        lines.append(
            "             | "
            f"coverage(low/high)={_format_metric(metrics.get(f'{prefix}_low_class_coverage'))}/"
            f"{_format_metric(metrics.get(f'{prefix}_high_class_coverage'))} "
            f"unobserved_fp_rate={_format_metric(metrics.get(f'{prefix}_unobserved_label_fp_rate'))}"
        )
    lines.append(
        "  hierarchy | "
        f"f1={_format_metric(metrics.get('val_hierarchical_f1'))} "
        f"violation={_format_metric(metrics.get('val_hierarchy_violation_rate'))} "
        f"raw_violation={_format_metric(metrics.get('val_raw_hierarchy_violation_rate'))}"
    )
    return "\n".join(lines)


def _log_epoch_metrics(metrics: dict[str, float], *, monitor_metric: str, source: str) -> None:
    logging.info("%s", _format_epoch_metrics(metrics, monitor_metric=monitor_metric, source=source))


def _configure_warning_filters(metric_config: dict[str, object]) -> None:
    if bool(metric_config.get("suppress_sklearn_warnings", True)):
        warnings.filterwarnings(
            "ignore",
            message="y_pred contains classes not in y_true",
            category=UserWarning,
            module=r"sklearn\.metrics\._classification",
        )


def _resolve_device(train_config: dict, device_override: str | None, distributed: DistributedContext) -> torch.device:
    device_name = str(device_override or train_config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")).strip()
    if distributed.enabled and torch.cuda.is_available() and device_name.startswith("cuda"):
        return torch.device(f"cuda:{distributed.local_rank}")
    return torch.device(device_name)


def _load_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_lines(path: Path, values: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{value}\n" for value in values), encoding="utf-8")


def _read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pdb_graph_selection_config(config: dict) -> dict[str, Any]:
    raw = (config.get("train", {}) or {}).get("pdb_graph_selection", {})
    if isinstance(raw, bool):
        return {"enabled": raw, "mode": "quality", "max_graphs_per_uniprot": 1}
    if not isinstance(raw, dict):
        return {"enabled": False}
    return {
        **raw,
        "enabled": bool(raw.get("enabled", False)),
        "mode": str(raw.get("mode", "quality")).strip().lower(),
        "max_graphs_per_uniprot": int(raw.get("max_graphs_per_uniprot", 1) or 1),
    }


def _select_pdb_graph_rows(
    config: dict,
    candidates: list[tuple[dict[str, str], Path]],
) -> list[tuple[dict[str, str], Path]]:
    selection = _pdb_graph_selection_config(config)
    if not bool(selection.get("enabled", False)):
        return candidates
    max_graphs = int(selection.get("max_graphs_per_uniprot", 1) or 1)
    if max_graphs <= 0:
        return candidates

    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    path_by_row_id: dict[int, Path] = {}
    pdb_candidate_count = 0
    for row, path in candidates:
        uniprot_id = str(row.get("uniprot_id") or "").strip()
        pdb_id = str(row.get("pdb_id") or "").strip()
        if uniprot_id and pdb_id and pdb_id.lower() not in {"nan", "none", "null"}:
            groups[uniprot_id].append(row)
            path_by_row_id[id(row)] = path
            pdb_candidate_count += 1

    if not groups:
        return candidates

    mode = str(selection.get("mode", "quality")).strip().lower()
    if mode == "quality":
        deployment = config.get("deployment", {}) or {}
        cache_path = selection.get("quality_cache_path") or deployment.get("pdb_quality_cache_path")
        if not cache_path:
            cache_path = Path(config["storage"]["manifest_dir"]) / "pdb_candidate_quality.json"
        ranked_groups = rank_pdb_candidate_groups(
            groups,
            cache_path=cache_path,
            api_url=str(selection.get("quality_api_url") or deployment.get("pdb_quality_api_url", "https://data.rcsb.org/graphql")),
            batch_size=int(selection.get("quality_batch_size") or deployment.get("pdb_quality_batch_size", 100) or 100),
            timeout=float(selection.get("quality_timeout_seconds") or deployment.get("pdb_quality_timeout_seconds", 60.0)),
            retries=int(selection.get("quality_retries") or deployment.get("pdb_quality_retries", 3) or 3),
            retry_backoff_seconds=float(
                selection.get("quality_retry_backoff_seconds")
                or deployment.get("pdb_quality_retry_backoff_seconds", 2.0)
            ),
            allow_network=bool(selection.get("allow_network", False)),
        )
    elif mode == "csv_order":
        ranked_groups = groups
    elif mode in {"all", "none", "off", "false"}:
        return candidates
    else:
        raise ValueError(
            f"Unsupported train.pdb_graph_selection.mode={mode!r}; expected 'quality', 'csv_order', or 'all'"
        )

    selected_row_ids: set[int] = set()
    for rows in ranked_groups.values():
        selected_row_ids.update(id(row) for row in rows[:max_graphs])

    selected = [
        (row, path)
        for row, path in candidates
        if not _norm_pdb_id(row.get("pdb_id")) or id(row) in selected_row_ids
    ]
    logging.info(
        "Training PDB graph selection | mode=%s max_graphs_per_uniprot=%d groups=%d "
        "pdb_candidates=%d selected=%d",
        mode,
        max_graphs,
        len(groups),
        pdb_candidate_count,
        sum(1 for row, _ in selected if _norm_pdb_id(row.get("pdb_id"))),
    )
    return selected


def _norm_pdb_id(value: object) -> str:
    text = str(value or "").strip()
    return "" if text.lower() in {"", "nan", "none", "null"} else text


_CSV_ROWS_CACHE: dict[tuple[str, int], list[dict[str, str]]] = {}
_GRAPH_ROWS_CACHE: dict[tuple, list[tuple[dict[str, str], Path]]] = {}
_EXISTING_GRAPH_INDEX_CACHE: dict[tuple[str, int], tuple[set[str], dict[str, str]]] = {}


def _cached_read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    resolved = Path(path).resolve()
    cache_key = (str(resolved), int(resolved.stat().st_mtime_ns))
    cached = _CSV_ROWS_CACHE.get(cache_key)
    if cached is None:
        cached = read_csv_rows(resolved)
        _CSV_ROWS_CACHE[cache_key] = cached
    return cached


def _existing_graph_index(graph_dir: Path) -> tuple[set[str], dict[str, str]]:
    if not graph_dir.exists():
        return set(), {}
    resolved = graph_dir.resolve()
    cache_key = (str(resolved), int(resolved.stat().st_mtime_ns))
    cached = _EXISTING_GRAPH_INDEX_CACHE.get(cache_key)
    if cached is None:
        with os.scandir(resolved) as entries:
            names = {entry.name for entry in entries}
        lower_map = {name.lower(): name for name in names}
        cached = (names, lower_map)
        _EXISTING_GRAPH_INDEX_CACHE[cache_key] = cached
    return cached


def _existing_graph_names(graph_dir: Path) -> set[str]:
    return _existing_graph_index(graph_dir)[0]


def _graph_rows(config: dict, limit: int | None = None) -> list[tuple[dict[str, str], Path]]:
    csv_resolved = Path(config["datasets"]["train"]["csv"]).resolve()
    csv_path = str(csv_resolved)
    csv_mtime = int(csv_resolved.stat().st_mtime_ns) if csv_resolved.exists() else 0
    graph_dir = dataset_graph_dir(config, "train")
    graph_dir_exists = graph_dir.exists()
    graph_dir_mtime = int(graph_dir.resolve().stat().st_mtime_ns) if graph_dir_exists else 0
    selection = _pdb_graph_selection_config(config)
    cache_key = (
        csv_path,
        csv_mtime,
        str(graph_dir.resolve()) if graph_dir_exists else str(graph_dir),
        graph_dir_mtime,
        bool(selection.get("enabled", False)),
        str(selection.get("mode", "quality")),
        int(selection.get("max_graphs_per_uniprot", 1) or 1),
        str(selection.get("quality_cache_path") or ""),
        bool(selection.get("allow_network", False)),
    )
    graph_rows = _GRAPH_ROWS_CACHE.get(cache_key)
    if graph_rows is None:
        rows = _cached_read_csv_rows(config["datasets"]["train"]["csv"])
        existing_names, existing_lower_map = _existing_graph_index(graph_dir)
        graph_rows = []
        seen_paths: set[str] = set()
        for row in rows:
            graph_path = graph_path_for_row(
                config,
                "train",
                row,
                existing_names=existing_names,
                existing_lower_map=existing_lower_map,
            )
            if graph_path is None:
                continue
            graph_path_text = str(graph_path)
            if graph_path_text in seen_paths:
                continue
            if graph_path.name in existing_names:
                seen_paths.add(graph_path_text)
                graph_rows.append((row, graph_path))
        graph_rows = _select_pdb_graph_rows(config, graph_rows)
        _GRAPH_ROWS_CACHE[cache_key] = graph_rows
    if limit is not None:
        return graph_rows[:limit]
    return graph_rows



def _cached_splits_match_graph_rows(
    split_paths: dict[str, list[str]],
    graph_rows: list[tuple[dict[str, str], Path]],
) -> bool:
    split_sets = {name: set(split_paths.get(name, [])) for name in SPLIT_NAMES}
    if any(len(split_sets[name]) != len(split_paths.get(name, [])) for name in SPLIT_NAMES):
        return False
    if (split_sets["train"] & split_sets["val"]) or (split_sets["train"] & split_sets["test"]) or (split_sets["val"] & split_sets["test"]):
        return False
    expected = {str(path) for _, path in graph_rows}
    return set().union(*split_sets.values()) == expected


def _cluster_group_columns(cluster_column: str) -> list[str]:
    return list(dict.fromkeys((cluster_column, "homology_cluster", "sequence_cluster", "uniprot_id", "source_record_id")))


def _cluster_keys(row: dict[str, str], cluster_column: str) -> list[str]:
    keys: list[str] = []
    for key in _cluster_group_columns(cluster_column):
        value = row.get(key)
        if value is not None and str(value).strip() and str(value).strip().lower() not in {"nan", "none", "null"}:
            keys.append(f"{key}:{str(value).strip()}")
    return keys or [f"row:{id(row)}"]


def _connected_cluster_ids(
    graph_rows: list[tuple[dict[str, str], Path]],
    *,
    cluster_column: str,
) -> dict[str, str]:
    parents: dict[str, str] = {}
    first_path_by_key: dict[str, str] = {}

    def find(path: str) -> str:
        parents.setdefault(path, path)
        while parents[path] != path:
            parents[path] = parents[parents[path]]
            path = parents[path]
        return path

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    for row, graph_path in graph_rows:
        path = str(graph_path)
        find(path)
        for key in _cluster_keys(row, cluster_column):
            previous = first_path_by_key.setdefault(key, path)
            union(path, previous)
    return {path: find(path) for path in parents}


def _assign_cluster_splits(
    graph_rows: list[tuple[dict[str, str], Path]],
    *,
    cluster_column: str,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, list[str]]:
    path_clusters = _connected_cluster_ids(graph_rows, cluster_column=cluster_column)
    clusters: dict[str, list[str]] = defaultdict(list)
    for row, graph_path in graph_rows:
        path = str(graph_path)
        clusters[path_clusters[path]].append(path)

    items = list(clusters.items())
    rng = random.Random(seed)
    rng.shuffle(items)
    total = sum(len(paths) for _, paths in items)
    target = {
        "val": int(round(total * val_fraction)),
        "test": int(round(total * test_fraction)),
    }
    target["train"] = max(total - target["val"] - target["test"], 0)
    split_paths = {"train": [], "val": [], "test": []}

    # Greedy assignment keeps each homology cluster intact while tracking target sample counts.
    for _, paths in sorted(items, key=lambda item: len(item[1]), reverse=True):
        remaining = {key: target[key] - len(split_paths[key]) for key in split_paths}
        split = max(remaining, key=remaining.get)
        split_paths[split].extend(paths)

    for paths in split_paths.values():
        rng.shuffle(paths)
    return split_paths


def _closed_set_split_config(train_config: dict) -> dict[str, object]:
    raw_config = train_config.get("closed_set_split", {})
    if isinstance(raw_config, bool):
        raw: dict[str, object] = {}
        enabled = raw_config
    else:
        raw = raw_config if isinstance(raw_config, dict) else {}
        enabled = bool(raw.get("enabled", True))
    return {
        "enabled": enabled,
        "rebalance": bool(raw.get("rebalance", True)),
    }


def _ec_labels_for_row(row: dict[str, str]) -> set[ECLabel]:
    labels: set[ECLabel] = set()
    for parsed in parse_ec_list(_supervised_ec_value(row)):
        for level in LEVELS:
            label = getattr(parsed, level)
            if label:
                labels.add((level, label))
    return labels


def _supervised_ec_value(row: dict[str, str]) -> object:
    """Return the active positives while preserving raw EC metadata separately."""
    if "ec_numbers_supervised" in row:
        return row.get("ec_numbers_supervised")
    return row.get("ec_numbers")


def _build_ec_index(
    graph_rows: list[tuple[dict[str, str], Path]],
) -> tuple[Counter[ECLabel], dict[str, set[ECLabel]]]:
    supports: Counter[ECLabel] = Counter()
    graph_labels: dict[str, set[ECLabel]] = {}
    for row, graph_path in graph_rows:
        labels = _ec_labels_for_row(row)
        supports.update(labels)
        graph_labels[str(graph_path)] = labels
    return supports, graph_labels


def _build_cluster_index(
    graph_rows: list[tuple[dict[str, str], Path]],
    *,
    cluster_column: str,
) -> tuple[dict[str, list[str]], dict[str, set[ECLabel]], dict[str, str]]:
    path_clusters = _connected_cluster_ids(graph_rows, cluster_column=cluster_column)
    clusters: dict[str, list[str]] = defaultdict(list)
    cluster_labels: dict[str, set[ECLabel]] = defaultdict(set)
    for row, graph_path in graph_rows:
        path = str(graph_path)
        cluster = path_clusters[path]
        clusters[cluster].append(path)
        cluster_labels[cluster].update(_ec_labels_for_row(row))
    return dict(clusters), dict(cluster_labels), path_clusters


def _cluster_split_assignments(
    split_paths: dict[str, list[str]],
    path_clusters: dict[str, str],
) -> tuple[dict[str, str], set[str]]:
    assignments: dict[str, str] = {}
    overlaps: set[str] = set()
    for split in SPLIT_NAMES:
        for path in split_paths.get(split, []):
            cluster = path_clusters[path]
            previous = assignments.setdefault(cluster, split)
            if previous != split:
                overlaps.add(cluster)
    return assignments, overlaps


def _missing_train_ec_labels(
    split_sets: dict[str, set[str]],
    graph_labels: dict[str, set[ECLabel]],
) -> set[ECLabel]:
    train_labels = set().union(*(graph_labels.get(path, set()) for path in split_sets["train"]))
    evaluation_paths = split_sets["val"] | split_sets["test"]
    evaluation_labels = set().union(*(graph_labels.get(path, set()) for path in evaluation_paths))
    return evaluation_labels - train_labels


def _closed_set_level_summary(
    split_sets: dict[str, set[str]],
    graph_labels: dict[str, set[ECLabel]],
) -> dict[str, dict[str, int]]:
    labels_by_split = {
        split: set().union(*(graph_labels.get(path, set()) for path in split_sets[split]))
        for split in SPLIT_NAMES
    }
    return {
        level: {
            "train_labels": sum(label[0] == level for label in labels_by_split["train"]),
            "val_labels": sum(label[0] == level for label in labels_by_split["val"]),
            "test_labels": sum(label[0] == level for label in labels_by_split["test"]),
            "val_unseen_in_train": sum(label[0] == level for label in labels_by_split["val"] - labels_by_split["train"]),
            "test_unseen_in_train": sum(label[0] == level for label in labels_by_split["test"] - labels_by_split["train"]),
        }
        for level in LEVELS
    }


def _repair_train_ec_coverage(
    split_paths: dict[str, list[str]],
    graph_rows: list[tuple[dict[str, str], Path]],
    train_config: dict,
) -> tuple[dict[str, list[str]], dict[str, object]]:
    config = _closed_set_split_config(train_config)
    if not config["enabled"]:
        return split_paths, {"enabled": False}
    cluster_column = str(train_config.get("homology_cluster_column", "homology_cluster"))
    clusters, cluster_labels, path_clusters = _build_cluster_index(graph_rows, cluster_column=cluster_column)
    split_sets = {split: set(split_paths.get(split, [])) for split in SPLIT_NAMES}
    target_sizes = {split: len(split_paths.get(split, [])) for split in SPLIT_NAMES}
    cluster_split, overlaps = _cluster_split_assignments(split_paths, path_clusters)
    if overlaps:
        raise RuntimeError(f"Initial split contains {len(overlaps)} cross-split connected data cluster(s)")

    _, graph_labels = _build_ec_index(graph_rows)
    missing = _missing_train_ec_labels(split_sets, graph_labels)
    initial_missing = len(missing)
    moved_to_train: list[tuple[str, str]] = []
    while missing:
        candidates = [
            (
                -len(cluster_labels[cluster] & missing),
                len(clusters[cluster]),
                cluster,
                donor,
            )
            for cluster, donor in cluster_split.items()
            if donor != "train" and cluster_labels[cluster] & missing
        ]
        if not candidates:
            raise RuntimeError(f"Unable to move {len(missing)} evaluation EC label(s) into the training split")
        _, _, cluster, donor = min(candidates)
        for path in clusters[cluster]:
            split_sets[donor].remove(path)
            split_sets["train"].add(path)
        cluster_split[cluster] = "train"
        moved_to_train.append((cluster, donor))
        missing = _missing_train_ec_labels(split_sets, graph_labels)

    rebalanced: list[tuple[str, str]] = []
    if config["rebalance"]:
        train_cluster_counts: Counter[ECLabel] = Counter()
        for cluster, split in cluster_split.items():
            if split == "train":
                train_cluster_counts.update(cluster_labels[cluster])
        while True:
            current_penalty = sum(abs(len(split_sets[split]) - target_sizes[split]) for split in SPLIT_NAMES)
            best_move: tuple[int, int, str, str] | None = None
            for recipient in ("val", "test"):
                if len(split_sets[recipient]) >= target_sizes[recipient]:
                    continue
                for cluster, donor in cluster_split.items():
                    if donor != "train":
                        continue
                    labels = cluster_labels[cluster]
                    if any(train_cluster_counts[label] <= 1 for label in labels):
                        continue
                    cluster_size = len(clusters[cluster])
                    next_penalty = (
                        abs((len(split_sets["train"]) - cluster_size) - target_sizes["train"])
                        + abs((len(split_sets[recipient]) + cluster_size) - target_sizes[recipient])
                        + sum(
                            abs(len(split_sets[split]) - target_sizes[split])
                            for split in SPLIT_NAMES
                            if split not in {"train", recipient}
                        )
                    )
                    score = (next_penalty, cluster_size, cluster, recipient)
                    if next_penalty < current_penalty and (best_move is None or score < best_move):
                        best_move = score
            if best_move is None:
                break
            _, _, cluster, recipient = best_move
            for path in clusters[cluster]:
                split_sets["train"].remove(path)
                split_sets[recipient].add(path)
            cluster_split[cluster] = recipient
            train_cluster_counts.subtract(cluster_labels[cluster])
            rebalanced.append((cluster, recipient))

    rng = random.Random(int(train_config.get("seed", 42)))
    repaired = {split: list(split_sets[split]) for split in SPLIT_NAMES}
    for paths in repaired.values():
        rng.shuffle(paths)
    _, overlaps = _cluster_split_assignments(repaired, path_clusters)
    missing = _missing_train_ec_labels(split_sets, graph_labels)
    if overlaps or missing:
        raise RuntimeError("Closed-set split repair failed to preserve cluster isolation and train EC coverage")
    return repaired, {
        "enabled": True,
        "cluster_column": cluster_column,
        "group_columns": _cluster_group_columns(cluster_column),
        "initial_unseen_evaluation_labels": initial_missing,
        "moved_clusters_to_train": len(moved_to_train),
        "rebalanced_clusters": len(rebalanced),
        "cross_split_cluster_count": 0,
        "remaining_unseen_evaluation_labels": 0,
        "level_summary": _closed_set_level_summary(split_sets, graph_labels),
    }


def _closed_set_coverage_satisfied(
    split_paths: dict[str, list[str]],
    graph_rows: list[tuple[dict[str, str], Path]],
    train_config: dict,
) -> tuple[bool, dict[str, object]]:
    config = _closed_set_split_config(train_config)
    if not config["enabled"]:
        return True, {"enabled": False}
    cluster_column = str(train_config.get("homology_cluster_column", "homology_cluster"))
    _, _, path_clusters = _build_cluster_index(graph_rows, cluster_column=cluster_column)
    _, graph_labels = _build_ec_index(graph_rows)
    split_sets = {split: set(split_paths.get(split, [])) for split in SPLIT_NAMES}
    _, overlaps = _cluster_split_assignments(split_paths, path_clusters)
    missing = _missing_train_ec_labels(split_sets, graph_labels)
    summary = {
        "enabled": True,
        "cluster_column": cluster_column,
        "group_columns": _cluster_group_columns(cluster_column),
        "cross_split_cluster_count": len(overlaps),
        "unseen_evaluation_label_count": len(missing),
        "level_summary": _closed_set_level_summary(split_sets, graph_labels),
    }
    return not overlaps and not missing, summary


def _assign_csv_column_splits(
    graph_rows: list[tuple[dict[str, str], Path]],
    *,
    split_column: str = "split",
) -> dict[str, list[str]]:
    split_paths: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    invalid_rows: list[tuple[str, object]] = []
    for row, graph_path in graph_rows:
        raw_value = row.get(split_column)
        if raw_value is None or not str(raw_value).strip():
            raw_value = row.get("split")
        split_name = normalize_split_name(raw_value)
        if split_name not in split_paths:
            invalid_rows.append((str(graph_path), raw_value))
            continue
        split_paths[split_name].append(str(graph_path))
    if invalid_rows:
        raise ValueError(
            f"CSV split column {split_column!r} has {len(invalid_rows)} row(s) with missing or "
            f"unsupported split values (expected train/val/test); sample: {invalid_rows[:5]}"
        )
    return split_paths


def _use_csv_column_splits(
    graph_rows: list[tuple[dict[str, str], Path]],
    train_config: dict,
) -> tuple[bool, str]:
    strategy = str(train_config.get("split_strategy", "homology")).strip().lower()
    split_column = str(train_config.get("split_column", "split")).strip() or "split"
    if strategy in {"csv", "csv_column", "predefined", "column"}:
        return True, split_column
    if strategy == "auto" and graph_rows:
        seen_splits: set[str] = set()
        for row, _ in graph_rows:
            raw_value = row.get(split_column)
            if raw_value is None or not str(raw_value).strip():
                raw_value = row.get("split")
            split_name = normalize_split_name(raw_value)
            if split_name not in SPLIT_NAMES:
                return False, split_column
            seen_splits.add(split_name)
        if all(name in seen_splits for name in SPLIT_NAMES):
            return True, split_column
    return False, split_column


def load_or_create_splits(config: dict, limit: int | None = None) -> dict[str, list[str]]:
    train_config = config.get("train", {}) or {}
    split_dir = Path(config["storage"]["split_dir"])
    split_dir.mkdir(parents=True, exist_ok=True)
    split_files = {name: split_dir / f"{name}_graphs.txt" for name in ("train", "val", "test")}
    force_resplit = bool(train_config.get("force_resplit", False))
    graph_rows: list[tuple[dict[str, str], Path]] | None = None

    if limit is None and not force_resplit and all(path.exists() for path in split_files.values()):
        loaded = {name: _read_lines(path) for name, path in split_files.items()}
        if all(loaded.values()):
            graph_dir = dataset_graph_dir(config, "train")
            existing_names = _existing_graph_names(graph_dir)
            graph_dir_str = str(graph_dir)
            all_exist = all(
                (Path(path).name in existing_names)
                if str(Path(path).parent) == graph_dir_str
                else Path(path).exists()
                for paths in loaded.values()
                for path in paths
            )
            if all_exist:
                graph_rows = _graph_rows(config, limit=limit)
                use_csv_splits, split_column = _use_csv_column_splits(graph_rows, train_config)
                if not _cached_splits_match_graph_rows(loaded, graph_rows):
                    logging.info("Existing split files are stale relative to the current graph-backed CSV rows; regenerating splits.")
                elif use_csv_splits:
                    expected_csv_splits = _assign_csv_column_splits(graph_rows, split_column=split_column)
                    if all(set(loaded[name]) == set(expected_csv_splits[name]) for name in SPLIT_NAMES):
                        return loaded
                    logging.info("Existing split files do not match the CSV split column; regenerating splits.")
                else:
                    closed_set_ok, closed_set_summary = _closed_set_coverage_satisfied(loaded, graph_rows, train_config)
                    if closed_set_ok:
                        return loaded
                    logging.info("Existing split files are not strict closed-set splits; regenerating: %s", closed_set_summary)

    if graph_rows is None:
        graph_rows = _graph_rows(config, limit=limit)
    if not graph_rows:
        raise RuntimeError(
            f"No prepared training graphs found in {dataset_graph_dir(config, 'train')} "
            f"for {config['datasets']['train']['csv']}."
        )

    use_csv_splits, split_column = _use_csv_column_splits(graph_rows, train_config)
    if use_csv_splits:
        split_paths = _assign_csv_column_splits(graph_rows, split_column=split_column)
        closed_set_ok, closed_set_audit = _closed_set_coverage_satisfied(split_paths, graph_rows, train_config)
        logging.info(
            "Loaded predefined CSV splits | column=%s counts=%s closed_set_ok=%s",
            split_column,
            {name: len(paths) for name, paths in split_paths.items()},
            closed_set_ok,
        )
        if limit is None:
            for name, paths in split_paths.items():
                _write_lines(split_files[name], paths)
            write_json(
                split_dir / "split_summary.json",
                {
                    "strategy": "csv_column",
                    "split_column": split_column,
                    "csv": str(Path(config["datasets"]["train"]["csv"]).resolve()),
                    "counts": {name: len(paths) for name, paths in split_paths.items()},
                    "cluster_column": str(train_config.get("homology_cluster_column", "homology_cluster")),
                    "seed": int(train_config.get("seed", 42)),
                    "closed_set_audit": closed_set_audit,
                },
            )
        return split_paths

    split_paths = _assign_cluster_splits(
        graph_rows,
        cluster_column=str(train_config.get("homology_cluster_column", "homology_cluster")),
        val_fraction=float(train_config.get("val_fraction", 0.1)),
        test_fraction=float(train_config.get("test_fraction", 0.1)),
        seed=int(train_config.get("seed", 42)),
    )
    split_paths, closed_set_summary = _repair_train_ec_coverage(split_paths, graph_rows, train_config)
    if limit is None:
        for name, paths in split_paths.items():
            _write_lines(split_files[name], paths)
        write_json(
            split_dir / "split_summary.json",
            {
                "strategy": "connected_closed_set",
                "counts": {name: len(paths) for name, paths in split_paths.items()},
                "cluster_column": str(train_config.get("homology_cluster_column", "homology_cluster")),
                "group_columns": _cluster_group_columns(str(train_config.get("homology_cluster_column", "homology_cluster"))),
                "seed": int(train_config.get("seed", 42)),
                "closed_set_split": closed_set_summary,
            },
        )
    return split_paths


def _load_label_maps(config: dict) -> tuple[dict[str, dict[str, int]], dict[str, list[tuple[int, int]]]]:
    label_dir = Path(config["storage"]["label_map_dir"])
    label_path = label_dir / "ec_label_maps.json"
    parent_path = label_dir / "parent_child_maps.json"
    if label_path.exists() and parent_path.exists():
        label_maps = _load_json(label_path)
        parent_child_maps = _load_json(parent_path)
        return label_maps, parent_child_maps
    label_maps, parent_child_maps = build_current_label_maps(config)
    save_label_maps(config, label_maps, parent_child_maps)
    return label_maps, parent_child_maps


def _label_supports_from_csv(
    config: dict,
    label_maps: dict[str, dict[str, int]],
    graph_paths: Iterable[str] | None = None,
) -> dict[str, np.ndarray]:
    supports = {level: np.zeros(len(label_maps[level]), dtype=np.float64) for level in LEVELS}
    selected_paths = set(graph_paths) if graph_paths is not None else None
    for row, graph_path in _graph_rows(config):
        if selected_paths is not None and str(graph_path) not in selected_paths:
            continue
        encoded = encode_ec_values(_supervised_ec_value(row), label_maps)
        for level in LEVELS:
            supports[level] += encoded[level].detach().cpu().numpy()
    return supports


def _class_balanced_pos_weights(
    class_supports: dict[str, np.ndarray] | None,
    loss_config: dict,
) -> dict[str, torch.Tensor] | None:
    mode = str(loss_config.get("class_balance", "none")).lower()
    if class_supports is None or mode in {"", "none", "false", "off"}:
        return None
    beta = float(loss_config.get("class_balance_beta", 0.9999))
    power = float(loss_config.get("class_balance_power", 1.0))
    min_weight = float(loss_config.get("class_balance_min_weight", 0.25))
    max_weight = float(loss_config.get("class_balance_max_weight", loss_config.get("pos_weight_max", 20.0)))
    pos_weights: dict[str, torch.Tensor] = {}
    for level, support_values in class_supports.items():
        support = np.asarray(support_values, dtype=np.float64)
        positive = support > 0
        weights = np.ones_like(support, dtype=np.float64)
        if mode in {"effective_number", "effective", "true"}:
            clipped_support = np.maximum(support, 1.0)
            weights = (1.0 - beta) / np.maximum(1.0 - np.power(beta, clipped_support), 1e-12)
            if positive.any():
                weights = weights / max(float(weights[positive].mean()), 1e-12)
            weights[~positive] = 0.0
        elif mode in {"inverse", "inverse_support"}:
            weights = 1.0 / np.maximum(support, 1.0)
            if positive.any():
                weights = weights / max(float(weights[positive].mean()), 1e-12)
            weights[~positive] = 0.0
        else:
            raise ValueError(f"Unsupported loss.class_balance mode: {mode}")
        weights = np.power(weights, power)
        weights = np.clip(weights, min_weight, max_weight)
        weights[~positive] = 0.0
        pos_weights[level] = torch.as_tensor(weights, dtype=torch.float32)
    return pos_weights


def _tail_sampler_config(train_config: dict) -> dict[str, object]:
    raw = train_config.get("tail_sampler", {})
    if isinstance(raw, bool):
        return {"enabled": raw}
    if not isinstance(raw, dict):
        return {"enabled": False}
    return raw


def _cluster_sampler_config(train_config: dict) -> dict[str, object]:
    raw = train_config.get("cluster_sampler", {})
    if isinstance(raw, bool):
        return {"enabled": raw}
    if not isinstance(raw, dict):
        return {"enabled": False}
    return raw


def _cluster_sample_weights(paths: list[str], config: dict, train_config: dict) -> torch.Tensor | None:
    """Compute homology-cluster inverse-power sample weights strictly on training paths."""
    sampler_config = _cluster_sampler_config(train_config)
    if not bool(sampler_config.get("enabled", False)):
        return None
    cluster_col = str(train_config.get("homology_cluster_column", "homology_cluster") or "homology_cluster")
    selected_paths = {str(path) for path in paths}
    path_cluster: dict[str, str] = {}
    cluster_counts: Counter[str] = Counter()
    for row, graph_path in _graph_rows(config):
        graph_path_text = str(graph_path)
        if graph_path_text not in selected_paths or graph_path_text in path_cluster:
            continue
        raw_cid = row.get(cluster_col) or row.get("homology_cluster") or ""
        cid = str(raw_cid).strip()
        if not cid or cid.lower() in {"nan", "none", "null"}:
            cid = f"__singleton__:{graph_path_text}"
        path_cluster[graph_path_text] = cid
        cluster_counts[cid] += 1
    if not cluster_counts:
        return None

    power = float(sampler_config.get("power", 0.5))
    min_weight = float(sampler_config.get("min_weight", 0.25))
    max_weight = float(sampler_config.get("max_weight", 4.0))
    raw_weights = np.array(
        [
            float(max(cluster_counts.get(path_cluster.get(str(path), ""), 1), 1)) ** (-power)
            for path in paths
        ],
        dtype=np.float64,
    )
    mean_w = float(raw_weights.mean()) if raw_weights.size else 1.0
    if mean_w > 0.0:
        raw_weights = raw_weights / mean_w
    weights = np.clip(raw_weights, min_weight, max_weight)
    return torch.as_tensor(weights, dtype=torch.double)


def _node_feature_mask_config(train_config: dict) -> dict[str, object]:
    augmentation = train_config.get("data_augmentation", {})
    if not isinstance(augmentation, dict):
        return {"enabled": False}
    raw = augmentation.get("node_feature_mask", {})
    if isinstance(raw, bool):
        return {"enabled": raw}
    if not isinstance(raw, dict):
        return {"enabled": False}
    return raw


def _tail_sample_weights(paths: list[str], config: dict, train_config: dict) -> torch.Tensor | None:
    sampler_config = _tail_sampler_config(train_config)
    if not bool(sampler_config.get("enabled", False)):
        return None
    level = str(sampler_config.get("level", "ec4"))
    if level not in LEVELS:
        raise ValueError(f"train.tail_sampler.level must be one of {LEVELS}, got {level!r}")
    selected_paths = {str(path) for path in paths}
    path_labels: dict[str, set[str]] = {}
    support: Counter[str] = Counter()
    for row, graph_path in _graph_rows(config):
        graph_path_text = str(graph_path)
        if graph_path_text not in selected_paths:
            continue
        labels = {
            label
            for parsed in parse_ec_list(_supervised_ec_value(row))
            for label in [getattr(parsed, level)]
            if label is not None
        }
        path_labels[graph_path_text] = labels
        support.update(labels)
    if not support:
        return None

    tail_max_support = max(int(sampler_config.get("tail_max_support", 10)), 1)
    power = float(sampler_config.get("power", 0.5))
    base_weight = float(sampler_config.get("base_weight", 1.0))
    tail_min_weight = float(sampler_config.get("tail_min_weight", base_weight))
    empty_weight = float(sampler_config.get("empty_weight", 0.35))
    min_weight = float(sampler_config.get("min_weight", 0.25))
    max_weight = float(sampler_config.get("max_weight", 5.0))
    weights: list[float] = []
    for path in paths:
        labels = path_labels.get(str(path), set())
        if not labels:
            weight = empty_weight
        else:
            weight = base_weight
            for label in labels:
                label_support = max(int(support[label]), 1)
                if label_support <= tail_max_support:
                    rarity_multiplier = (tail_max_support / label_support) ** power
                    weight = max(weight, tail_min_weight * rarity_multiplier)
        weights.append(float(np.clip(weight, min_weight, max_weight)))
    return torch.as_tensor(weights, dtype=torch.double)


def _metric_config(config: dict) -> dict[str, object]:
    train_config = config.get("train", {}) or {}
    metric_config = config.get("metrics", {}) or {}
    return {
        "threshold": float(metric_config.get("threshold", 0.5)),
        "threshold_mode": str(metric_config.get("threshold_mode", train_config.get("threshold_mode", "fixed"))).lower(),
        "core_threshold_mode": str(
            metric_config.get("core_threshold_mode", metric_config.get("threshold_mode", train_config.get("threshold_mode", "fixed")))
        ).lower(),
        "threshold_steps": int(metric_config.get("threshold_steps", metric_config.get("fmax_steps", 101))),
        "threshold_min": float(metric_config.get("threshold_min", 0.0)),
        "threshold_max": float(metric_config.get("threshold_max", 1.0)),
        "threshold_calibration_fraction": float(metric_config.get("threshold_calibration_fraction", 0.0)),
        "core_threshold_calibration_fraction": float(
            metric_config.get("core_threshold_calibration_fraction", metric_config.get("threshold_calibration_fraction", 0.0))
        ),
        "threshold_unseen_fallback": str(metric_config.get("threshold_unseen_fallback", "one")).lower(),
        "threshold_fbeta": float(metric_config.get("threshold_fbeta", 1.0)),
        "threshold_low_fbeta": float(metric_config.get("threshold_low_fbeta", metric_config.get("threshold_fbeta", 1.0))),
        "threshold_high_fbeta": float(metric_config.get("threshold_high_fbeta", metric_config.get("threshold_fbeta", 1.0))),
        "core_threshold_cv_folds": int(metric_config.get("core_threshold_cv_folds", 0)),
        "threshold_calibration_seed": int(metric_config.get("threshold_calibration_seed", train_config.get("seed", 42))),
        "hierarchy_postprocess": str(metric_config.get("hierarchy_postprocess", "none")).lower(),
        "hierarchy_fallback_top1_ec1": bool(metric_config.get("hierarchy_fallback_top1_ec1", False)),
        "hierarchy_fallback_margin_ratio": float(metric_config.get("hierarchy_fallback_margin_ratio", 0.0)),
        "hierarchy_fallback_min_prob": float(metric_config.get("hierarchy_fallback_min_prob", 0.0)),
        "hierarchy_fallback_min_prob_ratio": float(metric_config.get("hierarchy_fallback_min_prob_ratio", 0.0)),
        "joint_threshold_optimization": bool(metric_config.get("joint_threshold_optimization", False)),
        "joint_threshold_ec4_weight": float(metric_config.get("joint_threshold_ec4_weight", 0.5)),
        "joint_threshold_rounds": int(metric_config.get("joint_threshold_rounds", 2)),
        "topk": [int(value) for value in metric_config.get("topk", [1, 3, 5, 10])],
        "fmax_steps": int(metric_config.get("fmax_steps", 101)),
        "calibration_bins": int(metric_config.get("calibration_bins", 15)),
        "frequency_bucket_schema": str(metric_config.get("frequency_bucket_schema", "low_high_v1")),
        "low_max_support": int(metric_config.get("low_max_support", 50)),
        "bootstrap_resamples": int(metric_config.get("bootstrap_resamples", 0)),
        "bootstrap_seed": int(metric_config.get("bootstrap_seed", train_config.get("seed", 42))),
        "async": bool(metric_config.get("async", False)),
        "profile": str(metric_config.get("profile", "full")).strip().lower(),
        "progress": metric_config.get("progress", True),
        "full_interval": int(metric_config.get("full_interval", metric_config.get("interval", 1))),
        "full_first_epoch": bool(metric_config.get("full_first_epoch", True)),
        "full_after_training_best": bool(metric_config.get("full_after_training_best", True)),
        "async_workers": int(metric_config.get("async_workers", 2)),
        "max_pending": int(metric_config.get("max_pending", 8)),
        "cache_compressed": bool(metric_config.get("cache_compressed", False)),
        "keep_prediction_cache": bool(metric_config.get("keep_prediction_cache", False)),
        "keep_epoch_checkpoints": bool(metric_config.get("keep_epoch_checkpoints", False)),
        "recover_pending_on_start": bool(metric_config.get("recover_pending_on_start", False)),
        "suppress_sklearn_warnings": bool(metric_config.get("suppress_sklearn_warnings", True)),
        "core_levels": metric_config.get("core_levels", ["ec4"]),
        "core_selection_score_weights": metric_config.get("core_selection_score_weights"),
    }


def _validate_label_shapes(graph_paths: list[str], label_maps: dict[str, dict[str, int]], max_checks: int = 256) -> None:
    for graph_path in graph_paths[:max_checks]:
        data = torch.load(graph_path, map_location="cpu", weights_only=False)
        for level in LEVELS:
            target = getattr(data, f"y_{level}", None)
            expected = len(label_maps[level])
            if target is None or int(target.numel()) != expected:
                raise RuntimeError(
                    f"{graph_path} has y_{level} size "
                    f"{None if target is None else int(target.numel())}, expected {expected}. "
                    "Run scripts/repair_graph_labels.py before training."
                )


def _make_model(
    config: dict,
    label_maps: dict[str, dict[str, int]],
    parent_child_maps: dict[str, list[tuple[int, int]]] | None = None,
) -> torch.nn.Module:
    model_config = config.get("model", {}) or {}
    model_type = str(model_config.get("type", "catree")).strip().lower()
    if model_type and model_type != "catree":
        logging.debug("Normalizing legacy model.type=%r to 'catree'", model_type)
    class_counts = {level: len(label_maps[level]) for level in LEVELS}
    graph_config = config.get("graph", {}) or {}
    edge_hidden_raw = model_config.get("edge_hidden_dim", 64)
    edge_hidden_dim = None if edge_hidden_raw in {None, 0, "0", False, "none"} else int(edge_hidden_raw)
    layer_scale_raw = model_config.get("layer_scale_init", 0.2)
    layer_scale_init = None if layer_scale_raw in {None, False, "none"} else float(layer_scale_raw)
    parent_grad_scale_raw = model_config.get("parent_grad_scale", 0.2)
    parent_grad_scale = 0.2 if parent_grad_scale_raw in {None, "none"} else float(parent_grad_scale_raw)
    return CaTree(
        input_dim=int(model_config.get("input_dim", config.get("esm", {}).get("embedding_dim", 1536))),
        hidden_dim=int(model_config.get("hidden_dim", 512)),
        num_classes=class_counts,
        num_layers=int(model_config.get("num_layers", 4)),
        heads=int(model_config.get("heads", 8)),
        dropout=float(model_config.get("dropout", 0.25)),
        use_gnn=bool(model_config.get("use_gnn", True)),
        use_edge_encoder=bool(model_config.get("use_edge_encoder", True)),
        edge_rbf_dim=int(model_config.get("edge_rbf_dim", 16)),
        edge_hidden_dim=edge_hidden_dim,
        edge_cutoff=float(graph_config.get("cutoff", 10.0)),
        use_edge_cosine_cutoff=bool(model_config.get("use_edge_cosine_cutoff", True)),
        use_edge_inv_distance=bool(model_config.get("use_edge_inv_distance", True)),
        use_edge_seq_sep=bool(model_config.get("use_edge_seq_sep", False)),
        use_node_contact_degree=bool(model_config.get("use_node_contact_degree", False)),
        node_contact_gate_init=float(model_config.get("node_contact_gate_init", 0.1)),
        norm_type=str(model_config.get("norm_type", "layernorm")),
        pre_norm=bool(model_config.get("pre_norm", True)),
        use_ffn=bool(model_config.get("use_ffn", True)),
        ffn_ratio=float(model_config.get("ffn_ratio", 1.5)),
        layer_scale_init=layer_scale_init,
        add_self_loops=bool(model_config.get("add_self_loops", False)),
        drop_path_rate=float(model_config.get("drop_path_rate", 0.0)),
        edge_drop_rate=float(model_config.get("edge_drop_rate", 0.0)),
        input_dropout=float(model_config.get("input_dropout", 0.1)),
        use_input_prenorm=bool(model_config.get("use_input_prenorm", False)),
        use_residue_microenvironment_encoding=bool(
            model_config.get("use_residue_microenvironment_encoding", True)
        ),
        include_input_in_microenvironment=bool(
            model_config.get("include_input_in_microenvironment", True)
        ),
        pooling_type=str(model_config.get("pooling_type", "multi_head")),
        pool_heads=int(model_config.get("pool_heads", 8)),
        include_mean_pool=bool(model_config.get("include_mean_pool", True)),
        include_max_pool=bool(model_config.get("include_max_pool", False)),
        use_level_specific_readout=bool(model_config.get("use_level_specific_readout", True)),
        residual_mean_fusion=bool(model_config.get("residual_mean_fusion", False)),
        attn_pool_gate_init=float(model_config.get("attn_pool_gate_init", 0.1)),
        level_delta_pre_norm=bool(model_config.get("level_delta_pre_norm", True)),
        use_global_esm_residual=bool(model_config.get("use_global_esm_residual", True)),
        use_tree_label_propagation=bool(model_config.get("use_tree_label_propagation", True)),
        use_hierarchical_reaction_conditioning=bool(
            model_config.get("use_hierarchical_reaction_conditioning", True)
        ),
        hierarchical_reaction_conditioning_mode=str(
            model_config.get("hierarchical_reaction_conditioning_mode", "film_residual")
        ),
        hierarchical_reaction_gate_init=float(
            model_config.get("hierarchical_reaction_gate_init", 0.1)
        ),
        parent_context_topk=int(model_config.get("parent_context_topk", 8)),
        parent_context_power=float(model_config.get("parent_context_power", 2.0)),
        use_conditional_hierarchy=bool(model_config.get("use_conditional_hierarchy", True)),
        conditional_hierarchy_mode=str(
            model_config.get("conditional_hierarchy_mode", "hard_product")
        ),
        label_embed_dim=int(model_config.get("label_embed_dim", 256)),
        num_query_prototypes=int(model_config.get("num_query_prototypes", 4)),
        query_proto_temp=float(model_config.get("query_proto_temp", 8.0)),
        logit_scale_init=float(model_config.get("logit_scale_init", 10.0)),
        parent_grad_scale=parent_grad_scale,
        conditional_hierarchy_power=model_config.get("conditional_hierarchy_power", 1.0),
        learnable_hierarchy_power=bool(model_config.get("learnable_hierarchy_power", False)),
        use_contrastive_head=bool(model_config.get("use_contrastive_head", False)),
        contrastive_dim=int(model_config.get("contrastive_dim", 256)),
        parent_child_maps=parent_child_maps,
    )


def _configure_trainable_parameters(
    model: torch.nn.Module,
    patterns: Iterable[str] | None,
) -> dict[str, object]:
    wrapped = getattr(model, "module", model)
    selected_patterns = tuple(str(pattern) for pattern in (patterns or []) if str(pattern).strip())
    trainable_names: list[str] = []
    frozen_names: list[str] = []
    for name, parameter in wrapped.named_parameters():
        trainable = not selected_patterns or any(fnmatch.fnmatchcase(name, pattern) for pattern in selected_patterns)
        parameter.requires_grad_(trainable)
        (trainable_names if trainable else frozen_names).append(name)
    if not trainable_names:
        raise ValueError(f"train.trainable_parameter_patterns matched no parameters: {selected_patterns}")
    trainable_count = sum(parameter.numel() for parameter in wrapped.parameters() if parameter.requires_grad)
    total_count = sum(parameter.numel() for parameter in wrapped.parameters())
    return {
        "patterns": selected_patterns,
        "trainable_names": trainable_names,
        "frozen_names": frozen_names,
        "trainable_count": int(trainable_count),
        "frozen_count": int(total_count - trainable_count),
        "total_count": int(total_count),
    }


def _make_loss(
    config: dict,
    parent_child_maps: dict[str, list[tuple[int, int]]],
    class_supports: dict[str, np.ndarray] | None = None,
    train_sample_count: int = 0,
    num_classes: dict[str, int] | None = None,
) -> HierarchicalECLoss:
    loss_config = config.get("loss", {}) or {}
    pos_weights = _class_balanced_pos_weights(class_supports, loss_config)
    return HierarchicalECLoss(
        ec_level_weights=loss_config.get("ec_level_weights"),
        focal_gamma=float(loss_config.get("focal_gamma", 2.0)),
        pos_weights=pos_weights,
        hierarchy_weight=float(loss_config.get("hierarchy_consistency_weight", 0.0)),
        parent_child_maps=parent_child_maps,
        ignore_empty_label_levels=sorted(
            {"ec2", "ec3", "ec4"}
            | {str(level) for level in loss_config.get("ignore_empty_label_levels", [])}
        ),
        single_label_auxiliary_weight=float(loss_config.get("single_label_auxiliary_weight", 0.0)),
        single_label_auxiliary_levels=loss_config.get("single_label_auxiliary_levels", []),
        single_label_auxiliary_class_weight=bool(loss_config.get("single_label_auxiliary_class_weight", True)),
        conditional_hierarchy_weight=float(loss_config.get("conditional_hierarchy_weight", 0.0)),
        conditional_loss_type=str(loss_config.get("conditional_loss_type", "asymmetric")),
        conditional_use_level_weights=bool(loss_config.get("conditional_use_level_weights", False)),
        within_parent_sibling_weight=float(loss_config.get("within_parent_sibling_weight", 0.0)),
        within_parent_sibling_margin=float(loss_config.get("within_parent_sibling_margin", 0.0)),
        attention_entropy_weight=float(loss_config.get("attention_entropy_weight", 0.0)),
        contrastive_weight=float(loss_config.get("contrastive_weight", 0.0)),
        contrastive_temperature=float(loss_config.get("contrastive_temperature", 0.1)),
        contrastive_ec3_weight=float(loss_config.get("contrastive_ec3_weight", 0.4)),
        contrastive_ec4_weight=float(loss_config.get("contrastive_ec4_weight", 1.0)),
        primary_loss=str(loss_config.get("primary_loss", "focal_bce")),
        class_supports=class_supports,
        train_sample_count=train_sample_count,
        db_rebalance_alpha=float(loss_config.get("db_rebalance_alpha", 0.1)),
        db_rebalance_beta=float(loss_config.get("db_rebalance_beta", 10.0)),
        db_rebalance_gamma=float(loss_config.get("db_rebalance_gamma", 0.2)),
        db_negative_scale=float(loss_config.get("db_negative_scale", 2.0)),
        db_init_bias_scale=float(loss_config.get("db_init_bias_scale", 0.05)),
        asl_gamma_pos=float(loss_config.get("asl_gamma_pos", 0.0)),
        asl_gamma_neg=float(loss_config.get("asl_gamma_neg", 2.0)),
        asl_clip=float(loss_config.get("asl_clip", 0.05)),
        num_classes=num_classes,
    )


def _make_loader(
    paths: list[str],
    config: dict,
    *,
    shuffle: bool,
    distributed: DistributedContext,
    distributed_train: bool = False,
    distributed_eval: bool = False,
    batch_size_override: int | None = None,
    class_supports: dict[str, np.ndarray] | None = None,
    label_maps: dict[str, dict[str, int]] | None = None,
    dataset_name: str | None = None,
) -> tuple[DataLoader, DistributedSampler | None]:
    if DataLoader is None:
        raise RuntimeError("torch_geometric is required for training")
    train_config = config.get("train", {}) or {}
    node_mask_config = _node_feature_mask_config(train_config)
    node_mask_support = None
    node_mask_active = False
    if distributed_train and shuffle and bool(node_mask_config.get("enabled", False)):
        node_mask_scope = str(node_mask_config.get("scope", "tail")).strip().lower()
        node_mask_active = True
        if node_mask_scope == "all":
            if distributed.is_main:
                logging.info(
                    "Using all-sample node feature masking | mask_ratio=%.3f probability=%.3f fill=%s",
                    float(node_mask_config.get("mask_ratio", 0.1)),
                    float(node_mask_config.get("apply_probability", 1.0)),
                    str(node_mask_config.get("fill_value", "zero")),
                )
        else:
            level = str(node_mask_config.get("level", "ec4"))
            if not class_supports or level not in class_supports:
                raise ValueError(f"Node feature masking requires class supports for level {level!r}")
            node_mask_support = class_supports[level]
            if distributed.is_main:
                support = np.asarray(node_mask_support)
                tail_max_support = max(int(node_mask_config.get("tail_max_support", 10)), 1)
                logging.info(
                    "Using tail-directed node feature masking | level=%s tail_classes=%s "
                    "mask_ratio=%.3f probability=%.3f fill=%s",
                    level,
                    int(((support > 0) & (support <= tail_max_support)).sum()),
                    float(node_mask_config.get("mask_ratio", 0.1)),
                    float(node_mask_config.get("apply_probability", 1.0)),
                    str(node_mask_config.get("fill_value", "zero")),
                )
    effective_paths = (
        paths[distributed.rank :: distributed.world_size]
        if (distributed_eval and distributed.enabled and distributed.world_size > 1)
        else paths
    )
    dynamic_label_encoding = bool(train_config.get("dynamic_label_encoding", False))
    ec_values_by_path: dict[str, str] = {}
    ignored_ec_values_by_path: dict[str, str] = {}
    if dynamic_label_encoding:
        wanted_paths = {str(path) for path in effective_paths}
        labels_by_path: defaultdict[str, set[str]] = defaultdict(set)
        ignored_labels_by_path: defaultdict[str, set[str]] = defaultdict(set)
        datasets_cfg = config.get("datasets", {}) or {}
        if dataset_name is not None and dataset_name in datasets_cfg:
            dataset_items = [(dataset_name, datasets_cfg[dataset_name])]
        else:
            dataset_items = list(datasets_cfg.items())
        for ds_name, dataset_config in dataset_items:
            csv_path = dataset_config.get("csv")
            if not csv_path or not Path(csv_path).exists():
                continue
            existing_names, existing_lower_map = _existing_graph_index(dataset_graph_dir(config, ds_name))
            for row in _cached_read_csv_rows(csv_path):
                graph_path = graph_path_for_row(
                    config,
                    ds_name,
                    row,
                    existing_names=existing_names,
                    existing_lower_map=existing_lower_map,
                )
                path = str(graph_path) if graph_path is not None else ""
                if path in wanted_paths:
                    labels_by_path[path].update(split_ec_tokens(_supervised_ec_value(row)))
                    ignored_labels_by_path[path].update(split_ec_tokens(row.get("ec_numbers_ignored")))
        missing_paths = sorted(wanted_paths - set(labels_by_path))
        if missing_paths:
            raise RuntimeError(
                f"Dynamic label encoding could not map {len(missing_paths)} graph path(s) "
                f"to configured CSV rows; first missing path: {missing_paths[0]}"
            )
        ec_values_by_path = {
            path: ";".join(sorted(values)) for path, values in labels_by_path.items()
        }
        ignored_ec_values_by_path = {
            path: ";".join(sorted(ignored_labels_by_path.get(path, set())))
            for path in labels_by_path
        }
        if distributed.is_main:
            partial_count = sum(bool(value) for value in ignored_ec_values_by_path.values())
            logging.info(
                "Dynamic EC label encoding enabled for %s graph(s), including %s partial-supervision graph(s)",
                len(ec_values_by_path),
                partial_count,
            )
    dataset = ThinGraphDataset(
        effective_paths,
        node_feature_mask_config=node_mask_config if node_mask_active else None,
        node_feature_mask_support=node_mask_support,
        ignored_label_indices={
            level: sorted(
                int(index)
                for label, index in level_map.items()
                if "-" in str(label).split(".")
            )
            for level, level_map in (label_maps or {}).items()
        },
        ec_values_by_path=ec_values_by_path,
        ignored_ec_values_by_path=ignored_ec_values_by_path,
        label_maps=label_maps if dynamic_label_encoding else None,
        include_graph_path=bool(train_config.get("include_graph_path", False)),
    )
    weighted_sampler = None
    if distributed_train and shuffle:
        cluster_weights = _cluster_sample_weights(effective_paths, config, train_config)
        tail_weights = _tail_sample_weights(effective_paths, config, train_config)
        if cluster_weights is not None and tail_weights is not None:
            weights = cluster_weights * tail_weights
            sampler_desc = "cluster+tail"
            sampler_replacement = bool(
                _cluster_sampler_config(train_config).get(
                    "replacement", _tail_sampler_config(train_config).get("replacement", True)
                )
            )
        elif cluster_weights is not None:
            weights = cluster_weights
            sampler_desc = "homology_cluster"
            sampler_replacement = bool(_cluster_sampler_config(train_config).get("replacement", True))
        elif tail_weights is not None:
            weights = tail_weights
            sampler_desc = f"{_tail_sampler_config(train_config).get('level', 'ec4')}_tail"
            sampler_replacement = bool(_tail_sampler_config(train_config).get("replacement", True))
        else:
            weights = None
            sampler_desc = ""
            sampler_replacement = True
        if weights is not None:
            weighted_sampler = WeightedEpochSampler(
                weights,
                num_replicas=distributed.world_size if distributed.enabled else 1,
                rank=distributed.rank if distributed.enabled else 0,
                replacement=sampler_replacement,
                seed=int(train_config.get("seed", 42)),
            )
            if distributed.is_main:
                logging.info(
                    "Using %s weighted sampler | samples_per_rank=%s weight_range=%.3f..%.3f",
                    sampler_desc,
                    len(weighted_sampler),
                    float(weights.min().item()),
                    float(weights.max().item()),
                )
    sampler = weighted_sampler
    if sampler is None and distributed.enabled and distributed_train:
        sampler = DistributedSampler(
            dataset,
            num_replicas=distributed.world_size,
            rank=distributed.rank,
            shuffle=shuffle,
            drop_last=bool(train_config.get("distributed_drop_last", False)),
        )
    num_workers = int(train_config.get("num_workers", 4))
    batch_size = int(batch_size_override or train_config.get("batch_size", 32))
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle if sampler is None else False,
        "sampler": sampler,
        "num_workers": num_workers,
        "pin_memory": bool(train_config.get("pin_memory", torch.cuda.is_available())),
        "persistent_workers": bool(train_config.get("persistent_workers", False)) and num_workers > 0 and distributed_train,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = int(train_config.get("prefetch_factor", 2))
    return DataLoader(dataset, **loader_kwargs), sampler


def _batch_tensor_size(batch, name: str, dim: int | None = None) -> int:
    value = getattr(batch, name, None)
    if value is None or not hasattr(value, "size"):
        return 0
    if dim is None:
        return int(value.numel())
    if value.dim() <= dim:
        return 0
    return int(value.size(dim))


def _batch_diagnostics(batch, device: torch.device, distributed: DistributedContext) -> dict[str, float]:
    augmentation_eligible = getattr(batch, "augmentation_eligible", None)
    augmentation_applied = getattr(batch, "augmentation_applied", None)
    augmentation_masked_nodes = getattr(batch, "augmentation_masked_nodes", None)
    local = torch.tensor(
        [
            float(getattr(batch, "num_graphs", 1)),
            float(getattr(batch, "num_nodes", 0) or _batch_tensor_size(batch, "x", 0)),
            float(_batch_tensor_size(batch, "edge_index", 1)),
            float(augmentation_eligible.sum().item()) if augmentation_eligible is not None else 0.0,
            float(augmentation_applied.sum().item()) if augmentation_applied is not None else 0.0,
            float(augmentation_masked_nodes.sum().item()) if augmentation_masked_nodes is not None else 0.0,
        ],
        dtype=torch.float64,
        device=device,
    )
    if not distributed.enabled:
        return {
            "graphs_avg": float(local[0].item()),
            "graphs_max": float(local[0].item()),
            "nodes_avg": float(local[1].item()),
            "nodes_max": float(local[1].item()),
            "edges_avg": float(local[2].item()),
            "edges_max": float(local[2].item()),
            "augmentation_eligible": float(local[3].item()),
            "augmentation_applied": float(local[4].item()),
            "augmentation_masked_nodes": float(local[5].item()),
        }
    summed = local.clone()
    maximum = local.clone()
    dist.all_reduce(summed, op=dist.ReduceOp.SUM)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    return {
        "graphs_avg": float(summed[0].item() / max(distributed.world_size, 1)),
        "graphs_max": float(maximum[0].item()),
        "nodes_avg": float(summed[1].item() / max(distributed.world_size, 1)),
        "nodes_max": float(maximum[1].item()),
        "edges_avg": float(summed[2].item() / max(distributed.world_size, 1)),
        "edges_max": float(maximum[2].item()),
        "augmentation_eligible": float(summed[3].item()),
        "augmentation_applied": float(summed[4].item()),
        "augmentation_masked_nodes": float(summed[5].item()),
    }


def _target_for(batch, level: str, shape: torch.Size, device: torch.device) -> torch.Tensor:
    target = getattr(batch, f"y_{level}")
    target = target.to(device=device, dtype=torch.float32)
    if target.dim() == 1:
        target = target.view(shape)
    return target


def _make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


class ParameterNormGuard:
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        patterns: Iterable[str],
        max_growth_factor: float,
    ):
        self.patterns = tuple(str(pattern) for pattern in patterns)
        self.max_growth_factor = float(max_growth_factor)
        if self.max_growth_factor <= 1.0:
            raise ValueError("parameter_norm_guard.max_growth_factor must be greater than 1")
        wrapped = getattr(model, "module", model)
        self.reference_norms = {
            name: float(parameter.detach().float().norm().cpu())
            for name, parameter in wrapped.named_parameters()
            if parameter.requires_grad
            and any(fnmatch.fnmatchcase(name, pattern) for pattern in self.patterns)
            and float(parameter.detach().float().norm().cpu()) > 0.0
        }

    def apply(self, model: torch.nn.Module) -> list[tuple[str, float, float]]:
        wrapped = getattr(model, "module", model)
        clamped: list[tuple[str, float, float]] = []
        nonfinite: list[str] = []
        with torch.no_grad():
            for name, parameter in wrapped.named_parameters():
                reference = self.reference_norms.get(name)
                if reference is None:
                    continue
                norm = parameter.detach().float().norm()
                if not bool(torch.isfinite(norm)):
                    nonfinite.append(name)
                    continue
                value = float(norm.cpu())
                limit = reference * self.max_growth_factor
                if value > limit:
                    parameter.mul_(limit / max(value, torch.finfo(torch.float32).tiny))
                    clamped.append((name, value, limit))
        if nonfinite:
            raise FloatingPointError(f"Non-finite guarded parameter(s): {nonfinite[:20]}")
        return clamped


def _make_parameter_norm_guard(model: torch.nn.Module, train_config: dict) -> ParameterNormGuard | None:
    raw = train_config.get("parameter_norm_guard", {})
    if isinstance(raw, bool):
        enabled = raw
        config: dict[str, object] = {}
    else:
        config = raw if isinstance(raw, dict) else {}
        enabled = bool(config.get("enabled", False))
    if not enabled:
        return None
    return ParameterNormGuard(
        model,
        patterns=config.get("patterns", ["backbone.convs.*.lin_r.weight", "backbone.convs.*.lin_r.bias"]),
        max_growth_factor=float(config.get("max_growth_factor", 32.0)),
    )


def _resolve_amp_dtype(train_config: dict, device: torch.device) -> torch.dtype:
    raw = str(train_config.get("amp_dtype", "bfloat16")).strip().lower()
    if raw in {"bf16", "bfloat16"}:
        if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if raw in {"fp16", "float16", "half"}:
        return torch.float16
    raise ValueError(f"Unsupported train.amp_dtype: {raw!r}; expected 'bfloat16' or 'float16'")


def _autocast(device: torch.device, enabled: bool, dtype: torch.dtype | None = None):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        if dtype is not None and enabled:
            return torch.amp.autocast(device_type=device.type, enabled=True, dtype=dtype)
        return torch.amp.autocast(device_type=device.type, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled, dtype=dtype if (dtype is not None and enabled) else torch.float16)


def _nonfinite_output_paths(value, prefix: str = "outputs") -> list[str]:
    paths: list[str] = []
    if torch.is_tensor(value):
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            paths.append(prefix)
        return paths
    if isinstance(value, dict):
        for key, nested in value.items():
            paths.extend(_nonfinite_output_paths(nested, f"{prefix}.{key}"))
    return paths


def _distributed_any(
    value: bool,
    device: torch.device,
    distributed: DistributedContext | None,
) -> bool:
    """Return whether any rank reports ``value`` without splitting DDP control flow."""
    if distributed is None or not distributed.enabled:
        return value
    packed = torch.tensor([int(value)], dtype=torch.int32, device=device)
    dist.all_reduce(packed, op=dist.ReduceOp.MAX)
    return bool(packed.item())


def _forward_loss_with_amp_fallback(
    model: torch.nn.Module,
    criterion: HierarchicalECLoss,
    batch,
    device: torch.device,
    *,
    amp: bool,
    distributed: DistributedContext | None = None,
) -> tuple[dict, torch.Tensor, float, bool, list[str]]:
    with _autocast(device, amp):
        outputs = model(batch)
        loss = criterion(outputs, batch)
    loss_value = float(loss.detach().cpu())
    if not amp:
        return outputs, loss, loss_value, False, []

    local_amp_nonfinite = not math.isfinite(loss_value)
    retry_in_fp32 = _distributed_any(local_amp_nonfinite, device, distributed)
    if not retry_in_fp32:
        return outputs, loss, loss_value, False, []

    amp_nonfinite_outputs = _nonfinite_output_paths(outputs) if local_amp_nonfinite else []
    del outputs, loss
    with _autocast(device, False):
        outputs = model(batch)
        loss = criterion(outputs, batch)
    loss_value = float(loss.detach().cpu())
    if _distributed_any(not math.isfinite(loss_value), device, distributed):
        # Force every rank down the same pre-backward failure path even when
        # only one rank still has a non-finite loss after the FP32 retry.
        loss_value = float("nan")
    return outputs, loss, loss_value, True, amp_nonfinite_outputs


def _train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: HierarchicalECLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    amp: bool,
    amp_dtype: torch.dtype = torch.bfloat16,
    scaler,
    parameter_norm_guard: ParameterNormGuard | None,
    grad_clip_norm: float | None,
    log_interval: int,
    epoch: int,
    total_epochs: int,
    distributed: DistributedContext,
    ema: ModelEMA | None = None,
) -> float:
    model.train()
    use_fp16_scaler = bool(amp and amp_dtype == torch.float16)
    running_gpu = torch.zeros((), dtype=torch.float64, device=device)
    running = 0.0
    seen = 0
    total_steps = len(loader)
    epoch_start = time.perf_counter()
    show_progress_bar = _progress_bar_enabled(distributed)
    progress = tqdm(
        loader,
        desc=f"Epoch {epoch:03d}/{total_epochs:03d} train",
        unit="batch",
        dynamic_ncols=True,
        leave=False,
        disable=not show_progress_bar,
    )
    skipped_nonfinite_gradients = 0
    recovered_amp_forward_overflows = 0
    parameter_clamp_events = 0
    for step, batch in enumerate(progress, start=1):
        batch = batch.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        batch_graphs = int(getattr(batch, "num_graphs", 1))

        if use_fp16_scaler:
            outputs, loss, loss_value, amp_retried, amp_nonfinite_outputs = _forward_loss_with_amp_fallback(
                model,
                criterion,
                batch,
                device,
                amp=True,
                distributed=distributed,
            )
            graph_paths = getattr(batch, "graph_path", [])
            if isinstance(graph_paths, str):
                graph_paths = [graph_paths]
            if amp_retried and math.isfinite(loss_value):
                recovered_amp_forward_overflows += 1
                if distributed.is_main and recovered_amp_forward_overflows <= 3:
                    logging.warning(
                        "Recovered AMP non-finite forward with FP32 retry | epoch=%03d step=%05d "
                        "amp_nonfinite_outputs=%s graphs=%s",
                        epoch,
                        step,
                        amp_nonfinite_outputs[:20],
                        list(graph_paths)[:8],
                    )
            if not math.isfinite(loss_value):
                nonfinite_outputs = _nonfinite_output_paths(outputs)
                raise FloatingPointError(
                    f"Non-finite train loss at epoch {epoch}, step {step}: {loss_value}; "
                    f"rank={distributed.rank}; nonfinite_outputs={nonfinite_outputs[:20]}; "
                    f"amp_retried={amp_retried}; amp_nonfinite_outputs={amp_nonfinite_outputs[:20]}; "
                    f"graphs={list(graph_paths)[:8]}"
                )
            scaler.scale(loss).backward()
            skip_optimizer_step = False
            if grad_clip_norm is not None and grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=False)
                grad_norm_value = float(grad_norm.detach().cpu()) if torch.is_tensor(grad_norm) else float(grad_norm)
                if not math.isfinite(grad_norm_value):
                    skipped_nonfinite_gradients += 1
                    skip_optimizer_step = True
                    optimizer.zero_grad(set_to_none=True)
                    if distributed.is_main and skipped_nonfinite_gradients <= 3:
                        logging.debug(
                            "Skipping optimizer step after AMP non-finite gradient overflow | epoch=%03d step=%05d grad_norm=%s",
                            epoch,
                            step,
                            grad_norm_value,
                        )
            if skip_optimizer_step:
                scaler.update()
                continue
            scaler.step(optimizer)
            scaler.update()
            running += loss_value * batch_graphs
        else:
            # Zero-sync fast path for BF16 or FP32: no GradScaler, no per-step .cpu() sync.
            with _autocast(device, amp, dtype=amp_dtype):
                outputs = model(batch)
                loss = criterion(outputs, batch)
            loss.backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=False)
            optimizer.step()
            running_gpu.add_(loss.detach().to(dtype=torch.float64) * float(batch_graphs))

        if parameter_norm_guard is not None:
            clamped = parameter_norm_guard.apply(model)
            if clamped:
                parameter_clamp_events += 1
                if distributed.is_main and parameter_clamp_events <= 3:
                    logging.info(
                        "Applied parameter norm guard | epoch=%03d step=%05d tensors=%s",
                        epoch,
                        step,
                        ", ".join(f"{name}:{value:.2f}->{limit:.2f}" for name, value, limit in clamped[:8]),
                    )
        if ema is not None:
            ema.update(model)
        seen += batch_graphs
        if log_interval and (step % log_interval == 0 or step == total_steps):
            current_running = running if use_fp16_scaler else float(running_gpu.item())
            if not math.isfinite(current_running):
                raise FloatingPointError(
                    f"Non-finite train loss detected at epoch {epoch}, step {step} (rank={distributed.rank})"
                )
            average_loss = current_running / max(seen, 1)
            learning_rate = float(optimizer.param_groups[0]["lr"])
            elapsed = max(time.perf_counter() - epoch_start, 1e-6)
            local_throughput = seen / elapsed
            global_throughput = local_throughput * max(distributed.world_size, 1)
            if not distributed.is_main:
                continue
            if show_progress_bar:
                progress.set_postfix(
                    loss=f"{average_loss:.6f}",
                    lr=f"{learning_rate:.3e}",
                    gps=f"{global_throughput:.0f}",
                )
            else:
                logging.info(
                    "Epoch %03d/%03d | train %05d/%05d (%5.1f%%) | loss=%.6f | lr=%.3e | %.1f graphs/s",
                    epoch,
                    total_epochs,
                    step,
                    total_steps,
                    100.0 * step / max(total_steps, 1),
                    average_loss,
                    learning_rate,
                    global_throughput,
                )
    if not use_fp16_scaler:
        running = float(running_gpu.item())
        if not math.isfinite(running):
            raise FloatingPointError(f"Non-finite train loss at end of epoch {epoch} (rank={distributed.rank})")
    if distributed.is_main and recovered_amp_forward_overflows:
        logging.warning(
            "Recovered AMP non-finite forwards during epoch | epoch=%03d count=%d",
            epoch,
            recovered_amp_forward_overflows,
        )
    if distributed.enabled:
        packed = torch.tensor([running, float(seen)], dtype=torch.float64, device=device)
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        running = float(packed[0].item())
        seen = int(packed[1].item())
    if seen <= 0:
        raise FloatingPointError(f"All training batches were skipped at epoch {epoch} due to non-finite gradients")
    return running / max(seen, 1)


@torch.inference_mode()
def _collect_validation_outputs(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: HierarchicalECLoss,
    device: torch.device,
    distributed: DistributedContext,
    *,
    progress_label: str = "Validation",
    log_interval: int = 0,
    progress_callback: Callable[[int, int], None] | None = None,
    amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    distributed_sharded: bool = False,
) -> dict[str, object]:
    model.eval()
    total_loss_gpu = torch.zeros((), dtype=torch.float64, device=device)
    seen = 0
    probs_by_level: dict[str, list[np.ndarray]] = {level: [] for level in LEVELS}
    targets_by_level: dict[str, list[np.ndarray]] = {level: [] for level in LEVELS}
    progress = tqdm(
        loader,
        desc=progress_label,
        unit="batch",
        dynamic_ncols=True,
        leave=True,
        disable=not _progress_bar_enabled(distributed),
    )
    for step, batch in enumerate(progress, start=1):
        batch = batch.to(device, non_blocking=True)
        with _autocast(device, amp, dtype=amp_dtype):
            outputs = model(batch)
            loss = criterion(outputs, batch)
        batch_graphs = int(getattr(batch, "num_graphs", 1))
        total_loss_gpu.add_(loss.detach().to(dtype=torch.float64) * float(batch_graphs))
        seen += batch_graphs
        for level in LEVELS:
            probs = torch.sigmoid(outputs[level].float()).to(dtype=torch.float16).cpu().numpy()
            target = getattr(batch, f"y_{level}")
            if target.dim() == 1:
                target = target.view(outputs[level].shape)
            target_np = (target > 0).to(dtype=torch.uint8).cpu().numpy()
            probs_by_level[level].append(probs)
            targets_by_level[level].append(target_np)
        if distributed.is_main and log_interval and (step % log_interval == 0 or step == len(loader)):
            logging.info(
                "Progress | stage=validation | label=%s | batch=%05d/%05d | percent=%5.1f%%",
                progress_label,
                step,
                len(loader),
                100.0 * step / max(len(loader), 1),
            )
        if distributed.is_main and progress_callback is not None:
            progress_callback(step, len(loader))

    total_loss = float(total_loss_gpu.item())
    if not math.isfinite(total_loss):
        raise FloatingPointError(f"Non-finite validation loss during {progress_label}: {total_loss}")

    local_probs = {
        level: (np.concatenate(probs_by_level[level], axis=0) if probs_by_level[level] else np.empty((0, 0), dtype=np.float16))
        for level in LEVELS
    }
    local_targets = {
        level: (np.concatenate(targets_by_level[level], axis=0) if targets_by_level[level] else np.empty((0, 0), dtype=np.uint8))
        for level in LEVELS
    }

    if distributed_sharded and distributed.enabled and distributed.world_size > 1:
        packed = torch.tensor([total_loss, float(seen)], dtype=torch.float64, device=device)
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        total_loss = float(packed[0].item())
        seen = int(packed[1].item())
        gathered: list[dict[str, object] | None] = [None for _ in range(distributed.world_size)]
        dist.all_gather_object(gathered, {"probs": local_probs, "targets": local_targets})
        if distributed.is_main:
            merged_probs = {
                level: np.concatenate(
                    [item["probs"][level] for item in gathered if item is not None and item["probs"][level].size > 0],
                    axis=0,
                ).astype(np.float32, copy=False)
                for level in LEVELS
            }
            merged_targets = {
                level: np.concatenate(
                    [item["targets"][level] for item in gathered if item is not None and item["targets"][level].size > 0],
                    axis=0,
                )
                for level in LEVELS
            }
            return {
                "val_loss": total_loss / max(seen, 1),
                "probs": merged_probs,
                "targets": merged_targets,
            }
        return {
            "val_loss": total_loss / max(seen, 1),
            "probs": {level: local_probs[level].astype(np.float32, copy=False) for level in LEVELS},
            "targets": local_targets,
        }

    return {
        "val_loss": total_loss / max(seen, 1),
        "probs": {level: local_probs[level].astype(np.float32, copy=False) for level in LEVELS},
        "targets": local_targets,
    }


def _thresholds_from_payload(
    validation_payload: dict[str, object],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    metric_config: dict[str, object],
    class_supports: dict[str, np.ndarray] | None = None,
    *,
    progress=None,
    progress_label: str = "Metrics",
) -> tuple[dict[str, float | np.ndarray], int]:
    hierarchy_postprocess = str(metric_config.get("hierarchy_postprocess", "none")).lower()
    raw_probs_by_level = validation_payload["probs"]
    probs_by_level = (
        apply_hierarchy_probability_gate(raw_probs_by_level, parent_child_maps, mode=hierarchy_postprocess)
        if hierarchy_postprocess in _PROB_HIERARCHY_POSTPROCESS_MODES
        else raw_probs_by_level
    )
    targets_by_level = validation_payload["targets"]
    sample_count = int(next(iter(targets_by_level.values())).shape[0])
    calibration_indices, _ = _validation_calibration_indices(sample_count, metric_config)
    threshold_mode = str(metric_config.get("threshold_mode", "fixed")).lower()
    use_joint_td = (
        hierarchy_postprocess in _TOP_DOWN_THRESHOLD_MODES
        and bool(metric_config.get("joint_threshold_optimization", False))
        and threshold_mode in {"global", "global_micro_f1", "micro", "micro_f1"}
        and bool(parent_child_maps)
        and calibration_indices.size > 0
    )
    if use_joint_td:
        cal_targets = {lv: targets_by_level[lv][calibration_indices] for lv in LEVELS}
        cal_probs = {lv: probs_by_level[lv][calibration_indices] for lv in LEVELS}
        threshold_by_level = optimize_joint_top_down_thresholds(
            cal_targets,
            cal_probs,
            parent_child_maps,
            steps=int(metric_config.get("threshold_steps", 196)),
            default_threshold=float(metric_config.get("threshold", 0.5)),
            min_threshold=float(metric_config.get("threshold_min", 0.02)),
            max_threshold=float(metric_config.get("threshold_max", 0.995)),
            fallback_top1_ec1=bool(metric_config.get("hierarchy_fallback_top1_ec1", False)),
            fallback_margin_ratio=float(metric_config.get("hierarchy_fallback_margin_ratio", 0.0)),
            fallback_min_prob=float(metric_config.get("hierarchy_fallback_min_prob", 0.0)),
            fallback_min_prob_ratio=float(metric_config.get("hierarchy_fallback_min_prob_ratio", 0.0)),
            ec4_objective_weight=float(metric_config.get("joint_threshold_ec4_weight", 0.5)),
            rounds=int(metric_config.get("joint_threshold_rounds", 2)),
        )
        if progress is not None:
            progress.update(len(LEVELS))
    else:
        threshold_by_level = {}
        for level in LEVELS:
            _set_metric_progress(progress, f"{progress_label} threshold {level}")
            level_calibration_indices = _known_level_indices(
                targets_by_level[level],
                calibration_indices,
            )
            threshold_by_level[level] = _threshold_for_level(
                targets_by_level[level][level_calibration_indices],
                probs_by_level[level][level_calibration_indices],
                metric_config,
                None if class_supports is None else class_supports[level],
            )
            if progress is not None:
                progress.update(1)
    if hierarchy_postprocess in _PROB_HIERARCHY_POSTPROCESS_MODES:
        threshold_by_level = apply_hierarchy_threshold_gate(threshold_by_level, parent_child_maps)
    return threshold_by_level, int(calibration_indices.size)


def _compute_validation_metrics(
    validation_payload: dict[str, object],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    class_supports: dict[str, np.ndarray],
    metric_config: dict[str, object],
    threshold_overrides: dict[str, float | np.ndarray] | None = None,
    progress_label: str | None = None,
) -> dict[str, float]:
    threshold = float(metric_config["threshold"])
    hierarchy_postprocess = str(metric_config.get("hierarchy_postprocess", "none")).lower()
    topk_values = list(metric_config["topk"])
    fmax_steps = int(metric_config["fmax_steps"])
    calibration_bins = int(metric_config["calibration_bins"])
    low_max_support = int(metric_config["low_max_support"])
    bootstrap_resamples = int(metric_config["bootstrap_resamples"])
    bootstrap_seed = int(metric_config["bootstrap_seed"])

    raw_probs_by_level = validation_payload["probs"]
    probs_by_level = (
        apply_hierarchy_probability_gate(raw_probs_by_level, parent_child_maps, mode=hierarchy_postprocess)
        if hierarchy_postprocess in _PROB_HIERARCHY_POSTPROCESS_MODES
        else raw_probs_by_level
    )
    targets_by_level = validation_payload["targets"]
    metrics: dict[str, float] = {
        "val_loss": float(validation_payload["val_loss"]),
        "frequency_bucket_schema": str(metric_config.get("frequency_bucket_schema", "low_high_v1")),
    }
    sample_count = int(next(iter(targets_by_level.values())).shape[0])
    progress_label = progress_label or "Validation metrics"
    progress_total = (
        (len(LEVELS) if threshold_overrides is None else 0)
        + len(LEVELS) * 6
        + (len(LEVELS) if bootstrap_resamples > 0 else 0)
        + 2
    )
    with _make_metric_progress(metric_config, label=progress_label, total=progress_total) as progress:
        if threshold_overrides is None:
            threshold_by_level, calibration_count = _thresholds_from_payload(
                validation_payload,
                parent_child_maps,
                metric_config,
                class_supports,
                progress=progress,
                progress_label=progress_label,
            )
            calibration_indices, evaluation_indices = _validation_calibration_indices(
                sample_count,
                metric_config,
            )
        else:
            threshold_by_level = threshold_overrides
            calibration_count = 0
            calibration_indices = np.empty(0, dtype=np.int64)
            evaluation_indices = np.arange(sample_count, dtype=np.int64)
        metrics["val_calibration_sample_count"] = float(calibration_count)
        metrics["val_evaluation_sample_count"] = float(evaluation_indices.size)
        use_top_down_decode = hierarchy_postprocess in _TOP_DOWN_THRESHOLD_MODES
        decoded_eval: dict[str, np.ndarray] | None = None
        if use_top_down_decode and all(lv in threshold_by_level for lv in LEVELS):
            decoded_eval = apply_top_down_threshold_decode(
                {lv: probs_by_level[lv][evaluation_indices] for lv in LEVELS},
                threshold_by_level,
                parent_child_maps,
                fallback_top1_ec1=bool(metric_config.get("hierarchy_fallback_top1_ec1", False)),
                fallback_margin_ratio=float(metric_config.get("hierarchy_fallback_margin_ratio", 0.0)),
                fallback_min_prob=float(metric_config.get("hierarchy_fallback_min_prob", 0.0)),
                fallback_min_prob_ratio=float(metric_config.get("hierarchy_fallback_min_prob_ratio", 0.0)),
            )
        consistency_inputs: dict[str, np.ndarray] = {}
        raw_consistency_inputs: dict[str, np.ndarray] = {}
        target_inputs: dict[str, np.ndarray] = {}
        known_level_masks: dict[str, np.ndarray] = {}
        micro_scores = []
        fmax_scores = []
        macro_scores = []
        observed_macro_scores = []
        overall_tp = 0.0
        overall_fp = 0.0
        overall_fn = 0.0
        for level in LEVELS:
            eval_targets_level = targets_by_level[level][evaluation_indices]
            eval_probs_level = probs_by_level[level][evaluation_indices]
            local_known_idx = _known_level_indices(eval_targets_level)
            level_calibration_indices = _known_level_indices(
                targets_by_level[level],
                calibration_indices,
            )
            y_prob = eval_probs_level[local_known_idx]
            y_true = eval_targets_level[local_known_idx]
            y_pred_override = (
                decoded_eval[level][local_known_idx] if decoded_eval is not None else None
            )
            level_threshold = threshold_by_level[level]
            hierarchy_targets = eval_targets_level
            eligible_sample_count = _known_level_indices(targets_by_level[level]).size
            metrics[f"val_{level}_eligible_sample_count"] = float(eligible_sample_count)
            metrics[f"val_{level}_excluded_unknown_sample_count"] = float(
                sample_count - eligible_sample_count
            )
            metrics[f"val_{level}_calibration_sample_count"] = float(
                level_calibration_indices.size
            )
            metrics[f"val_{level}_evaluation_sample_count"] = float(
                local_known_idx.size
            )
            metrics.update(_threshold_summary(f"val_{level}", level_threshold))
            consistency_inputs[level] = eval_probs_level
            raw_consistency_inputs[level] = raw_probs_by_level[level][evaluation_indices]
            target_inputs[level] = hierarchy_targets
            known_level_masks[level] = hierarchy_targets.sum(axis=1) > 0

            _set_metric_progress(progress, f"{progress_label} {level} cache")
            metric_cache = build_metric_cache(
                y_true,
                y_prob,
                threshold=level_threshold,
                y_pred=y_pred_override,
            )
            progress.update(1)

            _set_metric_progress(progress, f"{progress_label} {level} multilabel")
            level_metrics = multilabel_metrics(
                y_true,
                y_prob,
                threshold=level_threshold,
                fmax_steps=fmax_steps,
                calibration_bins=calibration_bins,
                metric_cache=metric_cache,
            )
            for key, value in level_metrics.items():
                metrics[f"val_{level}_{key}"] = value
            for key, value in multifunctional_metrics(y_true, metric_cache["y_pred"]).items():
                metrics[f"val_{level}_{key}"] = value
            yt_b = metric_cache["y_true"] > 0
            yp_b = metric_cache["y_pred"] > 0
            overall_tp += float(np.sum(yt_b & yp_b))
            overall_fp += float(np.sum((~yt_b) & yp_b))
            overall_fn += float(np.sum(yt_b & (~yp_b)))
            progress.update(1)

            _set_metric_progress(progress, f"{progress_label} {level} top-k")
            for key, value in topk_metrics(y_true, y_prob, ks=topk_values).items():
                metrics[f"val_{level}_{key}"] = value
            progress.update(1)

            _set_metric_progress(progress, f"{progress_label} {level} single-label")
            for key, value in single_label_metrics(y_true, y_prob, ks=topk_values).items():
                metrics[f"val_{level}_{key}"] = value
            progress.update(1)

            _set_metric_progress(progress, f"{progress_label} {level} closed-set")
            for key, value in closed_set_metrics(
                y_true,
                y_prob,
                class_supports[level],
                threshold=level_threshold,
                fmax_steps=fmax_steps,
                calibration_bins=calibration_bins,
            ).items():
                metrics[f"val_{level}_{key}"] = value
            progress.update(1)

            _set_metric_progress(progress, f"{progress_label} {level} frequency-buckets")
            for key, value in class_frequency_bucket_metrics(
                y_true,
                y_prob,
                class_support=class_supports[level],
                threshold=level_threshold,
                low_max_support=low_max_support,
                metric_cache=metric_cache,
            ).items():
                metrics[f"val_{level}_{key}"] = value
            progress.update(1)

            if bootstrap_resamples > 0:
                _set_metric_progress(progress, f"{progress_label} {level} bootstrap")
                f1_low, f1_high = bootstrap_ci(
                    y_true,
                    y_prob,
                    lambda true, prob: multilabel_metrics(true, prob, threshold=level_threshold)["f1_micro"],
                    resamples=bootstrap_resamples,
                    seed=bootstrap_seed,
                )
                auprc_low, auprc_high = bootstrap_ci(
                    y_true,
                    y_prob,
                    lambda true, prob: multilabel_metrics(true, prob, threshold=threshold)["auprc_micro"],
                    resamples=bootstrap_resamples,
                    seed=bootstrap_seed + 17,
                )
                metrics[f"val_{level}_f1_micro_ci95_low"] = f1_low
                metrics[f"val_{level}_f1_micro_ci95_high"] = f1_high
                metrics[f"val_{level}_auprc_micro_ci95_low"] = auprc_low
                metrics[f"val_{level}_auprc_micro_ci95_high"] = auprc_high
            micro_scores.append(level_metrics["f1_micro"])
            fmax_scores.append(level_metrics["fmax"])
            macro_scores.append(level_metrics["f1_macro"])
            observed_macro_scores.append(level_metrics["f1_macro_observed"])
        metrics["val_mean_f1_micro"] = float(np.mean(micro_scores)) if micro_scores else 0.0
        metrics["val_mean_f1_macro"] = float(np.mean(macro_scores)) if macro_scores else 0.0
        metrics["val_mean_f1_macro_observed"] = (
            float(np.mean(observed_macro_scores)) if observed_macro_scores else 0.0
        )
        metrics["val_mean_fmax"] = float(np.mean(fmax_scores)) if fmax_scores else 0.0
        ov_p = overall_tp / (overall_tp + overall_fp) if (overall_tp + overall_fp) > 0 else 0.0
        ov_r = overall_tp / (overall_tp + overall_fn) if (overall_tp + overall_fn) > 0 else 0.0
        metrics["val_overall_precision_micro"] = float(ov_p)
        metrics["val_overall_recall_micro"] = float(ov_r)
        metrics["val_overall_f1_micro"] = float(2.0 * ov_p * ov_r / (ov_p + ov_r)) if (ov_p + ov_r) > 0 else 0.0
        metrics["val_overall_tp"] = float(overall_tp)
        metrics["val_overall_fp"] = float(overall_fp)
        metrics["val_overall_fn"] = float(overall_fn)
        if decoded_eval is not None:
            metrics["val_hierarchy_violation_rate"] = float(
                hierarchy_violation_rate(consistency_inputs, parent_child_maps, threshold=threshold_by_level, predictions=decoded_eval)
            )
            metrics["val_hierarchy_consistency"] = float(
                parent_child_consistency_rate(consistency_inputs, parent_child_maps, threshold=threshold_by_level, predictions=decoded_eval)
            )

        _set_metric_progress(progress, f"{progress_label} hierarchy gated")
        for key, value in hierarchical_metrics(
            target_inputs,
            consistency_inputs,
            parent_child_maps,
            threshold=threshold_by_level,
            known_level_masks=known_level_masks,
            predictions=decoded_eval,
        ).items():
            metrics[f"val_{key}"] = value
        progress.update(1)

        _set_metric_progress(progress, f"{progress_label} hierarchy raw")
        for key, value in hierarchical_metrics(
            target_inputs,
            raw_consistency_inputs,
            parent_child_maps,
            threshold=threshold_by_level,
            known_level_masks=known_level_masks,
        ).items():
            metrics[f"val_raw_{key}"] = value
        progress.update(1)

        metrics["val_selection_score"] = float(
            0.30 * metrics.get("val_mean_f1_macro_observed", 0.0)
            + 0.25 * metrics.get("val_ec4_f1_macro_observed", 0.0)
            + 0.25 * metrics.get("val_ec4_single_label_f1_macro", 0.0)
            + 0.10 * metrics.get("val_mean_fmax", 0.0)
            + 0.10 * metrics.get("val_hierarchical_f1", 0.0)
        )
    return metrics


def _configured_core_levels(metric_config: dict[str, object]) -> list[str]:
    raw_levels = metric_config.get("core_levels", ["ec4"])
    if isinstance(raw_levels, str):
        raw_levels = [part.strip() for part in raw_levels.replace(",", " ").split()]
    levels: list[str] = []
    for raw_level in raw_levels if isinstance(raw_levels, Iterable) else []:
        level = str(raw_level).strip().lower()
        if not level:
            continue
        if level not in LEVELS:
            raise ValueError(f"metrics.core_levels contains unsupported EC level: {raw_level}")
        if level not in levels:
            levels.append(level)
    return levels or ["ec4"]


def _core_selection_score(metrics: dict[str, float], metric_config: dict[str, object]) -> float:
    weights = metric_config.get("core_selection_score_weights")
    if isinstance(weights, dict) and weights:
        score = 0.0
        for key, raw_weight in weights.items():
            try:
                weight = float(raw_weight)
            except (TypeError, ValueError):
                continue
            score += weight * float(metrics.get(str(key), 0.0))
        return float(score)
    return float(
        0.45 * metrics.get("val_ec4_f1_macro_observed", 0.0)
        + 0.35 * metrics.get("val_ec4_single_label_f1_macro", 0.0)
        + 0.20 * metrics.get("val_ec4_auprc_micro", 0.0)
    )


def _compute_core_validation_metrics(
    validation_payload: dict[str, object],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    class_supports: dict[str, np.ndarray],
    metric_config: dict[str, object],
    *,
    device: torch.device,
    progress_label: str | None = None,
) -> dict[str, float]:
    core_metric_config = dict(metric_config)
    core_metric_config["threshold_mode"] = str(metric_config.get("core_threshold_mode", metric_config.get("threshold_mode", "fixed"))).lower()
    core_metric_config["threshold_calibration_fraction"] = float(
        metric_config.get("core_threshold_calibration_fraction", metric_config.get("threshold_calibration_fraction", 0.0))
    )
    threshold = float(core_metric_config.get("threshold", 0.5))
    hierarchy_postprocess = str(metric_config.get("hierarchy_postprocess", "none")).lower()
    raw_probs_by_level = validation_payload["probs"]
    probs_by_level = (
        apply_hierarchy_probability_gate(raw_probs_by_level, parent_child_maps, mode=hierarchy_postprocess)
        if hierarchy_postprocess in _PROB_HIERARCHY_POSTPROCESS_MODES
        else raw_probs_by_level
    )
    targets_by_level = validation_payload["targets"]
    core_levels = _configured_core_levels(metric_config)
    sample_count = int(targets_by_level[core_levels[0]].shape[0])
    calibration_counts: list[int] = []
    evaluation_counts: list[int] = []
    threshold_cv_fold_values: list[int] = []
    threshold_cv_folds = int(core_metric_config.get("core_threshold_cv_folds", 0))
    progress_label = progress_label or "Core validation metrics"
    metrics: dict[str, float] = {
        "val_loss": float(validation_payload["val_loss"]),
        "metrics_status": "core",
        "metrics_profile": "core_ec4_observed_macro_selection" if core_levels == ["ec4"] else "core_balanced_selection",
        "frequency_bucket_schema": str(metric_config.get("frequency_bucket_schema", "low_high_v1")),
    }
    with _make_metric_progress(metric_config, label=progress_label, total=3 * len(core_levels)) as progress:
        for level in core_levels:
            level_prob = probs_by_level[level]
            level_true = targets_by_level[level]
            known_indices = _known_level_indices(level_true)
            metrics[f"val_{level}_eligible_sample_count"] = float(known_indices.size)
            metrics[f"val_{level}_excluded_unknown_sample_count"] = float(
                sample_count - known_indices.size
            )
            level_prob = level_prob[known_indices]
            level_true = level_true[known_indices]
            level_sample_count = int(known_indices.size)
            threshold_predictions = None
            level_threshold = threshold
            if (
                core_metric_config["threshold_mode"] in {"auto", "per_class", "per_class_f1"}
                and threshold_cv_folds >= 2
                and level_sample_count >= 2
            ):
                threshold_predictions, level_threshold, calibration_count = _cross_fitted_threshold_predictions(
                    level_true,
                    level_prob,
                    core_metric_config,
                    class_supports[level],
                )
                calibration_indices = np.arange(level_sample_count, dtype=np.int64)
                evaluation_indices = calibration_indices
            elif core_metric_config["threshold_mode"] in {"auto", "per_class", "per_class_f1"}:
                calibration_indices, evaluation_indices = _validation_calibration_indices(level_sample_count, core_metric_config)
                level_threshold = _threshold_for_level(
                    level_true[calibration_indices],
                    level_prob[calibration_indices],
                    core_metric_config,
                    class_supports[level],
                )
                calibration_count = int(
                    calibration_indices.size
                    if evaluation_indices.size != level_sample_count
                    else 0
                )
            else:
                calibration_indices = np.arange(level_sample_count, dtype=np.int64)
                evaluation_indices = calibration_indices
                calibration_count = 0
            eval_true = level_true[evaluation_indices]
            eval_prob = level_prob[evaluation_indices]
            calibration_counts.append(int(calibration_count))
            evaluation_counts.append(int(evaluation_indices.size))
            threshold_cv_fold_values.append(int(threshold_cv_folds if threshold_predictions is not None else 0))
            metrics[f"val_{level}_calibration_sample_count"] = float(calibration_count)
            metrics[f"val_{level}_evaluation_sample_count"] = float(evaluation_indices.size)
            metrics[f"val_{level}_threshold_cv_folds"] = float(threshold_cv_folds if threshold_predictions is not None else 0)
            metrics.update(_threshold_summary(f"val_{level}", level_threshold))
            for key, value in _core_multilabel_metrics(
                eval_true,
                eval_prob,
                level_threshold,
                device=device,
                y_pred_override=threshold_predictions,
                class_support=class_supports[level],
                low_max_support=int(metric_config.get("low_max_support", 50)),
                progress=progress,
                progress_label=f"{progress_label} {level} ML f1",
            ).items():
                metrics[f"val_{level}_{key}"] = value
            for key, value in _core_single_label_f1_metrics(
                eval_true,
                eval_prob,
                progress=progress,
                progress_label=f"{progress_label} {level} SL f1",
            ).items():
                metrics[f"val_{level}_{key}"] = value
    metrics["val_calibration_sample_count"] = float(max(calibration_counts) if calibration_counts else 0)
    metrics["val_evaluation_sample_count"] = float(max(evaluation_counts) if evaluation_counts else sample_count)
    metrics["val_threshold_cv_folds"] = float(max(threshold_cv_fold_values) if threshold_cv_fold_values else 0)
    metrics["val_core_ec4_selection_score"] = float(
        0.45 * metrics.get("val_ec4_f1_macro_observed", 0.0)
        + 0.35 * metrics.get("val_ec4_single_label_f1_macro", 0.0)
        + 0.20 * metrics.get("val_ec4_auprc_micro", 0.0)
    )
    metrics["val_core_selection_score"] = _core_selection_score(metrics, metric_config)
    return metrics


def _aggregate_fold_thresholds(
    values: list[float | np.ndarray],
    num_classes: int,
    fallback: float,
) -> float | np.ndarray:
    if not values:
        return float(fallback)
    if all(np.isscalar(v) for v in values):
        return float(np.mean([float(v) for v in values]))
    arrays = [
        _threshold_values_for_metrics(v, num_classes).reshape(-1)
        for v in values
    ]
    return np.mean(np.stack(arrays, axis=0), axis=0)


def _compute_micro_validation_metrics(
    validation_payload: dict[str, object],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    class_supports: dict[str, np.ndarray] | None,
    metric_config: dict[str, object],
    *,
    threshold_overrides: dict[str, float | np.ndarray] | None = None,
) -> tuple[dict[str, float], dict[str, float | np.ndarray]]:
    """Compute exact Micro Precision, Micro Recall, and Micro F1 across EC1-EC4."""
    micro_cfg = dict(metric_config)
    threshold_mode = str(
        micro_cfg.get("core_threshold_mode", micro_cfg.get("threshold_mode", "global_micro_f1"))
    ).lower()
    micro_cfg["threshold_mode"] = threshold_mode
    default_threshold = float(micro_cfg.get("threshold", 0.5))
    hierarchy_postprocess = str(micro_cfg.get("hierarchy_postprocess", "none")).lower()
    use_top_down_decode = hierarchy_postprocess in _TOP_DOWN_THRESHOLD_MODES
    fallback_top1_ec1 = bool(micro_cfg.get("hierarchy_fallback_top1_ec1", False))
    fallback_margin_ratio = float(micro_cfg.get("hierarchy_fallback_margin_ratio", 0.0))
    fallback_min_prob = float(micro_cfg.get("hierarchy_fallback_min_prob", 0.0))
    fallback_min_prob_ratio = float(micro_cfg.get("hierarchy_fallback_min_prob_ratio", 0.0))
    use_joint_td = (
        use_top_down_decode
        and bool(micro_cfg.get("joint_threshold_optimization", False))
        and threshold_mode in {"global", "global_micro_f1", "micro", "micro_f1"}
        and bool(parent_child_maps)
    )
    joint_ec4_weight = float(micro_cfg.get("joint_threshold_ec4_weight", 0.5))
    joint_rounds = int(micro_cfg.get("joint_threshold_rounds", 2))
    raw_probs_by_level = validation_payload["probs"]
    probs_by_level = (
        apply_hierarchy_probability_gate(raw_probs_by_level, parent_child_maps, mode=hierarchy_postprocess)
        if hierarchy_postprocess in _PROB_HIERARCHY_POSTPROCESS_MODES
        else raw_probs_by_level
    )
    targets_by_level = validation_payload["targets"]
    sample_count = int(next(iter(targets_by_level.values())).shape[0])
    threshold_cv_folds = int(micro_cfg.get("core_threshold_cv_folds", 3))
    calibrated_mode = threshold_mode in {
        "global",
        "global_micro_f1",
        "micro",
        "micro_f1",
        "auto",
        "per_class",
        "per_class_f1",
    }
    calibration_counts: list[int] = []
    evaluation_counts: list[int] = []
    calibrated_thresholds: dict[str, float | np.ndarray] = {}

    metrics: dict[str, float] = {
        "val_loss": float(validation_payload["val_loss"]),
        "metrics_status": "micro",
        "metrics_profile": "micro",
    }

    p_list: list[float] = []
    r_list: list[float] = []
    f1_list: list[float] = []
    total_tp = 0.0
    total_fp = 0.0
    total_fn = 0.0
    decoded_for_hierarchy: dict[str, np.ndarray] | None = None
    used_cv_folds = 0

    if use_top_down_decode:
        if threshold_overrides is not None and all(lv in threshold_overrides for lv in LEVELS):
            for level in LEVELS:
                calibrated_thresholds[level] = threshold_overrides[level]
            decoded_all = apply_top_down_threshold_decode(
                probs_by_level,
                calibrated_thresholds,
                parent_child_maps,
                fallback_top1_ec1=fallback_top1_ec1,
                fallback_margin_ratio=fallback_margin_ratio,
                fallback_min_prob=fallback_min_prob,
                fallback_min_prob_ratio=fallback_min_prob_ratio,
            )
            decoded_for_hierarchy = decoded_all
            eval_indices_by_level = {
                level: _known_level_indices(targets_by_level[level]) for level in LEVELS
            }
            cal_count_by_level = {level: 0 for level in LEVELS}
            eval_probs_source = probs_by_level
            eval_targets_source = targets_by_level
            eval_preds_source = decoded_all
        elif calibrated_mode and threshold_cv_folds >= 2 and sample_count >= 2:
            # Synchronized sample-level K-fold CV across EC1-EC4: calibrate all 4 levels
            # strictly on each fold's calibration split and decode only the held-out fold
            # top-down, guaranteeing zero validation threshold leakage and 0% violation.
            folds = min(max(threshold_cv_folds, 2), sample_count)
            used_cv_folds = folds
            rng = np.random.default_rng(int(micro_cfg.get("threshold_calibration_seed", 42)))
            all_indices = np.arange(sample_count, dtype=np.int64)
            shuffled = rng.permutation(all_indices)
            oof_preds = {
                level: np.zeros_like(targets_by_level[level], dtype=np.uint8) for level in LEVELS
            }
            fold_thresholds: dict[str, list[float | np.ndarray]] = {level: [] for level in LEVELS}
            fold_cal_sizes: dict[str, list[int]] = {level: [] for level in LEVELS}

            for eval_fold_indices in np.array_split(shuffled, folds):
                cal_mask = np.ones(sample_count, dtype=bool)
                cal_mask[eval_fold_indices] = False
                cal_fold_indices = all_indices[cal_mask]
                thr_fold: dict[str, float | np.ndarray] = {}
                if use_joint_td and cal_fold_indices.size > 0:
                    for level in LEVELS:
                        lv_cal_idx = _known_level_indices(targets_by_level[level], cal_fold_indices)
                        fold_cal_sizes[level].append(int(lv_cal_idx.size))
                    thr_fold = optimize_joint_top_down_thresholds(
                        {lv: targets_by_level[lv][cal_fold_indices] for lv in LEVELS},
                        {lv: probs_by_level[lv][cal_fold_indices] for lv in LEVELS},
                        parent_child_maps,
                        steps=int(micro_cfg.get("threshold_steps", 196)),
                        default_threshold=default_threshold,
                        min_threshold=float(micro_cfg.get("threshold_min", 0.02)),
                        max_threshold=float(micro_cfg.get("threshold_max", 0.995)),
                        fallback_top1_ec1=fallback_top1_ec1,
                        fallback_margin_ratio=fallback_margin_ratio,
                        fallback_min_prob=fallback_min_prob,
                        fallback_min_prob_ratio=fallback_min_prob_ratio,
                        ec4_objective_weight=joint_ec4_weight,
                        rounds=joint_rounds,
                    )
                    for level in LEVELS:
                        fold_thresholds[level].append(thr_fold[level])
                else:
                    for level in LEVELS:
                        level_support = None if class_supports is None else class_supports.get(level)
                        lv_cal_idx = _known_level_indices(targets_by_level[level], cal_fold_indices)
                        fold_cal_sizes[level].append(int(lv_cal_idx.size))
                        if lv_cal_idx.size > 0:
                            thr_fold[level] = _threshold_for_level(
                                targets_by_level[level][lv_cal_idx],
                                probs_by_level[level][lv_cal_idx],
                                micro_cfg,
                                level_support,
                            )
                        else:
                            thr_fold[level] = default_threshold
                        fold_thresholds[level].append(thr_fold[level])

                fold_probs = {level: probs_by_level[level][eval_fold_indices] for level in LEVELS}
                fold_decoded = apply_top_down_threshold_decode(
                    fold_probs,
                    thr_fold,
                    parent_child_maps,
                    fallback_top1_ec1=fallback_top1_ec1,
                    fallback_margin_ratio=fallback_margin_ratio,
                    fallback_min_prob=fallback_min_prob,
                    fallback_min_prob_ratio=fallback_min_prob_ratio,
                )
                for level in LEVELS:
                    oof_preds[level][eval_fold_indices] = fold_decoded[level]

            for level in LEVELS:
                calibrated_thresholds[level] = _aggregate_fold_thresholds(
                    fold_thresholds[level],
                    int(probs_by_level[level].shape[1]),
                    default_threshold,
                )
            decoded_for_hierarchy = oof_preds
            eval_indices_by_level = {
                level: _known_level_indices(targets_by_level[level]) for level in LEVELS
            }
            cal_count_by_level = {
                level: int(round(np.mean(fold_cal_sizes[level]))) if fold_cal_sizes[level] else 0
                for level in LEVELS
            }
            eval_probs_source = probs_by_level
            eval_targets_source = targets_by_level
            eval_preds_source = oof_preds
        else:
            if calibrated_mode:
                cal_indices, eval_indices = _validation_calibration_indices(sample_count, micro_cfg)
                cal_count_by_level = {}
                if use_joint_td and cal_indices.size > 0:
                    calibrated_thresholds.update(
                        optimize_joint_top_down_thresholds(
                            {lv: targets_by_level[lv][cal_indices] for lv in LEVELS},
                            {lv: probs_by_level[lv][cal_indices] for lv in LEVELS},
                            parent_child_maps,
                            steps=int(micro_cfg.get("threshold_steps", 196)),
                            default_threshold=default_threshold,
                            min_threshold=float(micro_cfg.get("threshold_min", 0.02)),
                            max_threshold=float(micro_cfg.get("threshold_max", 0.995)),
                            fallback_top1_ec1=fallback_top1_ec1,
                            fallback_margin_ratio=fallback_margin_ratio,
                            fallback_min_prob=fallback_min_prob,
                            fallback_min_prob_ratio=fallback_min_prob_ratio,
                            ec4_objective_weight=joint_ec4_weight,
                            rounds=joint_rounds,
                        )
                    )
                    for level in LEVELS:
                        lv_cal_idx = _known_level_indices(targets_by_level[level], cal_indices)
                        cal_count_by_level[level] = int(
                            lv_cal_idx.size if eval_indices.size != sample_count else 0
                        )
                else:
                    for level in LEVELS:
                        level_support = None if class_supports is None else class_supports.get(level)
                        lv_cal_idx = _known_level_indices(targets_by_level[level], cal_indices)
                        if lv_cal_idx.size > 0:
                            calibrated_thresholds[level] = _threshold_for_level(
                                targets_by_level[level][lv_cal_idx],
                                probs_by_level[level][lv_cal_idx],
                                micro_cfg,
                                level_support,
                            )
                        else:
                            calibrated_thresholds[level] = default_threshold
                        cal_count_by_level[level] = int(
                            lv_cal_idx.size if eval_indices.size != sample_count else 0
                        )
            else:
                eval_indices = np.arange(sample_count, dtype=np.int64)
                for level in LEVELS:
                    calibrated_thresholds[level] = default_threshold
                cal_count_by_level = {level: 0 for level in LEVELS}

            eval_probs_source = {level: probs_by_level[level][eval_indices] for level in LEVELS}
            eval_targets_source = {level: targets_by_level[level][eval_indices] for level in LEVELS}
            eval_preds_source = apply_top_down_threshold_decode(
                eval_probs_source,
                calibrated_thresholds,
                parent_child_maps,
                fallback_top1_ec1=fallback_top1_ec1,
                fallback_margin_ratio=fallback_margin_ratio,
                fallback_min_prob=fallback_min_prob,
                fallback_min_prob_ratio=fallback_min_prob_ratio,
            )
            decoded_for_hierarchy = eval_preds_source
            eval_indices_by_level = {
                level: _known_level_indices(eval_targets_source[level]) for level in LEVELS
            }

        for level in LEVELS:
            eligible_count = int(_known_level_indices(targets_by_level[level]).size)
            metrics[f"val_{level}_eligible_sample_count"] = float(eligible_count)
            metrics[f"val_{level}_excluded_unknown_sample_count"] = float(sample_count - eligible_count)

            lv_eval_idx = eval_indices_by_level[level]
            eval_true = eval_targets_source[level][lv_eval_idx]
            eval_prob = eval_probs_source[level][lv_eval_idx]
            eval_pred = eval_preds_source[level][lv_eval_idx]
            level_threshold = calibrated_thresholds[level]
            calibration_count = int(cal_count_by_level[level])

            calibration_counts.append(calibration_count)
            evaluation_counts.append(int(eval_true.shape[0]))
            metrics[f"val_{level}_calibration_sample_count"] = float(calibration_count)
            metrics[f"val_{level}_evaluation_sample_count"] = float(eval_true.shape[0])
            metrics.update(_threshold_summary(f"val_{level}", level_threshold))

            prf = micro_prf1_metrics(
                eval_true,
                eval_prob,
                threshold=level_threshold,
                y_pred_override=eval_pred,
            )
            for key, value in prf.items():
                metrics[f"val_{level}_{key}"] = value
            p_list.append(prf["precision_micro"])
            r_list.append(prf["recall_micro"])
            f1_list.append(prf["f1_micro"])
            total_tp += prf["tp"]
            total_fp += prf["fp"]
            total_fn += prf["fn"]
    else:
        for level in LEVELS:
            level_prob = probs_by_level[level]
            level_true = targets_by_level[level]
            known_indices = _known_level_indices(level_true)
            metrics[f"val_{level}_eligible_sample_count"] = float(known_indices.size)
            metrics[f"val_{level}_excluded_unknown_sample_count"] = float(sample_count - known_indices.size)
            level_prob = level_prob[known_indices]
            level_true = level_true[known_indices]
            level_sample_count = int(known_indices.size)
            level_support = None if class_supports is None else class_supports.get(level)

            threshold_predictions = None
            if threshold_overrides is not None and level in threshold_overrides:
                level_threshold = threshold_overrides[level]
                eval_true = level_true
                eval_prob = level_prob
                calibration_count = 0
            elif calibrated_mode and threshold_cv_folds >= 2 and level_sample_count >= 2:
                used_cv_folds = max(used_cv_folds, min(max(threshold_cv_folds, 2), level_sample_count))
                threshold_predictions, level_threshold, calibration_count = _cross_fitted_threshold_predictions(
                    level_true,
                    level_prob,
                    micro_cfg,
                    level_support,
                )
                eval_true = level_true
                eval_prob = level_prob
            elif calibrated_mode:
                calibration_indices, evaluation_indices = _validation_calibration_indices(level_sample_count, micro_cfg)
                level_threshold = _threshold_for_level(
                    level_true[calibration_indices],
                    level_prob[calibration_indices],
                    micro_cfg,
                    level_support,
                )
                eval_true = level_true[evaluation_indices]
                eval_prob = level_prob[evaluation_indices]
                calibration_count = int(
                    calibration_indices.size if evaluation_indices.size != level_sample_count else 0
                )
            else:
                level_threshold = default_threshold
                eval_true = level_true
                eval_prob = level_prob
                calibration_count = 0

            calibrated_thresholds[level] = level_threshold
            calibration_counts.append(int(calibration_count))
            evaluation_counts.append(int(eval_true.shape[0]))
            metrics[f"val_{level}_calibration_sample_count"] = float(calibration_count)
            metrics[f"val_{level}_evaluation_sample_count"] = float(eval_true.shape[0])
            metrics.update(_threshold_summary(f"val_{level}", level_threshold))

            prf = micro_prf1_metrics(
                eval_true,
                eval_prob,
                threshold=level_threshold,
                y_pred_override=threshold_predictions,
            )
            for key, value in prf.items():
                metrics[f"val_{level}_{key}"] = value
            p_list.append(prf["precision_micro"])
            r_list.append(prf["recall_micro"])
            f1_list.append(prf["f1_micro"])
            total_tp += prf["tp"]
            total_fp += prf["fp"]
            total_fn += prf["fn"]

    metrics["val_calibration_sample_count"] = float(max(calibration_counts) if calibration_counts else 0)
    metrics["val_evaluation_sample_count"] = float(max(evaluation_counts) if evaluation_counts else sample_count)
    metrics["val_threshold_cv_folds"] = float(used_cv_folds if threshold_overrides is None else 0)
    metrics["val_mean_precision_micro"] = float(np.mean(p_list)) if p_list else 0.0
    metrics["val_mean_recall_micro"] = float(np.mean(r_list)) if r_list else 0.0
    metrics["val_mean_f1_micro"] = float(np.mean(f1_list)) if f1_list else 0.0
    overall_p = _safe_ratio(total_tp, total_tp + total_fp)
    overall_r = _safe_ratio(total_tp, total_tp + total_fn)
    metrics["val_overall_precision_micro"] = overall_p
    metrics["val_overall_recall_micro"] = overall_r
    metrics["val_overall_f1_micro"] = _safe_ratio(2.0 * overall_p * overall_r, overall_p + overall_r)
    metrics["val_overall_tp"] = total_tp
    metrics["val_overall_fp"] = total_fp
    metrics["val_overall_fn"] = total_fn

    violation_rate = hierarchy_violation_rate(
        probs_by_level,
        parent_child_maps,
        threshold=calibrated_thresholds,
        predictions=decoded_for_hierarchy,
    )
    metrics["val_hierarchy_violation_rate"] = float(violation_rate)
    metrics["val_hierarchy_consistency"] = float(
        parent_child_consistency_rate(
            probs_by_level,
            parent_child_maps,
            threshold=calibrated_thresholds,
            predictions=decoded_for_hierarchy,
        )
    )
    return metrics, calibrated_thresholds


def _evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: HierarchicalECLoss,
    device: torch.device,
    parent_child_maps: dict[str, list[tuple[int, int]]],
    distributed: DistributedContext,
    class_supports: dict[str, np.ndarray],
    metric_config: dict[str, object],
    threshold_overrides: dict[str, float | np.ndarray] | None = None,
) -> dict[str, float]:
    payload = _collect_validation_outputs(model, loader, criterion, device, distributed)
    return _compute_validation_metrics(
        payload,
        parent_child_maps,
        class_supports,
        metric_config,
        threshold_overrides=threshold_overrides,
        progress_label="Validation metrics",
    )


def _save_validation_payload(
    path: Path,
    validation_payload: dict[str, object],
    *,
    compressed: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {"val_loss": np.asarray([validation_payload["val_loss"]], dtype=np.float64)}
    probs = validation_payload["probs"]
    targets = validation_payload["targets"]
    for level in LEVELS:
        arrays[f"prob_{level}"] = np.asarray(probs[level], dtype=np.float32)
        arrays[f"target_{level}"] = np.asarray(targets[level], dtype=np.float32)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    if compressed:
        np.savez_compressed(tmp_path, **arrays)
    else:
        np.savez(tmp_path, **arrays)
    saved_tmp = tmp_path if tmp_path.exists() else tmp_path.with_suffix(tmp_path.suffix + ".npz")
    saved_tmp.replace(path)


def _load_validation_payload(path: str | Path) -> dict[str, object]:
    with np.load(path) as payload:
        return {
            "val_loss": float(payload["val_loss"][0]),
            "probs": {level: payload[f"prob_{level}"].copy() for level in LEVELS},
            "targets": {level: payload[f"target_{level}"].copy() for level in LEVELS},
        }


def _threshold_fbeta_values(
    metric_config: dict[str, object],
    class_support: np.ndarray | None,
    class_count: int,
) -> np.ndarray:
    default_beta = float(metric_config.get("threshold_fbeta", 1.0))
    values = np.full(int(class_count), default_beta, dtype=np.float64)
    if class_support is not None:
        support = np.asarray(class_support, dtype=np.float64).reshape(-1)
        if support.size != int(class_count):
            raise ValueError(f"class_support has {support.size} value(s), expected {class_count}")
        low_max_support = int(metric_config.get("low_max_support", 50))
        values[(support > 0) & (support <= low_max_support)] = float(
            metric_config.get("threshold_low_fbeta", default_beta)
        )
        values[support > low_max_support] = float(
            metric_config.get("threshold_high_fbeta", default_beta)
        )
    if np.any(values <= 0.0):
        raise ValueError("metrics threshold F-beta values must be positive")
    return values


def _threshold_for_level(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_config: dict[str, object],
    class_support: np.ndarray | None = None,
) -> float | np.ndarray:
    mode = str(metric_config.get("threshold_mode", "fixed")).lower()
    default_threshold = float(metric_config.get("threshold", 0.5))
    if int(y_true.shape[0]) == 0:
        if mode in {"auto", "per_class", "per_class_f1"}:
            return np.full(int(y_prob.shape[1]), default_threshold, dtype=np.float64)
        return default_threshold
    if mode in {"global", "global_micro_f1", "micro", "micro_f1"}:
        best_thr, _ = optimize_micro_f1_threshold(
            y_true,
            y_prob,
            steps=int(metric_config.get("threshold_steps", 181)),
            default_threshold=default_threshold,
            min_threshold=float(metric_config.get("threshold_min", 0.05)),
            max_threshold=float(metric_config.get("threshold_max", 0.95)),
        )
        return float(best_thr)
    if mode in {"auto", "per_class", "per_class_f1"}:
        beta_values = _threshold_fbeta_values(metric_config, class_support, y_prob.shape[1])
        fallback_mode = str(metric_config.get("threshold_unseen_fallback", "one")).lower()
        unseen_fallback_threshold = None
        if fallback_mode in {"global", "global_f1"}:
            observed_classes = y_true.sum(axis=0) > 0
            global_mask = observed_classes if observed_classes.any() else np.ones(y_prob.shape[1], dtype=bool)
            global_fallback = optimize_global_threshold(
                y_true[:, global_mask],
                y_prob[:, global_mask],
                steps=int(metric_config.get("threshold_steps", metric_config.get("fmax_steps", 101))),
                default_threshold=default_threshold,
                min_threshold=float(metric_config.get("threshold_min", 0.0)),
                max_threshold=float(metric_config.get("threshold_max", 1.0)),
                beta=float(metric_config.get("threshold_fbeta", 1.0)),
            )
            unseen_fallback_threshold = np.full(y_prob.shape[1], global_fallback, dtype=np.float64)
            if class_support is not None and np.unique(beta_values).size > 1:
                support = np.asarray(class_support, dtype=np.float64).reshape(-1)
                low_max_support = int(metric_config.get("low_max_support", 50))
                bucket_masks = (
                    (support > 0) & (support <= low_max_support),
                    support > low_max_support,
                )
                for bucket_mask in bucket_masks:
                    calibration_mask = bucket_mask & observed_classes
                    if not calibration_mask.any():
                        continue
                    bucket_beta = float(beta_values[calibration_mask][0])
                    unseen_fallback_threshold[bucket_mask] = optimize_global_threshold(
                        y_true[:, calibration_mask],
                        y_prob[:, calibration_mask],
                        steps=int(metric_config.get("threshold_steps", metric_config.get("fmax_steps", 101))),
                        default_threshold=default_threshold,
                        min_threshold=float(metric_config.get("threshold_min", 0.0)),
                        max_threshold=float(metric_config.get("threshold_max", 1.0)),
                        beta=bucket_beta,
                    )
        elif fallback_mode in {"default", "fixed"}:
            unseen_fallback_threshold = default_threshold
        elif fallback_mode not in {"one", "1"}:
            raise ValueError(f"Unsupported metrics.threshold_unseen_fallback: {fallback_mode}")
        return optimize_per_class_thresholds(
            y_true,
            y_prob,
            steps=int(metric_config.get("threshold_steps", metric_config.get("fmax_steps", 101))),
            default_threshold=default_threshold,
            min_threshold=float(metric_config.get("threshold_min", 0.0)),
            max_threshold=float(metric_config.get("threshold_max", 1.0)),
            unseen_fallback_threshold=unseen_fallback_threshold,
            beta=beta_values,
        )
    return default_threshold


def _validation_calibration_indices(
    sample_count: int,
    metric_config: dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(int(sample_count), dtype=np.int64)
    fraction = float(metric_config.get("threshold_calibration_fraction", 0.0))
    if fraction <= 0.0 or sample_count < 2:
        return indices, indices
    if fraction >= 1.0:
        raise ValueError("metrics.threshold_calibration_fraction must be less than 1.0")
    rng = np.random.default_rng(int(metric_config.get("threshold_calibration_seed", 42)))
    shuffled = rng.permutation(indices)
    calibration_count = min(max(int(round(sample_count * fraction)), 1), sample_count - 1)
    return np.sort(shuffled[:calibration_count]), np.sort(shuffled[calibration_count:])


def _known_level_indices(
    targets: np.ndarray,
    candidate_indices: np.ndarray | None = None,
) -> np.ndarray:
    values = np.asarray(targets)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2-D EC target matrix, got shape {values.shape}")
    indices = (
        np.arange(values.shape[0], dtype=np.int64)
        if candidate_indices is None
        else np.asarray(candidate_indices, dtype=np.int64).reshape(-1)
    )
    if indices.size == 0:
        return indices
    return indices[values[indices].sum(axis=1) > 0]


def _cross_fitted_threshold_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_config: dict[str, object],
    class_support: np.ndarray | None = None,
) -> tuple[np.ndarray, float | np.ndarray, int]:
    sample_count = int(y_true.shape[0])
    folds = min(max(int(metric_config.get("core_threshold_cv_folds", 0)), 2), sample_count)
    rng = np.random.default_rng(int(metric_config.get("threshold_calibration_seed", 42)))
    shuffled = rng.permutation(np.arange(sample_count, dtype=np.int64))
    predictions = np.zeros_like(y_true, dtype=np.uint8)
    threshold_values: list[np.ndarray] = []
    scalar_thresholds: list[float] = []
    all_scalar = True
    calibration_sizes: list[int] = []
    all_indices = np.arange(sample_count, dtype=np.int64)
    for evaluation_indices in np.array_split(shuffled, folds):
        calibration_mask = np.ones(sample_count, dtype=bool)
        calibration_mask[evaluation_indices] = False
        calibration_indices = all_indices[calibration_mask]
        threshold = _threshold_for_level(
            y_true[calibration_indices],
            y_prob[calibration_indices],
            metric_config,
            class_support,
        )
        if np.isscalar(threshold):
            thr_val = float(threshold)
            predictions[evaluation_indices] = (y_prob[evaluation_indices] >= thr_val).astype(np.uint8)
            scalar_thresholds.append(thr_val)
        else:
            all_scalar = False
            threshold_array = _threshold_values_for_metrics(threshold, y_prob.shape[1])
            predictions[evaluation_indices] = (y_prob[evaluation_indices] >= threshold_array).astype(np.uint8)
            threshold_values.append(threshold_array.reshape(-1))
        calibration_sizes.append(int(calibration_indices.size))
    if all_scalar and scalar_thresholds:
        return predictions, float(np.mean(scalar_thresholds)), int(round(np.mean(calibration_sizes)))
    return predictions, np.mean(np.stack(threshold_values, axis=0), axis=0), int(round(np.mean(calibration_sizes)))


def _threshold_summary(prefix: str, threshold: float | np.ndarray) -> dict[str, float]:
    values = np.asarray(threshold, dtype=np.float64).reshape(-1)
    return {
        f"{prefix}_threshold_mean": float(values.mean()) if values.size else 0.0,
        f"{prefix}_threshold_min": float(values.min()) if values.size else 0.0,
        f"{prefix}_threshold_max": float(values.max()) if values.size else 0.0,
    }


def _compute_metrics_from_cache(
    payload_path: str,
    parent_child_maps: dict[str, list[tuple[int, int]]],
    class_supports: dict[str, np.ndarray],
    metric_config: dict[str, object],
    *,
    epoch: int,
    train_loss: float,
    cleanup_payload: bool,
) -> dict[str, float]:
    validation_payload = _load_validation_payload(payload_path)
    metrics = _compute_validation_metrics(
        validation_payload,
        parent_child_maps,
        class_supports,
        metric_config,
        progress_label=f"Epoch {epoch:03d} metrics",
    )
    metrics["epoch"] = float(epoch)
    metrics["train_loss"] = float(train_loss)
    metrics["metrics_status"] = "full"
    metrics["metrics_profile"] = "full"
    if cleanup_payload:
        Path(payload_path).unlink(missing_ok=True)
    return metrics


@dataclass
class PendingMetricJob:
    epoch: int
    future: Future
    checkpoint_path: Path


class AsyncMetricScheduler:
    def __init__(
        self,
        *,
        metrics_dir: Path,
        parent_child_maps: dict[str, list[tuple[int, int]]],
        class_supports: dict[str, np.ndarray],
        metric_config: dict[str, object],
    ):
        self.metrics_dir = metrics_dir
        self.parent_child_maps = parent_child_maps
        self.class_supports = class_supports
        self.metric_config = metric_config
        self.cache_dir = metrics_dir / "validation_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.executor = ThreadPoolExecutor(max_workers=max(int(metric_config.get("async_workers", 2)), 1))
        self.pending: list[PendingMetricJob] = []
        self.max_pending = max(int(metric_config.get("max_pending", 8)), 1)
        self._last_backlog_notice = 0

    def submit(
        self,
        *,
        epoch: int,
        train_loss: float,
        validation_payload: dict[str, object],
        checkpoint_path: Path,
    ) -> list[tuple[dict[str, float], Path]]:
        completed = self.drain(block=False)
        if len(self.pending) >= self.max_pending and len(self.pending) != self._last_backlog_notice:
            self._last_backlog_notice = len(self.pending)
            logging.info(
                "Async metric backlog has %s pending job(s), exceeding metrics.max_pending=%s. "
                "Waiting for one metric job before queuing epoch %s.",
                len(self.pending),
                self.max_pending,
                epoch,
            )
        if len(self.pending) >= self.max_pending:
            completed.extend(self.drain(block=True, count=1))
        payload_path = self.cache_dir / f"epoch_{epoch:05d}.npz"
        _save_validation_payload(
            payload_path,
            validation_payload,
            compressed=bool(self.metric_config.get("cache_compressed", False)),
        )
        future = self.executor.submit(
            _compute_metrics_from_cache,
            str(payload_path),
            self.parent_child_maps,
            self.class_supports,
            self.metric_config,
            epoch=epoch,
            train_loss=train_loss,
            cleanup_payload=not bool(self.metric_config.get("keep_prediction_cache", False)),
        )
        self.pending.append(PendingMetricJob(epoch=epoch, future=future, checkpoint_path=checkpoint_path))
        return completed

    def drain(self, *, block: bool = False, count: int | None = None) -> list[tuple[dict[str, float], Path]]:
        completed: list[tuple[dict[str, float], Path]] = []
        if not block:
            remaining: list[PendingMetricJob] = []
            for index, job in enumerate(self.pending):
                if job.future.done():
                    metrics = job.future.result()
                    completed.append((metrics, job.checkpoint_path))
                    if count is not None and len(completed) >= count:
                        remaining.extend(self.pending[index + 1 :])
                        break
                else:
                    remaining.append(job)
            self.pending = remaining
            return completed
        while self.pending:
            job = self.pending.pop(0)
            metrics = job.future.result()
            completed.append((metrics, job.checkpoint_path))
            if count is not None and len(completed) >= count:
                break
        return completed

    def close(self) -> list[tuple[dict[str, float], Path]]:
        completed = self.drain(block=True)
        self.executor.shutdown(wait=True)
        return completed


def _is_better(value: float, best: float | None, mode: str) -> bool:
    if best is None:
        return True
    return value < best if mode == "min" else value > best


def _monitor_uses_core_metrics(monitor_metric: str) -> bool:
    core_metric_names = {
        "val_core_selection_score",
        "val_core_ec4_selection_score",
        "val_ec4_auprc_micro",
        "val_ec4_f1_macro",
        "val_ec4_single_label_f1_macro",
    }
    if monitor_metric in core_metric_names:
        return True
    core_suffixes = (
        "_auprc_micro",
        "_f1_macro",
        "_f1_macro_observed",
        "_f1_micro",
        "_precision_macro",
        "_precision_macro_observed",
        "_precision_micro",
        "_recall_macro",
        "_recall_macro_observed",
        "_recall_micro",
        "_single_label_accuracy",
        "_single_label_f1_macro",
        "_single_label_f1_micro",
        "_single_label_f1_weighted",
        "_single_label_precision_macro",
        "_single_label_precision_micro",
        "_single_label_precision_weighted",
        "_single_label_recall_macro",
        "_single_label_recall_micro",
        "_single_label_recall_weighted",
    )
    return any(
        monitor_metric.startswith(f"val_{level}_") and monitor_metric.endswith(core_suffixes)
        for level in LEVELS
    )


def _metrics_can_update_monitor(metrics: dict[str, float], monitor_metric: str) -> bool:
    status = str(metrics.get("metrics_status", "full")).lower()
    if status in {"pending", "skipped"}:
        return False
    if status == "micro":
        return monitor_metric in metrics
    if _monitor_uses_core_metrics(monitor_metric) and status != "core":
        return False
    return monitor_metric in metrics


def _staged_lr_multiplier(train_config: dict, epoch: int) -> float:
    staged = train_config.get("staged_training", {}) or {}
    if not bool(staged.get("enabled", False)):
        return 1.0
    end_to_end_start_epoch = max(int(staged.get("end_to_end_start_epoch", 1)), 1)
    end_to_end_lr_scale = float(staged.get("end_to_end_lr_scale", 1.0))
    if not 0.0 < end_to_end_lr_scale <= 1.0:
        raise ValueError(
            "train.staged_training.end_to_end_lr_scale must satisfy 0 < value <= 1"
        )
    return end_to_end_lr_scale if int(epoch) >= end_to_end_start_epoch else 1.0


def _make_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    train_config: dict,
    *,
    epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    mode = str(train_config.get("lr_scheduler", "none")).lower()
    if mode in {"", "none", "off", "false"}:
        return None
    if mode not in {"warmup_cosine", "cosine"}:
        raise ValueError(f"Unsupported train.lr_scheduler: {mode}")
    warmup_epochs = int(train_config.get("warmup_epochs", 0)) if mode == "warmup_cosine" else 0
    min_lr_ratio = float(train_config.get("min_lr_ratio", 0.05))
    if warmup_epochs < 0 or warmup_epochs >= epochs:
        raise ValueError("train.warmup_epochs must satisfy 0 <= warmup_epochs < train.epochs")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("train.min_lr_ratio must satisfy 0 <= min_lr_ratio <= 1")

    def scale(epoch_index: int) -> float:
        if warmup_epochs > 0 and epoch_index < warmup_epochs:
            base_scale = float(epoch_index + 1) / float(warmup_epochs)
        else:
            cosine_epochs = max(epochs - warmup_epochs - 1, 1)
            progress = min(max((epoch_index - warmup_epochs) / cosine_epochs, 0.0), 1.0)
            base_scale = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (
                1.0 + math.cos(math.pi * progress)
            )
        return base_scale * _staged_lr_multiplier(train_config, epoch_index + 1)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=scale)


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    wrapped = getattr(model, "module", model)
    return getattr(wrapped, "_orig_mod", wrapped)


def _model_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return _unwrap_model(model).state_dict()


class ModelEMA:
    """FP32 Exponential Moving Average shadow model with exponential warmup schedule."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        decay: float = 0.997,
        warmup_steps: int = 200,
        eval_with_ema: bool = True,
        device: torch.device | None = None,
    ) -> None:
        if not 0.0 < float(decay) < 1.0:
            raise ValueError(f"train.ema.decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.warmup_steps = max(int(warmup_steps), 0)
        self.eval_with_ema = bool(eval_with_ema)
        self.num_updates = 0
        raw = _unwrap_model(model)
        self.module = copy.deepcopy(raw).float()
        if device is not None:
            self.module.to(device)
        self.module.eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    def effective_decay(self) -> float:
        if self.warmup_steps <= 0:
            return self.decay
        return self.decay * (1.0 - math.exp(-float(self.num_updates) / float(self.warmup_steps)))

    @torch.no_grad()
    def sync_from(self, model: torch.nn.Module) -> None:
        raw = _unwrap_model(model)
        for ema_p, src_p in zip(self.module.parameters(), raw.parameters()):
            ema_p.copy_(src_p.detach().to(device=ema_p.device, dtype=ema_p.dtype))
        for ema_b, src_b in zip(self.module.buffers(), raw.buffers()):
            ema_b.copy_(src_b.detach().to(device=ema_b.device, dtype=ema_b.dtype))

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.num_updates += 1
        d = self.effective_decay()
        raw = _unwrap_model(model)
        for ema_p, src_p in zip(self.module.parameters(), raw.parameters()):
            if src_p.is_floating_point():
                ema_p.mul_(d).add_(src_p.detach().to(device=ema_p.device, dtype=ema_p.dtype), alpha=1.0 - d)
            else:
                ema_p.copy_(src_p.detach().to(device=ema_p.device, dtype=ema_p.dtype))
        for ema_b, src_b in zip(self.module.buffers(), raw.buffers()):
            ema_b.copy_(src_b.detach().to(device=ema_b.device, dtype=ema_b.dtype))

    def state_dict(self) -> dict[str, object]:
        return {
            "module_state_dict": self.module.state_dict(),
            "num_updates": int(self.num_updates),
            "decay": float(self.decay),
            "warmup_steps": int(self.warmup_steps),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.module.load_state_dict(state["module_state_dict"])
        self.num_updates = int(state.get("num_updates", 0))


def _make_ema(model: torch.nn.Module, train_config: dict, device: torch.device) -> ModelEMA | None:
    raw = train_config.get("ema", {})
    if isinstance(raw, bool):
        enabled = raw
        cfg: dict[str, object] = {}
    else:
        cfg = raw if isinstance(raw, dict) else {}
        enabled = bool(cfg.get("enabled", False))
    if not enabled:
        return None
    return ModelEMA(
        model,
        decay=float(cfg.get("decay", 0.997)),
        warmup_steps=int(cfg.get("warmup_steps", 200)),
        eval_with_ema=bool(cfg.get("eval_with_ema", True)),
        device=device,
    )


def _build_optimizer_param_groups(
    model: torch.nn.Module,
    *,
    weight_decay: float,
    decoupled: bool = True,
) -> list[dict[str, object]]:
    wrapped = _unwrap_model(model)
    if not decoupled or weight_decay <= 0.0:
        params = [p for p in wrapped.parameters() if p.requires_grad]
        return [{"params": params, "weight_decay": float(weight_decay)}]
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in wrapped.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        is_no_decay = (
            param.ndim < 2
            or name.endswith(".bias")
            or "norm" in lname
            or "scale" in lname
            or "gate" in lname
            or "bias" in lname
        )
        if is_no_decay:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups: list[dict[str, object]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def _save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    epoch: int,
    metrics: dict[str, float],
    config: dict,
    label_maps: dict[str, dict[str, int]],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    ema: ModelEMA | None = None,
    use_ema_as_model: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_state = _model_state_dict(model)
    save_ema_primary = bool(use_ema_as_model and ema is not None)
    payload: dict[str, object] = {
        "epoch": epoch,
        "model_state_dict": ema.module.state_dict() if save_ema_primary else raw_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": lr_scheduler.state_dict() if lr_scheduler is not None else None,
        "metrics": metrics,
        "config": config,
        "label_maps": label_maps,
        "parent_child_maps": parent_child_maps,
        "weights_source": "ema" if save_ema_primary else "raw",
    }
    if ema is not None:
        payload["ema_state_dict"] = ema.state_dict()
        if save_ema_primary:
            payload["raw_model_state_dict"] = raw_state
    torch.save(payload, path)


def _copy_checkpoint_with_metrics(src: Path, dst: Path, metrics: dict[str, float]) -> None:
    checkpoint = torch.load(src, map_location="cpu", weights_only=False)
    checkpoint["metrics"] = metrics
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, dst)


def _resolve_resume_checkpoint(resume_checkpoint: str | None, last_path: Path) -> Path | None:
    if resume_checkpoint is None or str(resume_checkpoint).strip() == "":
        return None
    value = str(resume_checkpoint).strip()
    if value.lower() in {"1", "true", "yes", "last", "auto"}:
        return last_path
    return Path(value).expanduser()


def _sync_scheduler_to_completed_epoch(
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    completed_epoch: int,
) -> None:
    if lr_scheduler is None:
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(max(int(completed_epoch), 0)):
            lr_scheduler.step()


def _load_training_history(
    metrics_jsonl: Path,
    *,
    monitor_metric: str,
    monitor_mode: str,
    monitor_start_epoch: int = 1,
) -> tuple[list[dict[str, float]], int, float | None, int]:
    history: list[dict[str, float]] = []
    if not metrics_jsonl.exists():
        return history, 0, None, 0
    for line in metrics_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            history.append(json.loads(line))
        except json.JSONDecodeError:
            logging.warning("Skipping malformed metric history line in %s", metrics_jsonl)
    best_epoch = 0
    best_value: float | None = None
    epochs_without_improvement = 0
    for metrics in history:
        if int(metrics.get("epoch", 0)) < int(monitor_start_epoch):
            continue
        if not _metrics_can_update_monitor(metrics, monitor_metric):
            continue
        value = float(metrics[monitor_metric])
        if _is_better(value, best_value, monitor_mode):
            best_value = value
            best_epoch = int(metrics.get("epoch", 0))
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
    return history, best_epoch, best_value, epochs_without_improvement


def _archive_fresh_start_metric_history(
    metrics_dir: Path,
    metrics_jsonl: Path,
    summary_path: Path,
) -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_dir = metrics_dir / "archived_metric_history"
    archive_dir.mkdir(parents=True, exist_ok=True)
    if metrics_jsonl.exists():
        archive_path = archive_dir / f"{metrics_jsonl.stem}_{timestamp}{metrics_jsonl.suffix}"
        metrics_jsonl.replace(archive_path)
        logging.info("Archived existing metric history for fresh training start: %s", archive_path)
    if summary_path.exists():
        archive_path = archive_dir / f"{summary_path.stem}_{timestamp}{summary_path.suffix}"
        summary_path.replace(archive_path)
        logging.info("Archived existing training summary for fresh training start: %s", archive_path)


def _metric_full_interval(metric_config: dict[str, object]) -> int:
    value = metric_config.get("full_interval", metric_config.get("interval", 1))
    try:
        return max(int(value), 0)
    except (TypeError, ValueError):
        return 1


def _should_compute_full_metrics(
    epoch: int,
    total_epochs: int,
    *,
    interval: int,
    first_epoch: bool,
) -> bool:
    if interval <= 0:
        return False
    if interval <= 1:
        return True
    return epoch == total_epochs or (first_epoch and epoch == 1) or (epoch % interval == 0)


def _load_training_checkpoint(
    checkpoint_path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    device: torch.device,
    load_optimizer_state: bool = True,
    ema: ModelEMA | None = None,
) -> int:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    wrapped_model = _unwrap_model(model)
    wrapped_model.load_state_dict(checkpoint["model_state_dict"])
    if ema is not None:
        ema_state = checkpoint.get("ema_state_dict")
        if isinstance(ema_state, dict) and "module_state_dict" in ema_state:
            ema.load_state_dict(ema_state)
        else:
            ema.sync_from(model)
    if load_optimizer_state:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    completed_epoch = int(checkpoint.get("epoch", 0))
    _sync_scheduler_to_completed_epoch(lr_scheduler, completed_epoch)
    return completed_epoch


def _load_model_checkpoint(
    checkpoint_path: Path,
    *,
    model: torch.nn.Module,
    device: torch.device,
    strict: bool = True,
    target_label_maps: dict[str, dict[str, int]] | None = None,
    remap_label_heads: bool = False,
) -> dict[str, object]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    wrapped_model = getattr(model, "module", model)
    checkpoint_state = checkpoint["model_state_dict"]
    if strict:
        wrapped_model.load_state_dict(checkpoint_state)
        return checkpoint
    model_state = wrapped_model.state_dict()
    remapped_rows: dict[str, int] = {}
    source_label_maps = checkpoint.get("label_maps") or {}
    if remap_label_heads and source_label_maps and target_label_maps:
        checkpoint_state = dict(checkpoint_state)
        output_keys = {
            level: (
                f"hierarchical_reaction_conditioning.heads.{level}.3.weight",
                f"hierarchical_reaction_conditioning.heads.{level}.3.bias",
            )
            for level in LEVELS
        }
        for level, keys in output_keys.items():
            source_map = source_label_maps.get(level) or {}
            target_map = target_label_maps.get(level) or {}
            matching_labels = sorted(set(source_map) & set(target_map))
            for name in keys:
                source_value = checkpoint_state.get(name)
                target_value = model_state.get(name)
                if source_value is None or target_value is None:
                    continue
                if tuple(source_value.shape[1:]) != tuple(target_value.shape[1:]):
                    continue
                remapped_value = target_value.clone()
                copied = 0
                for label in matching_labels:
                    source_index = int(source_map[label])
                    target_index = int(target_map[label])
                    if source_index >= source_value.shape[0] or target_index >= target_value.shape[0]:
                        continue
                    remapped_value[target_index].copy_(source_value[source_index])
                    copied += 1
                if copied:
                    checkpoint_state[name] = remapped_value
                    remapped_rows[name] = copied
    compatible_state = {}
    skipped_keys: dict[str, str] = {}
    for name, value in checkpoint_state.items():
        if remap_label_heads and name.endswith("_parent_index"):
            skipped_keys[name] = "retained target parent-child map"
            continue
        if name not in model_state:
            skipped_keys[name] = "unexpected"
            continue
        if tuple(model_state[name].shape) != tuple(value.shape):
            skipped_keys[name] = f"shape {tuple(value.shape)} -> {tuple(model_state[name].shape)}"
            continue
        compatible_state[name] = value
    load_result = wrapped_model.load_state_dict(compatible_state, strict=False)
    checkpoint["loaded_model_state_key_count"] = len(compatible_state)
    checkpoint["skipped_model_state_keys"] = skipped_keys
    checkpoint["missing_model_state_keys"] = list(load_result.missing_keys)
    checkpoint["unexpected_model_state_keys"] = list(load_result.unexpected_keys)
    checkpoint["remapped_model_state_rows"] = remapped_rows
    return checkpoint


def run_train(
    config: dict,
    dry_run: bool = False,
    *,
    limit: int | None = None,
    epochs_override: int | None = None,
    device_override: str | None = None,
    repair_labels: bool = False,
    distributed: bool | None = None,
    resume_checkpoint: str | None = None,
    init_checkpoint: str | None = None,
) -> dict[str, object]:
    train_start_wall = time.monotonic()
    ensure_dirs(config)
    train_config = config.get("train", {}) or {}
    raw_wall_limit = os.environ.get("CATREE_MAX_WALL_SECONDS")
    if raw_wall_limit in {None, ""}:
        raw_wall_limit = train_config.get("max_wall_seconds")
    max_wall_seconds = float(raw_wall_limit) if raw_wall_limit not in {None, "", 0, "0"} else 0.0
    wall_signal_state = {"triggered": False}
    prev_sigusr1_handler = None
    has_sigusr1 = hasattr(signal, "SIGUSR1")
    if has_sigusr1:
        def _handle_wall_signal(signum, frame):  # pragma: no cover - OS signal
            wall_signal_state["triggered"] = True

        try:
            prev_sigusr1_handler = signal.signal(signal.SIGUSR1, _handle_wall_signal)
        except (ValueError, OSError):
            prev_sigusr1_handler = None
    configured_init_checkpoint = train_config.get("init_checkpoint")
    if resume_checkpoint is None and init_checkpoint is None and configured_init_checkpoint:
        init_checkpoint = str(configured_init_checkpoint)
    if resume_checkpoint and init_checkpoint:
        raise ValueError("--resume and --init-checkpoint are mutually exclusive")
    _configure_cpu_threads(train_config)
    distributed_context = _init_distributed(train_config, distributed)
    try:
        artifact_context = training_artifact_context(config) if distributed_context.is_main else None
        if distributed_context.enabled:
            payload = [artifact_context]
            dist.broadcast_object_list(payload, src=0)
            artifact_context = payload[0]
        synchronize_training_artifact_config(config, artifact_context)
        if distributed_context.is_main:
            ensure_dirs(config)
        _barrier(distributed_context)

        _seed_everything(int(train_config.get("seed", 42)) + distributed_context.rank)
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        _log_main(distributed_context, "Stage | name=setup | status=started | action=prepare splits and labels")
        if repair_labels and distributed_context.is_main:
            repair_stats = repair_graph_labels(config)
            logging.info("Graph label repair before training: %s", repair_stats)
        _barrier(distributed_context)

        if distributed_context.enabled:
            if distributed_context.is_main:
                load_or_create_splits(config, limit=limit)
                _load_label_maps(config)
            _barrier(distributed_context)
        split_paths = load_or_create_splits(config, limit=limit)
        label_maps, parent_child_maps = _load_label_maps(config)
        metric_config = _metric_config(config)
        _configure_warning_filters(metric_config)
        if not bool(train_config.get("dynamic_label_encoding", False)):
            _validate_label_shapes(split_paths["train"] + split_paths["val"], label_maps)
        if distributed_context.is_main:
            artifact_inputs = write_training_run_inputs(
                config,
                split_paths=split_paths,
                label_maps=label_maps,
            )
            if artifact_inputs:
                logging.info("Tagged training inputs saved: %s", artifact_inputs)
        _barrier(distributed_context)
        _log_main(
            distributed_context,
            "Stage | name=setup | status=labels_ready | train=%s val=%s test=%s",
            len(split_paths["train"]),
            len(split_paths["val"]),
            len(split_paths["test"]),
        )
        if dry_run:
            _log_main(distributed_context, "Stage | name=dry_run | status=completed | action=no model training started")
            return {
                "status": "dry_run",
                "distributed": distributed_context.enabled,
                "rank": distributed_context.rank,
                "world_size": distributed_context.world_size,
                "splits": {key: len(value) for key, value in split_paths.items()},
                "num_classes": {level: len(label_maps[level]) for level in LEVELS},
            }

        _log_main(distributed_context, "Stage | name=setup | status=started | action=calculate class supports")
        class_supports = _label_supports_from_csv(config, label_maps, split_paths["train"])
        device = _resolve_device(train_config, device_override, distributed_context)
        _log_main(distributed_context, "Stage | name=setup | status=started | action=build model | device=%s", device)
        model = _make_model(config, label_maps, parent_child_maps).to(device)
        if init_checkpoint:
            init_path = Path(str(init_checkpoint)).expanduser()
            init_strict = bool(train_config.get("init_checkpoint_strict", True))
            init_remap_label_heads = bool(
                train_config.get("init_checkpoint_remap_label_heads", False)
            )
            _log_main(
                distributed_context,
                "Stage | name=initialization | status=started | action=load model weights | checkpoint=%s | strict=%s",
                init_path,
                init_strict,
            )
            init_payload = _load_model_checkpoint(
                init_path,
                model=model,
                device=device,
                strict=init_strict,
                target_label_maps=label_maps,
                remap_label_heads=init_remap_label_heads,
            )
            _log_main(
                distributed_context,
                "Stage | name=initialization | status=completed | source_epoch=%s | checkpoint=%s | loaded_keys=%s | skipped_keys=%s",
                int(init_payload.get("epoch", 0)),
                init_path,
                init_payload.get("loaded_model_state_key_count", "all"),
                len(init_payload.get("skipped_model_state_keys", {})),
            )
            remapped_rows = init_payload.get("remapped_model_state_rows", {})
            if remapped_rows:
                _log_main(
                    distributed_context,
                    "Label-aware initialization | remapped=%s",
                    ", ".join(f"{name}:{count}" for name, count in sorted(remapped_rows.items())),
                )
        trainable_summary = _configure_trainable_parameters(model, train_config.get("trainable_parameter_patterns"))
        _log_main(
            distributed_context,
            "Stage | name=parameter_selection | status=completed | trainable=%s frozen=%s total=%s patterns=%s",
            trainable_summary["trainable_count"],
            trainable_summary["frozen_count"],
            trainable_summary["total_count"],
            ",".join(trainable_summary["patterns"]) if trainable_summary["patterns"] else "<all>",
        )
        if bool(train_config.get("compile", False)) and hasattr(torch, "compile"):
            _log_main(distributed_context, "Compiling model with torch.compile(dynamic=True)")
            model = torch.compile(model, dynamic=True)
        if distributed_context.enabled:
            ddp_kwargs = {
                "find_unused_parameters": bool(train_config.get("find_unused_parameters", False)),
                "broadcast_buffers": bool(train_config.get("broadcast_buffers", False)),
            }
            if device.type == "cuda":
                ddp_kwargs["device_ids"] = [distributed_context.local_rank]
                ddp_kwargs["output_device"] = distributed_context.local_rank
            model = DistributedDataParallel(model, **ddp_kwargs)
        ema = _make_ema(model, train_config, device)
        num_classes = {level: len(label_maps[level]) for level in LEVELS}
        criterion = _make_loss(
            config,
            parent_child_maps,
            class_supports,
            train_sample_count=len(split_paths["train"]),
            num_classes=num_classes,
        ).to(device)
        weight_decay = float(train_config.get("weight_decay", 5e-4))
        decoupled_wd = bool(train_config.get("decoupled_weight_decay", True))
        param_groups = _build_optimizer_param_groups(
            model,
            weight_decay=weight_decay,
            decoupled=decoupled_wd,
        )
        adamw_kwargs: dict[str, Any] = {
            "lr": float(train_config.get("learning_rate", 1e-3)),
        }
        if device.type == "cuda" and bool(train_config.get("fused_optimizer", True)):
            try:
                optimizer = torch.optim.AdamW(param_groups, fused=True, **adamw_kwargs)
            except (TypeError, RuntimeError):
                optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)
        else:
            optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)
        _log_main(
            distributed_context,
            "Stage | name=setup | status=started | action=build train and validation loaders | loss=%s",
            str((config.get("loss", {}) or {}).get("primary_loss", "focal_bce")),
        )
        train_loader, train_sampler = _make_loader(
            split_paths["train"],
            config,
            shuffle=True,
            distributed=distributed_context,
            distributed_train=True,
            class_supports=class_supports,
            label_maps=label_maps,
            dataset_name="train",
        )
        eval_batch_size = int(
            train_config.get("eval_batch_size") or max(int(train_config.get("batch_size", 32)) * 2, 32)
        )
        distributed_eval = bool(distributed_context.enabled and train_config.get("distributed_eval", True))
        val_loader, _ = _make_loader(
            split_paths["val"],
            config,
            shuffle=False,
            distributed=distributed_context,
            distributed_train=False,
            distributed_eval=distributed_eval,
            batch_size_override=eval_batch_size,
            class_supports=class_supports,
            label_maps=label_maps,
            dataset_name="train",
        )
        _log_main(
            distributed_context,
            "Stage | name=setup | status=completed | train_batches=%s val_batches=%s",
            len(train_loader),
            len(val_loader),
        )
        epochs = int(epochs_override or train_config.get("epochs", 100))
        lr_scheduler = _make_lr_scheduler(optimizer, train_config, epochs=epochs)
        amp = bool(train_config.get("amp", torch.cuda.is_available())) and device.type == "cuda"
        amp_dtype = _resolve_amp_dtype(train_config, device) if amp else torch.float32
        scaler = _make_grad_scaler(amp and amp_dtype == torch.float16)
        parameter_norm_guard = _make_parameter_norm_guard(model, train_config)
        grad_clip_norm = train_config.get("gradient_clip_norm", 1.0)
        grad_clip_norm = None if grad_clip_norm is None else float(grad_clip_norm)
        monitor_metric = str(train_config.get("monitor_metric", "val_ec4_f1_micro"))
        monitor_mode = str(train_config.get("monitor_mode", "max")).lower()
        if monitor_mode not in {"min", "max"}:
            raise ValueError("train.monitor_mode must be 'min' or 'max'")
        monitor_start_epoch = max(int(train_config.get("monitor_start_epoch", 1)), 1)
        if monitor_start_epoch > epochs:
            raise ValueError("train.monitor_start_epoch must not exceed train.epochs")
        log_interval = int(train_config.get("log_interval", 0))
        early_stopping_patience = train_config.get("early_stopping_patience")
        early_stopping_patience = None if early_stopping_patience in {None, 0, "0"} else int(early_stopping_patience)

        checkpoint_dir = Path(config["storage"]["checkpoint_dir"])
        metrics_dir = Path(config["storage"]["metrics_dir"])
        if distributed_context.is_main:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            metrics_dir.mkdir(parents=True, exist_ok=True)
        _barrier(distributed_context)
        metrics_jsonl = metrics_dir / artifact_filename(config, "training_metrics.jsonl")
        summary_path = metrics_dir / artifact_filename(config, "training_summary.json")
        best_path = checkpoint_dir / artifact_filename(config, "best.pt")
        last_path = checkpoint_dir / artifact_filename(config, "last.pt")
        async_metrics = bool(metric_config.get("async", False))
        metric_full_interval = _metric_full_interval(metric_config)
        metric_full_first_epoch = bool(metric_config.get("full_first_epoch", True))
        metric_profile = str(metric_config.get("profile", "micro")).strip().lower()
        micro_metrics_enabled = metric_profile in {"micro", "micro_prf1", "prf1"}
        core_metrics_enabled = metric_profile in {"fast", "core", "core_full", "hybrid"}
        pending_checkpoint_dir = checkpoint_dir / artifact_filename(config, "pending_metrics")
        metric_scheduler = (
            AsyncMetricScheduler(
                metrics_dir=metrics_dir,
                parent_child_maps=parent_child_maps,
                class_supports=class_supports,
                metric_config=metric_config,
            )
            if async_metrics and metric_full_interval > 0 and distributed_context.is_main
            else None
        )
        if metric_scheduler is not None:
            pending_checkpoint_dir.mkdir(parents=True, exist_ok=True)

        best_value: float | None = None
        best_epoch = 0
        epochs_without_improvement = 0
        history: list[dict[str, float]] = []
        start_epoch = 1
        resume_path = _resolve_resume_checkpoint(resume_checkpoint, last_path)
        if distributed_context.is_main:
            if resume_path is not None:
                history, best_epoch, best_value, epochs_without_improvement = _load_training_history(
                    metrics_jsonl,
                    monitor_metric=monitor_metric,
                    monitor_mode=monitor_mode,
                    monitor_start_epoch=monitor_start_epoch,
                )
            elif bool(train_config.get("archive_metric_history_on_fresh_start", True)):
                _archive_fresh_start_metric_history(metrics_dir, metrics_jsonl, summary_path)
        if resume_path is not None:
            reset_optimizer_on_resume = bool(train_config.get("reset_optimizer_on_resume", False))
            completed_epoch = _load_training_checkpoint(
                resume_path,
                model=model,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                device=device,
                load_optimizer_state=not reset_optimizer_on_resume,
                ema=ema,
            )
            clamped_on_resume = parameter_norm_guard.apply(model) if parameter_norm_guard is not None else []
            start_epoch = completed_epoch + 1
            _log_main(
                distributed_context,
                "Resumed training\n"
                "  checkpoint | %s\n"
                "  epochs     | completed=%s next=%s target=%s\n"
                "  optimizer  | %s\n"
                "  norm_guard | clamped=%s",
                resume_path,
                completed_epoch,
                start_epoch,
                epochs,
                "reset from config" if reset_optimizer_on_resume else "restored from checkpoint",
                len(clamped_on_resume),
            )
        _barrier(distributed_context)

        def record_completed_metrics(completed: list[tuple[dict[str, float], Path]]) -> None:
            nonlocal best_value, best_epoch, epochs_without_improvement
            if not distributed_context.is_main:
                return
            for completed_metrics, checkpoint_path in completed:
                history.append(completed_metrics)
                with metrics_jsonl.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(completed_metrics, sort_keys=True) + "\n")
                epoch_value = int(completed_metrics.get("epoch", 0))
                _log_epoch_metrics(completed_metrics, monitor_metric=monitor_metric, source="async")
                if (
                    epoch_value >= monitor_start_epoch
                    and _metrics_can_update_monitor(completed_metrics, monitor_metric)
                ):
                    value = float(completed_metrics[monitor_metric])
                    if _is_better(value, best_value, monitor_mode):
                        best_value = value
                        best_epoch = epoch_value
                        epochs_without_improvement = 0
                        _copy_checkpoint_with_metrics(checkpoint_path, best_path, completed_metrics)
                    else:
                        epochs_without_improvement += 1
                if not bool(metric_config.get("keep_epoch_checkpoints", False)):
                    checkpoint_path.unlink(missing_ok=True)

        def recover_orphaned_pending_metrics() -> None:
            if metric_scheduler is None or not bool(metric_config.get("recover_pending_on_start", False)):
                return
            cache_dir = metrics_dir / "validation_cache"
            if not cache_dir.exists():
                return
            recorded_epochs = {int(metrics.get("epoch", -1)) for metrics in history}
            recovered: list[tuple[dict[str, float], Path]] = []
            for cache_path in sorted(cache_dir.glob("epoch_*.npz")):
                try:
                    epoch_value = int(cache_path.stem.split("_")[-1])
                except ValueError:
                    continue
                if epoch_value in recorded_epochs:
                    continue
                checkpoint_path = pending_checkpoint_dir / f"epoch_{epoch_value:05d}.pt"
                if not checkpoint_path.exists():
                    continue
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                train_loss = float((checkpoint.get("metrics") or {}).get("train_loss", 0.0))
                recovered.append(
                    (
                        _compute_metrics_from_cache(
                            str(cache_path),
                            parent_child_maps,
                            class_supports,
                            metric_config,
                            epoch=epoch_value,
                            train_loss=train_loss,
                            cleanup_payload=not bool(metric_config.get("keep_prediction_cache", False)),
                        ),
                        checkpoint_path,
                    )
                )
                recorded_epochs.add(epoch_value)
            if recovered:
                logging.info("Recovered %s pending async metric job(s) from previous interrupted run.", len(recovered))
                record_completed_metrics(recovered)

        recover_orphaned_pending_metrics()
        _barrier(distributed_context)

        _log_main(
            distributed_context,
            "Starting training\n"
            "  splits    | train=%s val=%s test=%s\n"
            "  runtime   | device=%s epochs=%s distributed=%s world_size=%s\n"
            "  optimize  | loss=%s wd=%.4g(decoupled=%s) ema=%s trainable=%s/%s init_checkpoint=%s\n"
            "  metrics   | profile=%s async=%s monitor=%s monitor_start=%s full_interval=%s progress=%s",
            len(split_paths["train"]),
            len(split_paths["val"]),
            len(split_paths["test"]),
            device,
            epochs,
            distributed_context.enabled,
            distributed_context.world_size,
            str((config.get("loss", {}) or {}).get("primary_loss", "focal_bce")),
            weight_decay,
            decoupled_wd,
            f"decay={ema.decay}(eval={ema.eval_with_ema})" if ema is not None else "off",
            trainable_summary["trainable_count"],
            trainable_summary["total_count"],
            init_checkpoint or "<none>",
            metric_profile,
            async_metrics,
            monitor_metric,
            monitor_start_epoch,
            metric_full_interval,
            _progress_mode(distributed_context, log_interval),
        )
        early_stopped = False
        time_limit_reached = False
        last_completed_epoch = start_epoch - 1
        if max_wall_seconds > 0.0:
            _log_main(
                distributed_context,
                "Wall-time handoff enabled | max_wall_seconds=%.1fs (graceful exit code 75 after saving last.pt)",
                max_wall_seconds,
            )
        for epoch in range(start_epoch, epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            if metric_scheduler is not None:
                record_completed_metrics(metric_scheduler.drain(block=False))
            _log_main(
                distributed_context,
                "Stage | name=train | status=started | epoch=%03d/%03d | batches=%s",
                epoch,
                epochs,
                len(train_loader),
            )
            train_loss = _train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                amp=amp,
                amp_dtype=amp_dtype,
                scaler=scaler,
                parameter_norm_guard=parameter_norm_guard,
                grad_clip_norm=grad_clip_norm,
                log_interval=log_interval,
                epoch=epoch,
                total_epochs=epochs,
                distributed=distributed_context,
                ema=ema,
            )
            _log_main(
                distributed_context,
                "Stage | name=train | status=completed | epoch=%03d/%03d | train_loss=%.6f",
                epoch,
                epochs,
                train_loss,
            )
            _log_main(
                distributed_context,
                "Stage | name=validation | status=started | epoch=%03d/%03d | batches=%s",
                epoch,
                epochs,
                len(val_loader),
            )
            use_ema_eval = bool(ema is not None and ema.eval_with_ema)
            eval_model = ema.module if use_ema_eval else model
            validation_payload = _collect_validation_outputs(
                eval_model,
                val_loader,
                criterion,
                device,
                distributed_context,
                progress_label=f"Epoch {epoch:03d}/{epochs:03d} val",
                log_interval=log_interval,
                amp=amp,
                amp_dtype=amp_dtype,
                distributed_sharded=distributed_eval,
            )
            _log_main(
                distributed_context,
                "Stage | name=validation | status=completed | epoch=%03d/%03d | train_loss=%.6f | val_loss=%.6f",
                epoch,
                epochs,
                train_loss,
                float(validation_payload["val_loss"]),
            )
            should_stop = False
            compute_full_metrics = _should_compute_full_metrics(
                epoch,
                epochs,
                interval=metric_full_interval,
                first_epoch=metric_full_first_epoch,
            )
            core_metrics: dict[str, float] | None = None
            if micro_metrics_enabled and distributed_context.is_main:
                micro_metrics, _ = _compute_micro_validation_metrics(
                    validation_payload,
                    parent_child_maps,
                    class_supports,
                    metric_config,
                )
                micro_metrics["epoch"] = float(epoch)
                micro_metrics["train_loss"] = float(train_loss)
                history.append(micro_metrics)
                with metrics_jsonl.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(micro_metrics, sort_keys=True) + "\n")
                _log_epoch_metrics(micro_metrics, monitor_metric=monitor_metric, source="micro")
                _save_checkpoint(
                    last_path,
                    model=model,
                    optimizer=optimizer,
                    lr_scheduler=lr_scheduler,
                    epoch=epoch,
                    metrics=micro_metrics,
                    config=config,
                    label_maps=label_maps,
                    parent_child_maps=parent_child_maps,
                    ema=ema,
                    use_ema_as_model=False,
                )
                if (
                    epoch >= monitor_start_epoch
                    and _metrics_can_update_monitor(micro_metrics, monitor_metric)
                ):
                    value = float(micro_metrics[monitor_metric])
                    if _is_better(value, best_value, monitor_mode):
                        best_value = value
                        best_epoch = epoch
                        epochs_without_improvement = 0
                        _save_checkpoint(
                            best_path,
                            model=model,
                            optimizer=optimizer,
                            lr_scheduler=lr_scheduler,
                            epoch=epoch,
                            metrics=micro_metrics,
                            config=config,
                            label_maps=label_maps,
                            parent_child_maps=parent_child_maps,
                            ema=ema,
                            use_ema_as_model=use_ema_eval,
                        )
                    else:
                        epochs_without_improvement += 1
            elif core_metrics_enabled and distributed_context.is_main:
                core_level_label = ",".join(_configured_core_levels(metric_config))
                logging.info(
                    "Stage | name=core_metrics | status=started | epoch=%03d/%03d | action=threshold calibration and scoring | levels=%s",
                    epoch,
                    epochs,
                    core_level_label,
                )
                core_metrics = _compute_core_validation_metrics(
                    validation_payload,
                    parent_child_maps,
                    class_supports,
                    metric_config,
                    device=device,
                    progress_label=f"Epoch {epoch:03d}/{epochs:03d} core metrics",
                )
                logging.info(
                    "Stage | name=core_metrics | status=completed | epoch=%03d/%03d",
                    epoch,
                    epochs,
                )
                core_metrics["epoch"] = float(epoch)
                core_metrics["train_loss"] = float(train_loss)
                history.append(core_metrics)
                with metrics_jsonl.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(core_metrics, sort_keys=True) + "\n")
                _log_epoch_metrics(core_metrics, monitor_metric=monitor_metric, source="core")
                _save_checkpoint(
                    last_path,
                    model=model,
                    optimizer=optimizer,
                    lr_scheduler=lr_scheduler,
                    epoch=epoch,
                    metrics=core_metrics,
                    config=config,
                    label_maps=label_maps,
                    parent_child_maps=parent_child_maps,
                    ema=ema,
                    use_ema_as_model=False,
                )
                if (
                    epoch >= monitor_start_epoch
                    and _metrics_can_update_monitor(core_metrics, monitor_metric)
                ):
                    value = float(core_metrics[monitor_metric])
                    if _is_better(value, best_value, monitor_mode):
                        best_value = value
                        best_epoch = epoch
                        epochs_without_improvement = 0
                        _save_checkpoint(
                            best_path,
                            model=model,
                            optimizer=optimizer,
                            lr_scheduler=lr_scheduler,
                            epoch=epoch,
                            metrics=core_metrics,
                            config=config,
                            label_maps=label_maps,
                            parent_child_maps=parent_child_maps,
                            ema=ema,
                            use_ema_as_model=use_ema_eval,
                        )
                    else:
                        epochs_without_improvement += 1
            if micro_metrics_enabled:
                pass
            elif not compute_full_metrics and core_metrics_enabled:
                if metric_full_interval > 0:
                    _log_main(
                        distributed_context,
                        "Epoch %03d/%03d | full metrics deferred | next scheduled by metrics.full_interval=%s",
                        epoch,
                        epochs,
                        metric_full_interval,
                    )
            elif not compute_full_metrics:
                checkpoint_metrics = {
                    "epoch": float(epoch),
                    "train_loss": float(train_loss),
                    "val_loss": float(validation_payload["val_loss"]),
                    "metrics_status": "skipped",
                    "metric_full_interval": float(metric_full_interval),
                }
                if distributed_context.is_main:
                    _save_checkpoint(
                        last_path,
                        model=model,
                        optimizer=optimizer,
                        lr_scheduler=lr_scheduler,
                        epoch=epoch,
                        metrics=checkpoint_metrics,
                        config=config,
                        label_maps=label_maps,
                        parent_child_maps=parent_child_maps,
                        ema=ema,
                        use_ema_as_model=False,
                    )
                    logging.info(
                        "Epoch %03d/%03d | full metrics skipped | next scheduled by metrics.full_interval=%s",
                        epoch,
                        epochs,
                        metric_full_interval,
                    )
            elif async_metrics:
                checkpoint_metrics = {
                    "epoch": float(epoch),
                    "train_loss": float(train_loss),
                    "val_loss": float(validation_payload["val_loss"]),
                    "metrics_status": "pending",
                }
                if distributed_context.is_main:
                    if not core_metrics_enabled:
                        _save_checkpoint(
                            last_path,
                            model=model,
                            optimizer=optimizer,
                            lr_scheduler=lr_scheduler,
                            epoch=epoch,
                            metrics=checkpoint_metrics,
                            config=config,
                            label_maps=label_maps,
                            parent_child_maps=parent_child_maps,
                            ema=ema,
                            use_ema_as_model=False,
                        )
                    epoch_checkpoint = pending_checkpoint_dir / f"epoch_{epoch:05d}.pt"
                    _save_checkpoint(
                        epoch_checkpoint,
                        model=model,
                        optimizer=optimizer,
                        lr_scheduler=lr_scheduler,
                        epoch=epoch,
                        metrics=checkpoint_metrics,
                        config=config,
                        label_maps=label_maps,
                        parent_child_maps=parent_child_maps,
                        ema=ema,
                        use_ema_as_model=use_ema_eval,
                    )
                    completed = metric_scheduler.submit(
                        epoch=epoch,
                        train_loss=train_loss,
                        validation_payload=validation_payload,
                        checkpoint_path=epoch_checkpoint,
                    )
                    record_completed_metrics(completed)
                    record_completed_metrics(metric_scheduler.drain(block=False))
                    logging.info("Epoch %03d/%03d | metrics queued for async summary", epoch, epochs)
            else:
                _log_main(
                    distributed_context,
                    "Stage | name=full_metrics | status=started | epoch=%03d/%03d | action=complete validation metric suite",
                    epoch,
                    epochs,
                )
                metrics = _compute_validation_metrics(
                    validation_payload,
                    parent_child_maps,
                    class_supports,
                    metric_config,
                    progress_label=f"Epoch {epoch:03d}/{epochs:03d} metrics",
                )
                _log_main(
                    distributed_context,
                    "Stage | name=full_metrics | status=completed | epoch=%03d/%03d",
                    epoch,
                    epochs,
                )
                metrics["epoch"] = float(epoch)
                metrics["train_loss"] = float(train_loss)
                metrics["metrics_status"] = "full"
                metrics["metrics_profile"] = "full"
                history.append(metrics)
                if distributed_context.is_main:
                    with metrics_jsonl.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(metrics, sort_keys=True) + "\n")
                    _log_epoch_metrics(metrics, monitor_metric=monitor_metric, source="sync")

                    _save_checkpoint(
                        last_path,
                        model=model,
                        optimizer=optimizer,
                        lr_scheduler=lr_scheduler,
                        epoch=epoch,
                        metrics=metrics,
                        config=config,
                        label_maps=label_maps,
                        parent_child_maps=parent_child_maps,
                        ema=ema,
                        use_ema_as_model=False,
                    )
                if (
                    epoch >= monitor_start_epoch
                    and _metrics_can_update_monitor(metrics, monitor_metric)
                ):
                    value = float(metrics[monitor_metric])
                    if _is_better(value, best_value, monitor_mode):
                        best_value = value
                        best_epoch = epoch
                        epochs_without_improvement = 0
                        if distributed_context.is_main:
                            _save_checkpoint(
                                best_path,
                                model=model,
                                optimizer=optimizer,
                                lr_scheduler=lr_scheduler,
                                epoch=epoch,
                                metrics=metrics,
                                config=config,
                                label_maps=label_maps,
                                parent_child_maps=parent_child_maps,
                                ema=ema,
                                use_ema_as_model=use_ema_eval,
                            )
                    else:
                        epochs_without_improvement += 1
            if (
                epoch >= monitor_start_epoch
                and early_stopping_patience is not None
                and epochs_without_improvement >= early_stopping_patience
            ):
                should_stop = True
                _log_main(distributed_context, "Early stopping at epoch %s", epoch)
            if distributed_context.enabled:
                stop_tensor = torch.tensor([1 if should_stop else 0], dtype=torch.int64, device=device)
                dist.broadcast(stop_tensor, src=0)
                should_stop = bool(stop_tensor.item())
            if lr_scheduler is not None:
                lr_scheduler.step()
            last_completed_epoch = epoch
            if should_stop:
                early_stopped = True
                break
            hit_wall_budget = False
            if distributed_context.is_main and epoch < epochs:
                elapsed_wall = time.monotonic() - train_start_wall
                if wall_signal_state["triggered"]:
                    hit_wall_budget = True
                    _log_main(
                        distributed_context,
                        "Wall-time signal (SIGUSR1) received after epoch %03d/%03d (elapsed=%.1fs); checkpointed last.pt for seamless resume.",
                        epoch,
                        epochs,
                        elapsed_wall,
                    )
                elif max_wall_seconds > 0.0 and elapsed_wall >= max_wall_seconds:
                    hit_wall_budget = True
                    _log_main(
                        distributed_context,
                        "Soft wall-time budget reached after epoch %03d/%03d (elapsed=%.1fs >= %.1fs); checkpointed last.pt for seamless resume.",
                        epoch,
                        epochs,
                        elapsed_wall,
                        max_wall_seconds,
                    )
            if distributed_context.enabled:
                wall_tensor = torch.tensor([1 if hit_wall_budget else 0], dtype=torch.int64, device=device)
                dist.broadcast(wall_tensor, src=0)
                hit_wall_budget = bool(wall_tensor.item())
            if hit_wall_budget:
                time_limit_reached = True
                break

        if metric_scheduler is not None:
            record_completed_metrics(metric_scheduler.close())

        best_full_metrics_computed = False
        if not time_limit_reached and bool(metric_config.get("full_after_training_best", True)):
            _barrier(distributed_context)
            if not best_path.exists():
                _log_main(distributed_context, "Best checkpoint does not exist; cannot compute final evaluation metrics: %s", best_path)
            else:
                _log_main(
                    distributed_context,
                    "Stage | name=best_checkpoint_full_evaluation | status=started | training_status=%s | checkpoint=%s",
                    "early_stopped" if early_stopped else "completed",
                    best_path,
                )
                best_checkpoint = _load_model_checkpoint(best_path, model=model, device=device)
                best_checkpoint_metrics = best_checkpoint.get("metrics") or {}
                best_full_epoch = int(best_checkpoint.get("epoch", best_epoch))
                best_full_train_loss = float(best_checkpoint_metrics.get("train_loss", 0.0))
                best_validation_payload = _collect_validation_outputs(
                    model,
                    val_loader,
                    criterion,
                    device,
                    distributed_context,
                    progress_label=f"Epoch {best_full_epoch:03d}/{epochs:03d} best val",
                    log_interval=log_interval,
                    amp=amp,
                    amp_dtype=amp_dtype,
                    distributed_sharded=distributed_eval,
                )
                _log_main(
                    distributed_context,
                    "Stage | name=best_checkpoint_full_evaluation | status=validation_complete | epoch=%03d/%03d | val_loss=%.6f",
                    best_full_epoch,
                    epochs,
                    float(best_validation_payload["val_loss"]),
                )
                if distributed_context.is_main:
                    if micro_metrics_enabled:
                        best_full_metrics, _ = _compute_micro_validation_metrics(
                            best_validation_payload,
                            parent_child_maps,
                            class_supports,
                            metric_config,
                        )
                        best_full_metrics["metrics_status"] = "micro"
                        best_full_metrics["metrics_profile"] = (
                            "micro_after_early_stop_best" if early_stopped else "micro_after_training_best"
                        )
                    else:
                        best_full_metrics = _compute_validation_metrics(
                            best_validation_payload,
                            parent_child_maps,
                            class_supports,
                            metric_config,
                            progress_label=f"Epoch {best_full_epoch:03d}/{epochs:03d} best full metrics",
                        )
                        best_full_metrics["metrics_status"] = "full"
                        best_full_metrics["metrics_profile"] = (
                            "full_after_early_stop_best" if early_stopped else "full_after_training_best"
                        )
                    best_full_metrics["epoch"] = float(best_full_epoch)
                    best_full_metrics["train_loss"] = best_full_train_loss
                    if best_value is not None:
                        best_full_metrics["selection_best_value"] = float(best_value)
                    history.append(best_full_metrics)
                    with metrics_jsonl.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(best_full_metrics, sort_keys=True) + "\n")
                    _log_epoch_metrics(best_full_metrics, monitor_metric=monitor_metric, source="best-micro" if micro_metrics_enabled else "best-full")
                    _copy_checkpoint_with_metrics(best_path, best_path, best_full_metrics)
                    logging.info(
                        "Stage | name=best_checkpoint_full_evaluation | status=completed | epoch=%03d/%03d",
                        best_full_epoch,
                        epochs,
                    )
                best_full_metrics_computed = True
            _barrier(distributed_context)

        final_status = (
            "time_limit_reached"
            if time_limit_reached
            else ("early_stopped" if early_stopped else "completed")
        )
        summary = {
            "status": final_status,
            "distributed": distributed_context.enabled,
            "world_size": distributed_context.world_size,
            "async_metrics": async_metrics,
            "metric_profile": metric_profile,
            "metric_full_interval": metric_full_interval,
            "best_full_metrics_computed": best_full_metrics_computed,
            "best_checkpoint": str(best_path),
            "last_checkpoint": str(last_path),
            "last_completed_epoch": last_completed_epoch,
            "target_epochs": epochs,
            "wall_elapsed_seconds": round(time.monotonic() - train_start_wall, 2),
            "best_epoch": best_epoch,
            "best_metric": monitor_metric,
            "best_value": best_value,
            "splits": {key: len(value) for key, value in split_paths.items()},
        }
        if distributed_context.is_main:
            write_json(summary_path, summary)
        return summary
    finally:
        if has_sigusr1 and prev_sigusr1_handler is not None:
            try:
                signal.signal(signal.SIGUSR1, prev_sigusr1_handler)
            except (ValueError, OSError):
                pass
        _cleanup_distributed(distributed_context)
