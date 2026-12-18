from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    coverage_error,
    f1_score,
    label_ranking_average_precision_score,
    label_ranking_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


LEVELS = ("ec1", "ec2", "ec3", "ec4")


def _as_binary(y_true: np.ndarray) -> np.ndarray:
    return (np.asarray(y_true) > 0).astype(np.int64)


def _as_prob(y_prob: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(y_prob, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)


def _safe_float(value: float | int | np.floating) -> float:
    value = float(value)
    if np.isnan(value) or np.isinf(value):
        return 0.0
    return value


def _safe_metric(fn: Callable[[], float], default: float = 0.0) -> float:
    try:
        return _safe_float(fn())
    except Exception:
        return float(default)


def _valid_auc_columns(y_true: np.ndarray) -> np.ndarray:
    positives = y_true.sum(axis=0)
    negatives = y_true.shape[0] - positives
    return (positives > 0) & (negatives > 0)


def _valid_ap_columns(y_true: np.ndarray) -> np.ndarray:
    return y_true.sum(axis=0) > 0


def _safe_ratio(numerator: float | int | np.integer, denominator: float | int | np.integer) -> float:
    denominator = float(denominator)
    return 0.0 if denominator == 0.0 else float(numerator) / denominator


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=np.float64), where=denominator != 0)


def _threshold_bin_counts(bins: np.ndarray, positives: np.ndarray, grid_size: int) -> tuple[np.ndarray, np.ndarray]:
    grid_size = int(grid_size)
    if grid_size <= 0:
        raise ValueError("grid_size must be positive")
    bins = np.asarray(bins, dtype=np.int64).reshape(-1)
    positives = np.asarray(positives, dtype=bool).reshape(-1)
    if positives.shape[0] != bins.shape[0]:
        raise ValueError("positives and bins must have the same length")
    valid = (bins >= 0) & (bins < grid_size)
    valid_bins = np.ascontiguousarray(bins[valid], dtype=np.int64)
    positive_bins = np.ascontiguousarray(bins[valid & positives], dtype=np.int64)
    predicted_by_bin = np.bincount(valid_bins, minlength=grid_size)
    positive_by_bin = np.bincount(positive_bins, minlength=grid_size)
    return predicted_by_bin, positive_by_bin


def _confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, axis: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_pred, dtype=bool)
    tp = np.count_nonzero(true & pred, axis=axis)
    fp = np.count_nonzero(~true & pred, axis=axis)
    fn = np.count_nonzero(true & ~pred, axis=axis)
    tn = np.count_nonzero(~true & ~pred, axis=axis)
    return tp, fp, fn, tn


def _nanmean_or_zero(values: np.ndarray, mask: np.ndarray | None = None) -> float:
    selected = np.asarray(values if mask is None else values[mask], dtype=np.float64)
    selected = selected[np.isfinite(selected)]
    return float(selected.mean()) if selected.size else 0.0


def _per_class_average_precision(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    valid = _valid_ap_columns(y_true)
    values = np.full(y_true.shape[1], np.nan, dtype=np.float64)
    for idx in np.flatnonzero(valid):
        values[idx] = _safe_metric(lambda col=idx: average_precision_score(y_true[:, col], y_prob[:, col]))
    return values


def _per_class_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    valid = _valid_auc_columns(y_true)
    values = np.full(y_true.shape[1], np.nan, dtype=np.float64)
    for idx in np.flatnonzero(valid):
        values[idx] = _safe_metric(lambda col=idx: roc_auc_score(y_true[:, col], y_prob[:, col]), default=0.5)
    return values


def _threshold_values(threshold: float | Sequence[float] | np.ndarray, n_classes: int) -> np.ndarray:
    values = np.asarray(threshold, dtype=np.float64)
    if values.ndim == 0:
        return np.full((1, int(n_classes)), float(values), dtype=np.float64)
    values = values.reshape(-1)
    if values.size == 1:
        return np.full((1, int(n_classes)), float(values[0]), dtype=np.float64)
    if values.size != int(n_classes):
        raise ValueError(f"threshold has {values.size} value(s), expected 1 or {n_classes}")
    return values.reshape(1, int(n_classes))


def _same_threshold(
    cached: object,
    threshold: float | Sequence[float] | np.ndarray,
    n_classes: int,
) -> bool:
    try:
        return np.array_equal(_threshold_values(cached, n_classes), _threshold_values(threshold, n_classes))
    except Exception:
        return False


def optimize_global_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    steps: int = 101,
    default_threshold: float = 0.5,
    min_threshold: float = 0.0,
    max_threshold: float = 1.0,
    beta: float = 1.0,
) -> float:
    y_true = _as_binary(y_true).astype(bool).ravel()
    y_prob = _as_prob(y_prob).ravel()
    min_threshold = float(min_threshold)
    max_threshold = float(max_threshold)
    if not 0.0 <= min_threshold <= max_threshold <= 1.0:
        raise ValueError("threshold range must satisfy 0 <= min_threshold <= max_threshold <= 1")
    beta = float(beta)
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    total_positives = int(np.count_nonzero(y_true))
    if total_positives == 0:
        return float(default_threshold)
    grid = np.linspace(min_threshold, max_threshold, max(int(steps), 1))
    # Active-entry fast path: scores below min_threshold are never predicted positive
    # for any threshold on the grid, avoiding searchsorted over millions of near-zero entries.
    active = y_prob >= min_threshold
    if not np.any(active):
        return float(grid[0])
    active_prob = y_prob[active]
    active_true = y_true[active]
    bins = np.searchsorted(grid, active_prob, side="right") - 1
    np.clip(bins, 0, grid.size - 1, out=bins)
    predicted_by_bin = np.bincount(bins, minlength=grid.size)
    positive_by_bin = np.bincount(bins[active_true], minlength=grid.size)
    predicted = np.cumsum(predicted_by_bin[::-1])[::-1]
    true_positive = np.cumsum(positive_by_bin[::-1])[::-1]
    beta_squared = beta**2
    fbeta = _safe_divide(
        (1.0 + beta_squared) * true_positive,
        predicted + beta_squared * total_positives,
    )
    return float(grid[int(np.argmax(fbeta))])


def micro_prf1_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float | Sequence[float] | np.ndarray = 0.5,
    *,
    y_pred_override: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact Micro Precision, Micro Recall, and Micro F1."""
    true_bool = np.asarray(y_true) > 0
    if y_pred_override is not None:
        pred_bool = np.asarray(y_pred_override) > 0
    else:
        prob = _as_prob(y_prob)
        if prob.ndim == 2 and prob.shape[1] > 0:
            thr = _threshold_values(threshold, prob.shape[1])
        else:
            thr = float(np.asarray(threshold).reshape(-1)[0])
        pred_bool = prob >= thr
    tp = int(np.count_nonzero(true_bool & pred_bool))
    pred_pos = int(np.count_nonzero(pred_bool))
    true_pos = int(np.count_nonzero(true_bool))
    fp = pred_pos - tp
    fn = true_pos - tp
    precision_micro = _safe_ratio(tp, pred_pos)
    recall_micro = _safe_ratio(tp, true_pos)
    f1_micro = _safe_ratio(2.0 * tp, pred_pos + true_pos)
    return {
        "precision_micro": precision_micro,
        "recall_micro": recall_micro,
        "f1_micro": f1_micro,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "support": float(true_pos),
        "predicted_positives": float(pred_pos),
    }


def optimize_micro_f1_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    steps: int = 181,
    default_threshold: float = 0.5,
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
) -> tuple[float, dict[str, float]]:
    """Find the single global threshold maximizing Micro F1 (Bayes-optimal for Micro F1)."""
    best_threshold = optimize_global_threshold(
        y_true,
        y_prob,
        steps=steps,
        default_threshold=default_threshold,
        min_threshold=min_threshold,
        max_threshold=max_threshold,
        beta=1.0,
    )
    return best_threshold, micro_prf1_metrics(y_true, y_prob, threshold=best_threshold)


def optimize_per_class_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    steps: int = 101,
    default_threshold: float = 0.5,
    min_threshold: float = 0.0,
    max_threshold: float = 1.0,
    unseen_fallback_threshold: float | Sequence[float] | np.ndarray | None = None,
    beta: float | Sequence[float] | np.ndarray = 1.0,
) -> np.ndarray:
    y_true = _as_binary(y_true)
    y_prob = _as_prob(y_prob)
    if y_prob.ndim != 2:
        raise ValueError("y_prob must be a 2D array")
    min_threshold = float(min_threshold)
    max_threshold = float(max_threshold)
    if not 0.0 <= min_threshold <= max_threshold <= 1.0:
        raise ValueError("threshold range must satisfy 0 <= min_threshold <= max_threshold <= 1")
    class_count = int(y_prob.shape[1])
    beta_values = np.asarray(beta, dtype=np.float64)
    if beta_values.ndim == 0 or beta_values.size == 1:
        beta_values = np.full(class_count, float(beta_values.reshape(-1)[0]), dtype=np.float64)
    else:
        beta_values = beta_values.reshape(-1)
        if beta_values.size != class_count:
            raise ValueError(f"beta has {beta_values.size} value(s), expected 1 or {class_count}")
    if np.any(beta_values <= 0.0):
        raise ValueError("beta values must be positive")
    fallback_values = None
    if unseen_fallback_threshold is not None:
        fallback_values = np.asarray(unseen_fallback_threshold, dtype=np.float64)
        if fallback_values.ndim == 0 or fallback_values.size == 1:
            fallback_values = np.full(class_count, float(fallback_values.reshape(-1)[0]), dtype=np.float64)
        else:
            fallback_values = fallback_values.reshape(-1)
            if fallback_values.size != class_count:
                raise ValueError(
                    f"unseen_fallback_threshold has {fallback_values.size} value(s), "
                    f"expected 1 or {class_count}"
                )
    thresholds = np.full(class_count, float(default_threshold), dtype=np.float64)
    grid = np.linspace(min_threshold, max_threshold, int(steps))
    for col in range(class_count):
        true_col = y_true[:, col].astype(bool)
        positives = int(true_col.sum())
        if positives == 0:
            thresholds[col] = 1.0 if fallback_values is None else float(fallback_values[col])
            continue
        scores = y_prob[:, col]
        # Keep the underflow bucket explicit instead of encoding scores below
        # min_threshold as -1.  np.bincount only accepts non-negative indices;
        # dropping bucket zero after counting preserves the original threshold
        # semantics without ever sending a negative bin to the counter.
        bins = np.searchsorted(grid, scores, side="right")
        predicted_with_underflow, positive_with_underflow = _threshold_bin_counts(
            bins,
            true_col,
            grid.size + 1,
        )
        predicted_by_bin = predicted_with_underflow[1:]
        positive_by_bin = positive_with_underflow[1:]
        predicted = np.cumsum(predicted_by_bin[::-1])[::-1]
        true_positive = np.cumsum(positive_by_bin[::-1])[::-1]
        beta_squared = float(beta_values[col]) ** 2
        fbeta = _safe_divide(
            (1.0 + beta_squared) * true_positive,
            predicted + beta_squared * positives,
        )
        thresholds[col] = float(grid[int(np.argmax(fbeta))])
    return thresholds


def apply_hierarchy_threshold_gate(
    thresholds: dict[str, float | Sequence[float] | np.ndarray],
    parent_child_maps: dict[str, list[tuple[int, int]]],
) -> dict[str, float | np.ndarray]:
    adjusted: dict[str, float | np.ndarray] = {}
    for level, values in thresholds.items():
        array = np.asarray(values, dtype=np.float64)
        adjusted[level] = float(array) if array.ndim == 0 else array.reshape(-1).copy()
    for parent_level, child_level, key in [
        ("ec1", "ec2", "ec1_to_ec2"),
        ("ec2", "ec3", "ec2_to_ec3"),
        ("ec3", "ec4", "ec3_to_ec4"),
    ]:
        pairs = parent_child_maps.get(key, [])
        if not pairs or parent_level not in adjusted or child_level not in adjusted:
            continue
        parent_values = adjusted[parent_level]
        child_values = adjusted[child_level]
        for parent_idx, child_idx in pairs:
            parent_threshold = float(parent_values if np.isscalar(parent_values) else parent_values[parent_idx])
            if np.isscalar(child_values):
                child_values = max(float(child_values), parent_threshold)
            elif child_idx < child_values.size:
                child_values[child_idx] = max(float(child_values[child_idx]), parent_threshold)
        adjusted[child_level] = child_values
    return adjusted


def apply_hierarchy_probability_gate(
    probs: dict[str, np.ndarray],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    *,
    mode: str = "min_parent",
) -> dict[str, np.ndarray]:
    if mode in {"", "none", "off", "false", "top_down_threshold", "top_down"}:
        return {level: _as_prob(values).copy() for level, values in probs.items()}
    adjusted = {level: _as_prob(values).copy() for level, values in probs.items()}
    for parent_level, child_level, key in [
        ("ec1", "ec2", "ec1_to_ec2"),
        ("ec2", "ec3", "ec2_to_ec3"),
        ("ec3", "ec4", "ec3_to_ec4"),
    ]:
        pairs = parent_child_maps.get(key, [])
        if not pairs or parent_level not in adjusted or child_level not in adjusted:
            continue
        for parent_idx, child_idx in pairs:
            if parent_idx >= adjusted[parent_level].shape[1] or child_idx >= adjusted[child_level].shape[1]:
                continue
            parent_prob = adjusted[parent_level][:, parent_idx]
            if mode == "multiply_parent":
                adjusted[child_level][:, child_idx] *= parent_prob
            elif mode == "mask_parent":
                adjusted[child_level][:, child_idx] *= parent_prob >= 0.5
            else:
                adjusted[child_level][:, child_idx] = np.minimum(adjusted[child_level][:, child_idx], parent_prob)
    return adjusted


def _apply_margin_top1_fallback(
    prob: np.ndarray,
    pred_bool: np.ndarray,
    candidate_mask: np.ndarray | None,
    *,
    min_prob: float,
    margin_ratio: float,
) -> np.ndarray:
    """For samples with zero active predictions, activate Top-1 if confident and well-separated from Top-2."""
    if margin_ratio <= 0.0 or prob.ndim != 2 or prob.shape[0] == 0 or prob.shape[1] == 0:
        return pred_bool
    empty_rows = ~pred_bool.any(axis=1)
    if not np.any(empty_rows):
        return pred_bool
    row_indices = np.flatnonzero(empty_rows)
    sub_prob = prob[row_indices]
    if candidate_mask is not None:
        sub_mask = candidate_mask[row_indices]
        scores = np.where(sub_mask, sub_prob, -1.0)
    else:
        scores = sub_prob
    num_cols = scores.shape[1]
    if num_cols == 1:
        top1_idx = np.zeros(row_indices.size, dtype=np.int64)
        p1 = scores[:, 0]
        p2 = np.zeros_like(p1)
    else:
        top2_part = np.argpartition(-scores, kth=1, axis=1)[:, :2]
        r = np.arange(row_indices.size)
        v0 = scores[r, top2_part[:, 0]]
        v1 = scores[r, top2_part[:, 1]]
        swap = v1 > v0
        top1_idx = np.where(swap, top2_part[:, 1], top2_part[:, 0])
        p1 = np.where(swap, v1, v0)
        p2 = np.maximum(np.where(swap, v0, v1), 0.0)
    accept = (p1 > 0.0) & (p1 >= float(min_prob)) & ((p2 <= 0.0) | (p1 >= float(margin_ratio) * p2))
    if np.any(accept):
        out = pred_bool.copy()
        out[row_indices[accept], top1_idx[accept]] = True
        return out
    return pred_bool


def _build_parent_index_arrays(
    probs: dict[str, np.ndarray],
    parent_child_maps: dict[str, list[tuple[int, int]]],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for parent_level, child_level, key in [
        ("ec1", "ec2", "ec1_to_ec2"),
        ("ec2", "ec3", "ec2_to_ec3"),
        ("ec3", "ec4", "ec3_to_ec4"),
    ]:
        if parent_level not in probs or child_level not in probs:
            continue
        pairs = parent_child_maps.get(key, [])
        if not pairs:
            continue
        num_parents = int(probs[parent_level].shape[1])
        num_children = int(probs[child_level].shape[1])
        parent_idx_arr = np.full(num_children, -1, dtype=np.int64)
        for parent_idx, child_idx in pairs:
            p_i, c_i = int(parent_idx), int(child_idx)
            if 0 <= p_i < num_parents and 0 <= c_i < num_children:
                parent_idx_arr[c_i] = p_i
        arrays[child_level] = (parent_idx_arr >= 0, np.maximum(parent_idx_arr, 0))
    return arrays


def apply_top_down_threshold_decode(
    probs: dict[str, np.ndarray],
    thresholds: float | dict[str, float | Sequence[float] | np.ndarray],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    fallback_top1_ec1: bool = False,
    *,
    fallback_margin_ratio: float = 0.0,
    fallback_min_prob: float = 0.0,
    fallback_min_prob_ratio: float = 0.0,
    _parent_arrays: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, np.ndarray]:
    """Top-down multi-branch threshold decoding across the EC1-EC4 prefix tree.

    Produces binary ``uint8`` predictions where a child node can be active only
    when its unique parent node is active, guaranteeing 0% hierarchy violation
    while naturally supporting multi-functional enzymes (multiple active EC1
    branches and/or multiple active siblings under the same parent).

    When ``fallback_margin_ratio > 0``, empty predictions at any level can rescue
    the Top-1 candidate (strictly among children of active parents for EC2-EC4)
    if ``p_top1 >= effective_min_prob`` and ``p_top1 >= fallback_margin_ratio * p_top2``,
    where ``effective_min_prob = max(fallback_min_prob, fallback_min_prob_ratio * median(level_thr))``,
    recovering OOD recall while preserving exact 0% hierarchy violation.
    """
    parent_arrays = _parent_arrays if _parent_arrays is not None else _build_parent_index_arrays(probs, parent_child_maps)
    margin_ratio = float(fallback_margin_ratio)
    min_prob = float(fallback_min_prob)
    min_prob_ratio = max(float(fallback_min_prob_ratio), 0.0)
    predictions: dict[str, np.ndarray] = {}
    if "ec1" in probs:
        ec1_prob = _as_prob(probs["ec1"])
        ec1_thr = _threshold_values(
            thresholds.get("ec1", 0.5) if isinstance(thresholds, dict) else thresholds,
            ec1_prob.shape[1],
        )
        ec1_pred = ec1_prob >= ec1_thr
        if fallback_top1_ec1 and ec1_prob.shape[0] > 0 and ec1_prob.shape[1] > 0:
            empty_rows = ~ec1_pred.any(axis=1)
            if np.any(empty_rows):
                top1_idx = np.argmax(ec1_prob[empty_rows], axis=1)
                ec1_pred[empty_rows, top1_idx] = True
        elif margin_ratio > 0.0:
            eff_min_prob = max(min_prob, min_prob_ratio * float(np.median(ec1_thr))) if min_prob_ratio > 0.0 else min_prob
            ec1_pred = _apply_margin_top1_fallback(
                ec1_prob,
                ec1_pred,
                None,
                min_prob=eff_min_prob,
                margin_ratio=margin_ratio,
            )
        predictions["ec1"] = ec1_pred.astype(np.uint8)

    for parent_level, child_level, _ in [
        ("ec1", "ec2", "ec1_to_ec2"),
        ("ec2", "ec3", "ec2_to_ec3"),
        ("ec3", "ec4", "ec3_to_ec4"),
    ]:
        if child_level not in probs:
            continue
        child_prob = _as_prob(probs[child_level])
        child_thr = _threshold_values(
            thresholds.get(child_level, 0.5) if isinstance(thresholds, dict) else thresholds,
            child_prob.shape[1],
        )
        eff_min_prob = max(min_prob, min_prob_ratio * float(np.median(child_thr))) if min_prob_ratio > 0.0 else min_prob
        raw_child_pred = child_prob >= child_thr
        if parent_level in predictions and child_level in parent_arrays:
            parent_pred = predictions[parent_level].astype(bool)
            valid_child, safe_parent_idx = parent_arrays[child_level]
            parent_active = parent_pred[:, safe_parent_idx]
            gated_child_pred = np.where(valid_child[None, :], raw_child_pred & parent_active, raw_child_pred)
            if margin_ratio > 0.0:
                candidate_mask = np.where(valid_child[None, :], parent_active, True)
                gated_child_pred = _apply_margin_top1_fallback(
                    child_prob,
                    gated_child_pred,
                    candidate_mask,
                    min_prob=eff_min_prob,
                    margin_ratio=margin_ratio,
                )
            predictions[child_level] = gated_child_pred.astype(np.uint8)
        else:
            if margin_ratio > 0.0:
                raw_child_pred = _apply_margin_top1_fallback(
                    child_prob,
                    raw_child_pred,
                    None,
                    min_prob=eff_min_prob,
                    margin_ratio=margin_ratio,
                )
            predictions[child_level] = raw_child_pred.astype(np.uint8)
    return predictions


def optimize_joint_top_down_thresholds(
    targets: dict[str, np.ndarray],
    probs: dict[str, np.ndarray],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    *,
    steps: int = 196,
    default_threshold: float = 0.5,
    min_threshold: float = 0.02,
    max_threshold: float = 0.995,
    fallback_top1_ec1: bool = False,
    fallback_margin_ratio: float = 0.0,
    fallback_min_prob: float = 0.0,
    fallback_min_prob_ratio: float = 0.0,
    ec4_objective_weight: float = 0.5,
    rounds: int = 2,
) -> dict[str, float]:
    """Joint coordinate-ascent threshold optimization under top-down tree decoding.

    Optimizes ``(t_ec1, t_ec2, t_ec3, t_ec4)`` directly against top-down decoded
    ``(1 - w) * overall_micro_f1 + w * ec4_micro_f1``, preventing overly strict
    upstream EC1-EC3 thresholds from choking downstream EC3/EC4 recall.
    """
    min_thr = float(min_threshold)
    max_thr = float(max_threshold)
    w4 = min(max(float(ec4_objective_weight), 0.0), 1.0)
    clean_probs = {lv: _as_prob(probs[lv]) for lv in LEVELS if lv in probs}
    clean_targets = {lv: (np.asarray(targets[lv]) > 0) for lv in LEVELS if lv in targets}
    known_rows = {lv: np.flatnonzero(clean_targets[lv].any(axis=1)) for lv in LEVELS if lv in clean_targets}
    known_true = {lv: clean_targets[lv][known_rows[lv]] for lv in known_rows}
    true_pos_counts = {lv: int(np.count_nonzero(known_true[lv])) for lv in known_true}
    parent_arrays = _build_parent_index_arrays(clean_probs, parent_child_maps)

    best_thr: dict[str, float] = {}
    for lv in LEVELS:
        if lv in clean_probs and lv in known_rows and known_rows[lv].size > 0:
            best_thr[lv] = optimize_global_threshold(
                known_true[lv],
                clean_probs[lv][known_rows[lv]],
                steps=steps,
                default_threshold=default_threshold,
                min_threshold=min_thr,
                max_threshold=max_thr,
                beta=1.0,
            )
        else:
            best_thr[lv] = float(default_threshold)

    if not all(lv in clean_probs and lv in known_rows for lv in LEVELS) or known_rows["ec4"].size == 0:
        return best_thr

    def _eval_objective(thr_map: dict[str, float]) -> float:
        decoded = apply_top_down_threshold_decode(
            clean_probs,
            thr_map,
            parent_child_maps,
            fallback_top1_ec1=fallback_top1_ec1,
            fallback_margin_ratio=fallback_margin_ratio,
            fallback_min_prob=fallback_min_prob,
            fallback_min_prob_ratio=fallback_min_prob_ratio,
            _parent_arrays=parent_arrays,
        )
        tot_tp = 0
        tot_pred = 0
        tot_true = 0
        ec4_f1 = 0.0
        for lv in LEVELS:
            rows = known_rows[lv]
            if rows.size == 0:
                continue
            pred_b = decoded[lv][rows].astype(bool)
            true_b = known_true[lv]
            tp = int(np.count_nonzero(true_b & pred_b))
            pp = int(np.count_nonzero(pred_b))
            tr = true_pos_counts[lv]
            tot_tp += tp
            tot_pred += pp
            tot_true += tr
            if lv == "ec4":
                ec4_f1 = _safe_ratio(2.0 * tp, pp + tr)
        overall_f1 = _safe_ratio(2.0 * tot_tp, tot_pred + tot_true)
        return (1.0 - w4) * overall_f1 + w4 * ec4_f1

    best_score = _eval_objective(best_thr)
    coarse_grid = np.linspace(min_thr, max_thr, 21)

    for _ in range(max(int(rounds), 1)):
        improved = False
        for lv in ("ec1", "ec2", "ec3"):
            cur = best_thr[lv]
            local_lo = max(min_thr, cur - 0.25)
            local_hi = min(max_thr, cur + 0.12)
            local_grid = np.linspace(local_lo, local_hi, 19)
            candidates = np.unique(np.round(np.concatenate([coarse_grid, local_grid, [cur]]), 6))
            for cand in candidates:
                cand_f = float(cand)
                if cand_f == best_thr[lv]:
                    continue
                trial = dict(best_thr)
                trial[lv] = cand_f
                score = _eval_objective(trial)
                if score > best_score + 1e-12:
                    best_score = score
                    best_thr[lv] = cand_f
                    improved = True

        # Exact single-pass update for EC4 given active EC3 parents (O(N) fast path)
        decoded_cur = apply_top_down_threshold_decode(
            clean_probs,
            best_thr,
            parent_child_maps,
            fallback_top1_ec1=fallback_top1_ec1,
            fallback_margin_ratio=fallback_margin_ratio,
            fallback_min_prob=fallback_min_prob,
            fallback_min_prob_ratio=fallback_min_prob_ratio,
            _parent_arrays=parent_arrays,
        )
        ec4_rows = known_rows["ec4"]
        if "ec4" in parent_arrays:
            valid_c4, safe_p3 = parent_arrays["ec4"]
            p3_active = decoded_cur["ec3"][ec4_rows].astype(bool)[:, safe_p3]
            eff_ec4_prob = np.where(valid_c4[None, :], np.where(p3_active, clean_probs["ec4"][ec4_rows], 0.0), clean_probs["ec4"][ec4_rows])
        else:
            eff_ec4_prob = clean_probs["ec4"][ec4_rows]
        opt_t4 = optimize_global_threshold(
            known_true["ec4"],
            eff_ec4_prob,
            steps=steps,
            default_threshold=best_thr["ec4"],
            min_threshold=min_thr,
            max_threshold=max_thr,
            beta=1.0,
        )
        ec4_candidates = [opt_t4]
        if fallback_margin_ratio > 0.0:
            local4 = np.linspace(max(min_thr, opt_t4 - 0.15), min(max_thr, opt_t4 + 0.15), 13)
            ec4_candidates = np.unique(np.round(np.concatenate([[opt_t4, best_thr["ec4"]], local4]), 6)).tolist()
        for cand_f in ec4_candidates:
            cand_f = float(cand_f)
            trial = dict(best_thr)
            trial["ec4"] = cand_f
            score = _eval_objective(trial)
            if score > best_score + 1e-12:
                best_score = score
                best_thr["ec4"] = cand_f
                improved = True

        if not improved:
            break

    return best_thr


def decode_ec_tree_beam(
    probs: dict[str, np.ndarray],
    label_maps: dict[str, dict[str, int]],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    thresholds: float | dict[str, float | Sequence[float] | np.ndarray] | None = None,
    beam_size: int = 5,
    top_k: int = 5,
    scoring_mode: str = "min",
    level_weights: tuple[float, float, float, float] = (0.5, 0.8, 1.0, 1.3),
) -> list[list[dict[str, object]]]:
    """Top-down prefix-tree Beam Search returning sorted valid complete EC1-EC4 paths.

    Supported ``scoring_mode`` values:
      - ``"min"``: descending ``min(p1, p2, p3, p4)`` (exact chain joint prob under monotonicity)
      - ``"geo_mean"``: weighted geometric mean ``exp(sum w_l log p_l / sum w_l)``
    """
    beam_width = max(int(beam_size), 1)
    max_paths = max(int(top_k), 1)
    score_mode = str(scoring_mode).strip().lower()
    if score_mode not in {"min", "geo_mean"}:
        raise ValueError(f"Unsupported scoring_mode={scoring_mode!r}; expected 'min' or 'geo_mean'")
    w1, w2, w3, w4 = (float(x) for x in level_weights)
    w_tot = max(w1 + w2 + w3 + w4, 1e-8)
    level_probs: dict[str, np.ndarray] = {}
    for level in LEVELS:
        if level not in probs:
            raise ValueError(f"decode_ec_tree_beam requires probabilities for level {level!r}")
        arr = np.asarray(probs[level], dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"Expected 1-D or 2-D probability array for {level!r}, got shape {arr.shape}")
        level_probs[level] = arr

    num_samples = int(level_probs["ec1"].shape[0])
    idx_to_label: dict[str, dict[int, str]] = {
        level: {int(idx): str(name) for name, idx in label_maps.get(level, {}).items()}
        for level in LEVELS
    }

    children_by_edge: dict[str, dict[int, list[int]]] = {}
    for parent_level, child_level, key in [
        ("ec1", "ec2", "ec1_to_ec2"),
        ("ec2", "ec3", "ec2_to_ec3"),
        ("ec3", "ec4", "ec3_to_ec4"),
    ]:
        num_p = int(level_probs[parent_level].shape[1])
        num_c = int(level_probs[child_level].shape[1])
        adj: dict[int, list[int]] = {}
        for parent_idx, child_idx in parent_child_maps.get(key, []):
            p_i, c_i = int(parent_idx), int(child_idx)
            if 0 <= p_i < num_p and 0 <= c_i < num_c:
                adj.setdefault(p_i, []).append(c_i)
        children_by_edge[key] = adj

    thr_vectors: dict[str, np.ndarray] | None = None
    if thresholds is not None:
        thr_vectors = {}
        for level in LEVELS:
            raw_thr = thresholds.get(level, 0.5) if isinstance(thresholds, dict) else thresholds
            thr_vectors[level] = _threshold_values(raw_thr, level_probs[level].shape[1]).reshape(-1)

    p1_all = level_probs["ec1"]
    p2_all = level_probs["ec2"]
    p3_all = level_probs["ec3"]
    p4_all = level_probs["ec4"]
    num_ec1 = int(p1_all.shape[1])

    batch_results: list[list[dict[str, object]]] = []
    for sample_idx in range(num_samples):
        p1 = p1_all[sample_idx]
        p2 = p2_all[sample_idx]
        p3 = p3_all[sample_idx]
        p4 = p4_all[sample_idx]

        # Level 1 beam: (score, c1)
        ec1_order = np.argsort(-p1)[:beam_width] if num_ec1 > beam_width else np.argsort(-p1)
        if score_mode == "geo_mean":
            beam1 = [(w1 * math.log(max(float(p1[int(c1)]), 1e-12)), int(c1)) for c1 in ec1_order]
        else:
            beam1 = [(float(p1[int(c1)]), int(c1)) for c1 in ec1_order]

        # Level 2 beam: (score, c1, c2)
        beam2: list[tuple[float, int, int]] = []
        adj12 = children_by_edge["ec1_to_ec2"]
        for s1, c1 in beam1:
            for c2 in adj12.get(c1, ()):
                sc2 = (s1 + w2 * math.log(max(float(p2[c2]), 1e-12))) if score_mode == "geo_mean" else min(s1, float(p2[c2]))
                beam2.append((sc2, c1, c2))
        beam2.sort(key=lambda item: item[0], reverse=True)
        beam2 = beam2[:beam_width]

        # Level 3 beam: (score, c1, c2, c3)
        beam3: list[tuple[float, int, int, int]] = []
        adj23 = children_by_edge["ec2_to_ec3"]
        for s2, c1, c2 in beam2:
            for c3 in adj23.get(c2, ()):
                sc3 = (s2 + w3 * math.log(max(float(p3[c3]), 1e-12))) if score_mode == "geo_mean" else min(s2, float(p3[c3]))
                beam3.append((sc3, c1, c2, c3))
        beam3.sort(key=lambda item: item[0], reverse=True)
        beam3 = beam3[:beam_width]

        # Level 4 expansion: (joint_prob, c1, c2, c3, c4)
        beam4: list[tuple[float, int, int, int, int]] = []
        adj34 = children_by_edge["ec3_to_ec4"]
        for s3, c1, c2, c3 in beam3:
            for c4 in adj34.get(c3, ()):
                if score_mode == "geo_mean":
                    sc4 = math.exp((s3 + w4 * math.log(max(float(p4[c4]), 1e-12))) / w_tot)
                else:
                    sc4 = min(s3, float(p4[c4]))
                beam4.append((sc4, c1, c2, c3, c4))
        beam4.sort(key=lambda item: item[0], reverse=True)

        sample_paths: list[dict[str, object]] = []
        for joint_prob, c1, c2, c3, c4 in beam4[:max_paths]:
            p1_v, p2_v, p3_v, p4_v = float(p1[c1]), float(p2[c2]), float(p3[c3]), float(p4[c4])
            if thr_vectors is not None:
                passed = {
                    "ec1": bool(p1_v >= float(thr_vectors["ec1"][c1])),
                    "ec2": bool(p2_v >= float(thr_vectors["ec2"][c2])),
                    "ec3": bool(p3_v >= float(thr_vectors["ec3"][c3])),
                    "ec4": bool(p4_v >= float(thr_vectors["ec4"][c4])),
                }
                passed_all: bool | None = all(passed.values())
            else:
                passed = None
                passed_all = None
            sample_paths.append(
                {
                    "ec1": idx_to_label["ec1"].get(c1, str(c1)),
                    "ec2": idx_to_label["ec2"].get(c2, str(c2)),
                    "ec3": idx_to_label["ec3"].get(c3, str(c3)),
                    "ec4": idx_to_label["ec4"].get(c4, str(c4)),
                    "indices": {"ec1": c1, "ec2": c2, "ec3": c3, "ec4": c4},
                    "probs": {"ec1": p1_v, "ec2": p2_v, "ec3": p3_v, "ec4": p4_v},
                    "joint_prob": float(joint_prob),
                    "passed_thresholds": passed,
                    "passed_all_thresholds": passed_all,
                }
            )
        batch_results.append(sample_paths)
    return batch_results


def build_metric_cache(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float | Sequence[float] | np.ndarray = 0.5,
    *,
    y_pred: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    y_true = _as_binary(y_true)
    y_prob = _as_prob(y_prob)
    threshold_values = _threshold_values(threshold, y_prob.shape[1])
    y_pred_arr = _as_binary(y_pred) if y_pred is not None else (y_prob >= threshold_values).astype(np.int64)
    tp, fp, fn, tn = _confusion_counts(y_true, y_pred_arr, axis=0)
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)
    return {
        "threshold": threshold_values.reshape(-1) if threshold_values.size > 1 else float(threshold_values[0, 0]),
        "y_true": y_true,
        "y_prob": y_prob,
        "y_pred": y_pred_arr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auprc": _per_class_average_precision(y_true, y_prob),
        "auroc": _per_class_roc_auc(y_true, y_prob),
    }


def multifunctional_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Micro P/R/F1 & exact match strictly on multi-functional enzymes (>=2 active labels)."""
    yt = _as_binary(y_true)
    yp = _as_binary(y_pred)
    multi_mask = yt.sum(axis=1) >= 2
    count = int(multi_mask.sum())
    if count == 0:
        return {
            "multifunctional_sample_count": 0.0,
            "multifunctional_precision_micro": 0.0,
            "multifunctional_recall_micro": 0.0,
            "multifunctional_f1_micro": 0.0,
            "multifunctional_exact_match": 0.0,
        }
    yt_m = yt[multi_mask]
    yp_m = yp[multi_mask]
    tp, fp, fn, _ = _confusion_counts(yt_m, yp_m, axis=None)
    p = _safe_ratio(tp, tp + fp)
    r = _safe_ratio(tp, tp + fn)
    f1 = _safe_ratio(2.0 * p * r, p + r)
    exact = float(np.mean(np.all(yt_m == yp_m, axis=1)))
    return {
        "multifunctional_sample_count": float(count),
        "multifunctional_precision_micro": p,
        "multifunctional_recall_micro": r,
        "multifunctional_f1_micro": f1,
        "multifunctional_exact_match": exact,
    }


def _metric_cache(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float | Sequence[float] | np.ndarray,
    metric_cache: dict[str, np.ndarray | float] | None,
) -> dict[str, np.ndarray | float]:
    if metric_cache is not None and _same_threshold(metric_cache.get("threshold"), threshold, np.asarray(y_prob).shape[1]):
        return metric_cache
    return build_metric_cache(y_true, y_prob, threshold=threshold)


def _macro_average_precision(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return _nanmean_or_zero(_per_class_average_precision(y_true, y_prob))


def _macro_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return _nanmean_or_zero(_per_class_roc_auc(y_true, y_prob))


def _micro_average_precision(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if y_true.sum() == 0:
        return 0.0
    return _safe_metric(lambda: average_precision_score(y_true.ravel(), y_prob.ravel()))


def _micro_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    flat = y_true.ravel()
    if flat.size == 0 or flat.min() == flat.max():
        return 0.0
    return _safe_metric(lambda: roc_auc_score(flat, y_prob.ravel()), default=0.5)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 15) -> float:
    y_true = _as_binary(y_true).ravel()
    y_prob = _as_prob(y_prob).ravel()
    if y_prob.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    ece = 0.0
    for idx in range(len(edges) - 1):
        lo, hi = edges[idx], edges[idx + 1]
        if idx == len(edges) - 2:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if not mask.any():
            continue
        confidence = float(y_prob[mask].mean())
        accuracy = float(y_true[mask].mean())
        ece += float(mask.mean()) * abs(accuracy - confidence)
    return float(ece)


def fmax_score(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    thresholds: Sequence[float] | None = None,
    steps: int = 101,
) -> dict[str, float]:
    y_true = _as_binary(y_true)
    y_prob = _as_prob(y_prob)
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, int(steps))
    best = {"fmax": 0.0, "fmax_threshold": 0.0, "fmax_precision": 0.0, "fmax_recall": 0.0}
    true_bool = y_true.astype(bool)
    positives = int(true_bool.sum())
    for threshold in thresholds:
        pred_bool = y_prob >= float(threshold)
        true_positive = int(np.count_nonzero(pred_bool & true_bool))
        precision = _safe_ratio(true_positive, int(np.count_nonzero(pred_bool)))
        recall = _safe_ratio(true_positive, positives)
        denom = precision + recall
        f1 = 0.0 if denom == 0 else 2.0 * precision * recall / denom
        if f1 > best["fmax"]:
            best = {
                "fmax": float(f1),
                "fmax_threshold": float(threshold),
                "fmax_precision": float(precision),
                "fmax_recall": float(recall),
            }
    return best


def topk_metrics(y_true: np.ndarray, y_prob: np.ndarray, ks: Sequence[int] = (1, 3, 5)) -> dict[str, float]:
    y_true = _as_binary(y_true)
    y_prob = _as_prob(y_prob)
    if y_prob.ndim != 2 or y_prob.shape[0] == 0 or y_prob.shape[1] == 0:
        return {f"top{k}_{name}": 0.0 for k in ks for name in ("hit", "precision", "recall", "full_recall")} | {
            f"top{k}_exact_match": 0.0 for k in ks
        }
    metrics: dict[str, float] = {}
    positives_per_row = y_true.sum(axis=1)
    rows = np.arange(y_true.shape[0])[:, None]
    for k_value in ks:
        k = min(int(k_value), y_prob.shape[1])
        if k <= 0:
            continue
        topk = np.argpartition(-y_prob, kth=k - 1, axis=1)[:, :k]
        hits = y_true[rows, topk].sum(axis=1)
        has_positive = positives_per_row > 0
        metrics[f"top{k_value}_hit"] = float(np.mean(hits[has_positive] > 0)) if has_positive.any() else 0.0
        metrics[f"top{k_value}_precision"] = float(np.mean(hits / float(k)))
        row_recall = np.divide(hits, positives_per_row, out=np.zeros_like(hits, dtype=np.float64), where=positives_per_row > 0)
        metrics[f"top{k_value}_recall"] = float(row_recall[has_positive].mean()) if has_positive.any() else 0.0
        metrics[f"top{k_value}_full_recall"] = float(np.mean((hits >= positives_per_row)[has_positive])) if has_positive.any() else 0.0
        metrics[f"top{k_value}_exact_match"] = float(np.mean((hits == positives_per_row) & (positives_per_row == k)))
    return metrics


def single_label_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    y_true = _as_binary(y_true)
    y_prob = _as_prob(y_prob)
    sample_count = int(y_true.shape[0]) if y_true.ndim == 2 else 0
    eligible = y_true.sum(axis=1) == 1 if y_true.ndim == 2 else np.zeros(0, dtype=bool)
    single_count = int(eligible.sum())
    metrics = {
        "single_label_sample_count": float(single_count),
        "single_label_sample_fraction": _safe_ratio(single_count, sample_count),
        "single_label_excluded_sample_count": float(sample_count - single_count),
        "single_label_class_count": 0.0,
        "single_label_accuracy": 0.0,
        "single_label_balanced_accuracy": 0.0,
        "single_label_precision_macro": 0.0,
        "single_label_precision_micro": 0.0,
        "single_label_precision_weighted": 0.0,
        "single_label_recall_macro": 0.0,
        "single_label_recall_micro": 0.0,
        "single_label_recall_weighted": 0.0,
        "single_label_f1_macro": 0.0,
        "single_label_f1_micro": 0.0,
        "single_label_f1_weighted": 0.0,
        "single_label_mcc": 0.0,
        "single_label_mean_reciprocal_rank": 0.0,
        "single_label_cross_entropy": 0.0,
        "single_label_brier_score": 0.0,
        "single_label_auprc_macro": 0.0,
        "single_label_auprc_micro": 0.0,
        "single_label_auroc_macro": 0.0,
        "single_label_auroc_micro": 0.0,
    }
    for k_value in ks:
        metrics[f"single_label_top{k_value}_accuracy"] = 0.0
    if single_count == 0 or y_prob.ndim != 2 or y_prob.shape[1] == 0:
        return metrics

    true_index = np.argmax(y_true[eligible], axis=1)
    probabilities = y_prob[eligible]
    predicted_index = np.argmax(probabilities, axis=1)
    observed_labels = np.unique(true_index)
    normalized = probabilities / np.maximum(probabilities.sum(axis=1, keepdims=True), 1e-12)
    zero_rows = probabilities.sum(axis=1) <= 0
    if zero_rows.any():
        normalized[zero_rows] = 1.0 / probabilities.shape[1]
    one_hot = np.eye(probabilities.shape[1], dtype=np.float64)[true_index]
    ranks = np.argsort(-probabilities, axis=1)
    true_rank = np.argmax(ranks == true_index[:, None], axis=1) + 1
    accuracy = float(np.mean(predicted_index == true_index))
    balanced_accuracy = _safe_metric(lambda: balanced_accuracy_score(true_index, predicted_index)) if observed_labels.size > 1 else accuracy
    mcc = _safe_metric(lambda: matthews_corrcoef(true_index, predicted_index)) if np.unique(np.concatenate((true_index, predicted_index))).size > 1 else 0.0

    metrics.update(
        {
            "single_label_class_count": float(observed_labels.size),
            "single_label_accuracy": accuracy,
            "single_label_balanced_accuracy": balanced_accuracy,
            "single_label_precision_macro": _safe_metric(
                lambda: precision_score(true_index, predicted_index, labels=observed_labels, average="macro", zero_division=0)
            ),
            "single_label_precision_micro": _safe_metric(
                lambda: precision_score(true_index, predicted_index, average="micro", zero_division=0)
            ),
            "single_label_precision_weighted": _safe_metric(
                lambda: precision_score(true_index, predicted_index, labels=observed_labels, average="weighted", zero_division=0)
            ),
            "single_label_recall_macro": _safe_metric(
                lambda: recall_score(true_index, predicted_index, labels=observed_labels, average="macro", zero_division=0)
            ),
            "single_label_recall_micro": _safe_metric(
                lambda: recall_score(true_index, predicted_index, average="micro", zero_division=0)
            ),
            "single_label_recall_weighted": _safe_metric(
                lambda: recall_score(true_index, predicted_index, labels=observed_labels, average="weighted", zero_division=0)
            ),
            "single_label_f1_macro": _safe_metric(
                lambda: f1_score(true_index, predicted_index, labels=observed_labels, average="macro", zero_division=0)
            ),
            "single_label_f1_micro": _safe_metric(
                lambda: f1_score(true_index, predicted_index, average="micro", zero_division=0)
            ),
            "single_label_f1_weighted": _safe_metric(
                lambda: f1_score(true_index, predicted_index, labels=observed_labels, average="weighted", zero_division=0)
            ),
            "single_label_mcc": mcc,
            "single_label_mean_reciprocal_rank": float(np.mean(1.0 / true_rank)),
            "single_label_cross_entropy": float(-np.mean(np.log(np.maximum(normalized[np.arange(single_count), true_index], 1e-12)))),
            "single_label_brier_score": float(np.mean(np.sum((normalized - one_hot) ** 2, axis=1))),
            "single_label_auprc_macro": _macro_average_precision(one_hot, normalized),
            "single_label_auprc_micro": _micro_average_precision(one_hot, normalized),
            "single_label_auroc_macro": _macro_roc_auc(one_hot, normalized),
            "single_label_auroc_micro": _micro_roc_auc(one_hot, normalized),
        }
    )
    for k_value in ks:
        k = min(int(k_value), probabilities.shape[1])
        metrics[f"single_label_top{k_value}_accuracy"] = (
            float(np.mean(np.any(ranks[:, :k] == true_index[:, None], axis=1))) if k > 0 else 0.0
        )
    return metrics


def closed_set_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_support: np.ndarray,
    threshold: float | Sequence[float] | np.ndarray = 0.5,
    *,
    fmax_steps: int = 101,
    calibration_bins: int = 15,
) -> dict[str, float]:
    y_true = _as_binary(y_true)
    y_prob = _as_prob(y_prob)
    support = np.asarray(class_support, dtype=np.float64).reshape(-1)
    if support.size != y_true.shape[1]:
        raise ValueError("class_support must match the number of prediction classes")
    seen = support > 0
    unseen = ~seen
    unseen_positive_by_row = y_true[:, unseen].sum(axis=1) if unseen.any() else np.zeros(y_true.shape[0], dtype=np.int64)
    metrics = {
        "train_seen_class_count": float(seen.sum()),
        "train_unseen_class_count": float(unseen.sum()),
        "zero_shot_positive_count": float(unseen_positive_by_row.sum()),
        "zero_shot_sample_count": float(np.count_nonzero(unseen_positive_by_row)),
        "closed_set_sample_count": float(y_true.shape[0] - np.count_nonzero(unseen_positive_by_row)),
    }
    if not seen.any():
        return metrics
    threshold_values = _threshold_values(threshold, y_true.shape[1]).reshape(-1)[seen]
    closed = multilabel_metrics(
        y_true[:, seen],
        y_prob[:, seen],
        threshold=threshold_values,
        fmax_steps=fmax_steps,
        calibration_bins=calibration_bins,
    )
    for key in ("f1_macro", "f1_micro", "precision_macro", "precision_micro", "recall_macro", "recall_micro", "mcc_micro", "auprc_macro", "auprc_micro", "auroc_macro", "auroc_micro", "fmax"):
        metrics[f"closed_{key}"] = closed[key]
    return metrics


def multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float | Sequence[float] | np.ndarray = 0.5,
    *,
    fmax_steps: int = 101,
    calibration_bins: int = 15,
    metric_cache: dict[str, np.ndarray | float] | None = None,
) -> dict[str, float]:
    cache = _metric_cache(y_true, y_prob, threshold, metric_cache)
    y_true = cache["y_true"]
    y_prob = cache["y_prob"]
    y_pred = cache["y_pred"]
    flat_true = y_true.ravel()
    flat_pred = y_pred.ravel()
    tp, fp, fn, tn = _confusion_counts(y_true, y_pred, axis=None)
    precision_micro = _safe_ratio(tp, tp + fp)
    recall_micro = _safe_ratio(tp, tp + fn)
    f1_micro = _safe_ratio(2.0 * precision_micro * recall_micro, precision_micro + recall_micro)
    mcc_denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    observed = y_true.sum(axis=0) > 0
    unobserved = ~observed
    unobserved_label_fp_count = int(y_pred[:, unobserved].sum()) if unobserved.any() else 0
    predicted_positive_count = int(y_pred.sum())
    return {
        "f1_macro": float(np.mean(cache["f1"])) if y_true.shape[1] else 0.0,
        "f1_macro_observed": float(np.mean(cache["f1"][observed])) if observed.any() else 0.0,
        "observed_class_count": float(observed.sum()),
        "unobserved_class_count": float(unobserved.sum()),
        "class_coverage": _safe_ratio(observed.sum(), y_true.shape[1]),
        "unobserved_label_fp_count": float(unobserved_label_fp_count),
        "unobserved_label_fp_rate": _safe_ratio(unobserved_label_fp_count, predicted_positive_count),
        "unobserved_label_prediction_per_sample": _safe_ratio(unobserved_label_fp_count, y_true.shape[0]),
        "f1_micro": f1_micro,
        "precision_macro": float(np.mean(cache["precision"])) if y_true.shape[1] else 0.0,
        "precision_micro": precision_micro,
        "recall_macro": float(np.mean(cache["recall"])) if y_true.shape[1] else 0.0,
        "recall_micro": recall_micro,
        "mcc_micro": 0.0 if mcc_denom == 0.0 else float((tp * tn - fp * fn) / mcc_denom),
        "subset_accuracy": float(np.mean(np.equal(y_true, y_pred).all(axis=1))) if y_true.shape[0] else 0.0,
        "hamming_loss": float(np.mean(flat_true != flat_pred)) if flat_true.size else 0.0,
        "auprc_micro": _micro_average_precision(y_true, y_prob),
        "auprc_macro": _nanmean_or_zero(cache["auprc"]),
        "auroc_micro": _micro_roc_auc(y_true, y_prob),
        "auroc_macro": _nanmean_or_zero(cache["auroc"]),
        "brier_score": float(np.mean((y_prob - y_true) ** 2)) if y_true.size else 0.0,
        "ece": expected_calibration_error(y_true, y_prob, bins=calibration_bins),
        "coverage_error": _safe_metric(lambda: coverage_error(y_true, y_prob)),
        "label_ranking_loss": _safe_metric(lambda: label_ranking_loss(y_true, y_prob)),
        "label_ranking_average_precision": _safe_metric(lambda: label_ranking_average_precision_score(y_true, y_prob)),
        **fmax_score(y_true, y_prob, steps=fmax_steps),
    }


def topk_hit_rate(y_true: np.ndarray, y_prob: np.ndarray, k: int = 5) -> float:
    return topk_metrics(y_true, y_prob, ks=(k,)).get(f"top{k}_hit", 0.0)


def class_frequency_bucket_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_support: np.ndarray | None = None,
    *,
    threshold: float | Sequence[float] | np.ndarray = 0.5,
    low_max_support: int = 50,
    metric_cache: dict[str, np.ndarray | float] | None = None,
) -> dict[str, float]:
    cache = _metric_cache(y_true, y_prob, threshold, metric_cache)
    y_true = cache["y_true"]
    y_prob = cache["y_prob"]
    y_pred = cache["y_pred"]
    observed = y_true.sum(axis=0) > 0
    support = np.asarray(class_support if class_support is not None else y_true.sum(axis=0), dtype=np.float64)
    buckets = {
        "low": (support > 0) & (support <= int(low_max_support)),
        "high": support > int(low_max_support),
    }
    metrics: dict[str, float] = {}
    for name, mask in buckets.items():
        class_count = int(mask.sum())
        observed_mask = mask & observed
        observed_class_count = int(observed_mask.sum())
        metrics[f"{name}_class_count"] = float(class_count)
        metrics[f"{name}_observed_class_count"] = float(observed_class_count)
        metrics[f"{name}_class_coverage"] = _safe_ratio(observed_class_count, class_count)
        if not mask.any():
            metrics[f"{name}_f1_macro"] = 0.0
            metrics[f"{name}_f1_macro_observed"] = 0.0
            metrics[f"{name}_f1_micro"] = 0.0
            metrics[f"{name}_precision_macro"] = 0.0
            metrics[f"{name}_precision_macro_observed"] = 0.0
            metrics[f"{name}_precision_micro"] = 0.0
            metrics[f"{name}_recall_macro"] = 0.0
            metrics[f"{name}_recall_macro_observed"] = 0.0
            metrics[f"{name}_recall_micro"] = 0.0
            metrics[f"{name}_auprc_macro"] = 0.0
            metrics[f"{name}_auprc_micro"] = 0.0
            metrics[f"{name}_auroc_macro"] = 0.0
            continue
        tp, fp, fn, _ = _confusion_counts(y_true[:, mask], y_pred[:, mask], axis=None)
        precision_micro = _safe_ratio(tp, tp + fp)
        recall_micro = _safe_ratio(tp, tp + fn)
        metrics[f"{name}_f1_macro"] = float(np.mean(cache["f1"][mask]))
        metrics[f"{name}_f1_macro_observed"] = (
            float(np.mean(cache["f1"][observed_mask])) if observed_mask.any() else 0.0
        )
        metrics[f"{name}_precision_macro"] = float(np.mean(cache["precision"][mask]))
        metrics[f"{name}_precision_macro_observed"] = (
            float(np.mean(cache["precision"][observed_mask])) if observed_mask.any() else 0.0
        )
        metrics[f"{name}_precision_micro"] = precision_micro
        metrics[f"{name}_recall_macro"] = float(np.mean(cache["recall"][mask]))
        metrics[f"{name}_recall_macro_observed"] = (
            float(np.mean(cache["recall"][observed_mask])) if observed_mask.any() else 0.0
        )
        metrics[f"{name}_recall_micro"] = recall_micro
        metrics[f"{name}_f1_micro"] = _safe_ratio(
            2.0 * precision_micro * recall_micro,
            precision_micro + recall_micro,
        )
        metrics[f"{name}_auprc_macro"] = _nanmean_or_zero(cache["auprc"], mask)
        metrics[f"{name}_auprc_micro"] = _micro_average_precision(y_true[:, mask], y_prob[:, mask])
        metrics[f"{name}_auroc_macro"] = _nanmean_or_zero(cache["auroc"], mask)
    return metrics


def _expand_ancestors(binary_by_level: dict[str, np.ndarray], parent_child_maps: dict[str, list[tuple[int, int]]]) -> dict[str, np.ndarray]:
    expanded = {level: _as_binary(values).copy() for level, values in binary_by_level.items()}
    for parent_level, child_level, key in [
        ("ec3", "ec4", "ec3_to_ec4"),
        ("ec2", "ec3", "ec2_to_ec3"),
        ("ec1", "ec2", "ec1_to_ec2"),
    ]:
        pairs = parent_child_maps.get(key, [])
        if not pairs or parent_level not in expanded or child_level not in expanded:
            continue
        for parent_idx, child_idx in pairs:
            if parent_idx < expanded[parent_level].shape[1] and child_idx < expanded[child_level].shape[1]:
                expanded[parent_level][:, parent_idx] = np.maximum(
                    expanded[parent_level][:, parent_idx],
                    expanded[child_level][:, child_idx],
                )
    return expanded


def hierarchy_violation_rate(
    probs: dict[str, np.ndarray],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    threshold: float | dict[str, float | Sequence[float] | np.ndarray] = 0.5,
    *,
    predictions: dict[str, np.ndarray] | None = None,
) -> float:
    violations = 0
    active_children = 0
    source = predictions if predictions is not None else probs
    for parent_level, child_level, key in [
        ("ec1", "ec2", "ec1_to_ec2"),
        ("ec2", "ec3", "ec2_to_ec3"),
        ("ec3", "ec4", "ec3_to_ec4"),
    ]:
        pairs = parent_child_maps.get(key, [])
        if not pairs or parent_level not in source or child_level not in source:
            continue
        if predictions is not None:
            parent_pred = _as_binary(predictions[parent_level]).astype(bool)
            child_pred = _as_binary(predictions[child_level]).astype(bool)
        else:
            parent_prob = _as_prob(probs[parent_level])
            child_prob = _as_prob(probs[child_level])
            if isinstance(threshold, dict):
                parent_threshold = _threshold_values(threshold.get(parent_level, 0.5), parent_prob.shape[1])
                child_threshold = _threshold_values(threshold.get(child_level, 0.5), child_prob.shape[1])
            else:
                parent_threshold = _threshold_values(threshold, parent_prob.shape[1])
                child_threshold = _threshold_values(threshold, child_prob.shape[1])
            parent_pred = parent_prob >= parent_threshold
            child_pred = child_prob >= child_threshold
        valid_pairs = [
            (int(p_i), int(c_i))
            for p_i, c_i in pairs
            if 0 <= int(p_i) < parent_pred.shape[1] and 0 <= int(c_i) < child_pred.shape[1]
        ]
        if not valid_pairs:
            continue
        p_idx = np.fromiter((p for p, _ in valid_pairs), dtype=np.int64)
        c_idx = np.fromiter((c for _, c in valid_pairs), dtype=np.int64)
        active = child_pred[:, c_idx]
        active_children += int(active.sum())
        violations += int((active & ~parent_pred[:, p_idx]).sum())
    return float(violations / active_children) if active_children else 0.0


def parent_child_consistency_rate(
    probs: dict[str, np.ndarray],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    threshold: float | dict[str, float | Sequence[float] | np.ndarray] = 0.5,
    *,
    predictions: dict[str, np.ndarray] | None = None,
) -> float:
    return 1.0 - hierarchy_violation_rate(
        probs,
        parent_child_maps,
        threshold=threshold,
        predictions=predictions,
    )


def hierarchical_metrics(
    targets: dict[str, np.ndarray],
    probs: dict[str, np.ndarray],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    threshold: float | dict[str, float | Sequence[float] | np.ndarray] = 0.5,
    known_level_masks: dict[str, np.ndarray] | None = None,
    *,
    predictions: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    target_expanded = _expand_ancestors(targets, parent_child_maps)
    pred_binary = {}
    for level, values in probs.items():
        if predictions is not None and level in predictions:
            pred_binary[level] = _as_binary(predictions[level])
        else:
            y_prob = _as_prob(values)
            level_threshold = threshold.get(level, 0.5) if isinstance(threshold, dict) else threshold
            pred_binary[level] = (y_prob >= _threshold_values(level_threshold, y_prob.shape[1])).astype(np.int64)
    pred_expanded = _expand_ancestors(pred_binary, parent_child_maps)
    true_parts = []
    pred_parts = []
    for level in LEVELS:
        if level not in target_expanded or level not in pred_expanded:
            continue
        level_true = target_expanded[level]
        level_pred = pred_expanded[level]
        if known_level_masks is not None and level in known_level_masks:
            known = np.asarray(known_level_masks[level], dtype=bool).reshape(-1)
            if known.size != level_true.shape[0]:
                raise ValueError(
                    f"known_level_masks[{level!r}] has {known.size} rows, "
                    f"expected {level_true.shape[0]}"
                )
            level_true = level_true[known]
            level_pred = level_pred[known]
        if level_true.size == 0:
            continue
        true_parts.append(level_true.reshape(-1))
        pred_parts.append(level_pred.reshape(-1))
    if not true_parts:
        return {
            "hierarchical_precision": 0.0,
            "hierarchical_recall": 0.0,
            "hierarchical_f1": 0.0,
            "hierarchy_violation_rate": 0.0,
            "hierarchy_consistency": 1.0,
        }
    y_true = np.concatenate(true_parts, axis=0)
    y_pred = np.concatenate(pred_parts, axis=0)
    tp, fp, fn, _ = _confusion_counts(y_true, y_pred, axis=None)
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    denom = precision + recall
    return {
        "hierarchical_precision": float(precision),
        "hierarchical_recall": float(recall),
        "hierarchical_f1": 0.0 if denom == 0 else float(2.0 * precision * recall / denom),
        "hierarchy_violation_rate": hierarchy_violation_rate(probs, parent_child_maps, threshold=threshold, predictions=predictions),
        "hierarchy_consistency": parent_child_consistency_rate(probs, parent_child_maps, threshold=threshold, predictions=predictions),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    resamples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> tuple[float, float]:
    y_true = _as_binary(y_true)
    y_prob = _as_prob(y_prob)
    if y_true.shape[0] == 0 or resamples <= 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(int(resamples)):
        indices = rng.integers(0, y_true.shape[0], size=y_true.shape[0])
        values.append(float(metric_fn(y_true[indices], y_prob[indices])))
    alpha = (1.0 - float(confidence)) / 2.0
    return (
        _safe_float(np.quantile(values, alpha)),
        _safe_float(np.quantile(values, 1.0 - alpha)),
    )
