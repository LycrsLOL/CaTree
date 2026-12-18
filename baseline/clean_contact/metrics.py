from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from catree.dataloader.ec_labels import LEVELS  # noqa: E402
from catree.training.evaluate import (  # noqa: E402
    _micro_summary,
    format_evaluation_result,
    summarize_seed_evaluations,
)
from catree.training.metrics import (  # noqa: E402
    fmax_score,
    hierarchy_violation_rate,
    micro_prf1_metrics,
    multilabel_metrics,
    parent_child_consistency_rate,
    single_label_metrics,
)


def _safe_ratio(num: float, den: float) -> float:
    return 0.0 if den == 0.0 else float(num) / float(den)


def compute_catree_micro_metrics(
    targets_by_level: Mapping[str, np.ndarray],
    scores_by_level: Mapping[str, np.ndarray],
    binary_by_level: Mapping[str, np.ndarray],
    parent_child_maps: Mapping[str, list[tuple[int, int]]],
    *,
    metric_prefix: str = "val",
    thresholds: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute exact CaTree Micro P/R/F1, MEAN, OVERALL, and HIERARCHY metrics.

    Uses ``catree.training.metrics.micro_prf1_metrics``, ``hierarchy_violation_rate``,
    ``parent_child_consistency_rate``, and ``catree.training.evaluate._micro_summary``
    directly so every eligible sample mask and metric definition is 100.0% identical
    to CaTree.
    """
    metrics: dict[str, float] = {}
    p_list: list[float] = []
    r_list: list[float] = []
    f1_list: list[float] = []
    total_tp = 0.0
    total_fp = 0.0
    total_fn = 0.0

    for level in LEVELS:
        yt = np.asarray(targets_by_level[level])
        yp = np.asarray(scores_by_level[level], dtype=np.float64)
        yb = np.asarray(binary_by_level[level])
        n_total = int(yt.shape[0])
        known = yt.sum(axis=1) > 0
        eligible = int(np.count_nonzero(known))

        p = f"{metric_prefix}_{level}"
        metrics[f"{p}_eligible_sample_count"] = float(eligible)
        metrics[f"{p}_excluded_unknown_sample_count"] = float(n_total - eligible)
        metrics[f"{p}_threshold_mean"] = (
            float(thresholds[level]) if (thresholds is not None and level in thresholds) else float("nan")
        )

        if eligible > 0:
            prf = micro_prf1_metrics(
                yt[known],
                yp[known],
                threshold=0.5,
                y_pred_override=yb[known],
            )
        else:
            prf = {
                "precision_micro": 0.0,
                "recall_micro": 0.0,
                "f1_micro": 0.0,
                "tp": 0.0,
                "fp": 0.0,
                "fn": 0.0,
                "support": 0.0,
                "predicted_positives": 0.0,
            }

        for k, v in prf.items():
            metrics[f"{p}_{k}"] = float(v)
        p_list.append(float(prf["precision_micro"]))
        r_list.append(float(prf["recall_micro"]))
        f1_list.append(float(prf["f1_micro"]))
        total_tp += float(prf["tp"])
        total_fp += float(prf["fp"])
        total_fn += float(prf["fn"])

    metrics[f"{metric_prefix}_mean_precision_micro"] = float(np.mean(p_list)) if p_list else 0.0
    metrics[f"{metric_prefix}_mean_recall_micro"] = float(np.mean(r_list)) if r_list else 0.0
    metrics[f"{metric_prefix}_mean_f1_micro"] = float(np.mean(f1_list)) if f1_list else 0.0

    overall_p = _safe_ratio(total_tp, total_tp + total_fp)
    overall_r = _safe_ratio(total_tp, total_tp + total_fn)
    metrics[f"{metric_prefix}_overall_precision_micro"] = overall_p
    metrics[f"{metric_prefix}_overall_recall_micro"] = overall_r
    metrics[f"{metric_prefix}_overall_f1_micro"] = _safe_ratio(2.0 * overall_p * overall_r, overall_p + overall_r)
    metrics[f"{metric_prefix}_overall_tp"] = total_tp
    metrics[f"{metric_prefix}_overall_fp"] = total_fp
    metrics[f"{metric_prefix}_overall_fn"] = total_fn

    pred_dict = {lv: np.asarray(binary_by_level[lv], dtype=np.uint8) for lv in LEVELS}
    score_dict = {lv: np.asarray(scores_by_level[lv], dtype=np.float64) for lv in LEVELS}
    viol = hierarchy_violation_rate(
        score_dict,
        dict(parent_child_maps),
        predictions=pred_dict,
    )
    cons = parent_child_consistency_rate(
        score_dict,
        dict(parent_child_maps),
        predictions=pred_dict,
    )
    metrics[f"{metric_prefix}_hierarchy_violation_rate"] = float(viol)
    metrics[f"{metric_prefix}_hierarchy_consistency"] = float(cons)

    # Replace NaN thresholds (for parameter-free max_separation) with 0.0 for JSON safety
    clean_metrics = {
        k: (0.0 if (isinstance(v, float) and np.isnan(v)) else v)
        for k, v in metrics.items()
    }
    micro_summary = _micro_summary(clean_metrics, metric_prefix)
    return clean_metrics, micro_summary


def compute_extended_jcim_metrics(
    targets_by_level: Mapping[str, np.ndarray],
    scores_by_level: Mapping[str, np.ndarray],
    binary_by_level: Mapping[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Compute supplementary JCIM metrics (threshold-free AUPRC/AUROC/Fmax + Single-Label)."""
    out: dict[str, dict[str, float]] = {}
    for level in LEVELS:
        yt = np.asarray(targets_by_level[level])
        yp = np.asarray(scores_by_level[level], dtype=np.float64)
        yb = np.asarray(binary_by_level[level])
        known = yt.sum(axis=1) > 0
        if not np.any(known):
            out[level] = {}
            continue
        yt_k = yt[known]
        yp_k = yp[known]
        yb_k = yb[known]

        # Threshold-free ranking metrics from scores = 1 / (1 + dist)
        ml_rank = multilabel_metrics(yt_k, yp_k, threshold=0.5, fmax_steps=101, calibration_bins=15)
        # Observed-class Macro F1 of the actual binary predictions
        tp_c = np.count_nonzero((yt_k > 0) & (yb_k > 0), axis=0).astype(np.float64)
        fp_c = np.count_nonzero((yt_k == 0) & (yb_k > 0), axis=0).astype(np.float64)
        fn_c = np.count_nonzero((yt_k > 0) & (yb_k == 0), axis=0).astype(np.float64)
        denom_c = 2.0 * tp_c + fp_c + fn_c
        f1_c = np.divide(2.0 * tp_c, denom_c, out=np.zeros_like(tp_c), where=denom_c > 0)
        obs = yt_k.sum(axis=0) > 0

        sl = single_label_metrics(yt_k, yp_k, ks=(1, 3, 5))
        fmax = fmax_score(yt_k, yp_k, steps=101)
        out[level] = {
            "eligible_samples": float(int(np.count_nonzero(known))),
            "f1_macro": float(f1_c.mean()) if f1_c.size else 0.0,
            "f1_macro_observed": float(f1_c[obs].mean()) if obs.any() else 0.0,
            "subset_accuracy": float(np.mean(np.all((yt_k > 0) == (yb_k > 0), axis=1))),
            "auprc_micro": float(ml_rank["auprc_micro"]),
            "auroc_micro": float(ml_rank["auroc_micro"]),
            "fmax": float(fmax["fmax"]),
            "fmax_threshold": float(fmax["fmax_threshold"]),
            "single_label_sample_count": float(sl["single_label_sample_count"]),
            "single_label_accuracy": float(sl["single_label_accuracy"]),
            "single_label_f1_macro": float(sl["single_label_f1_macro"]),
            "single_label_top3_accuracy": float(sl["single_label_top3_accuracy"]),
            "single_label_top5_accuracy": float(sl["single_label_top5_accuracy"]),
            "single_label_mrr": float(sl["single_label_mean_reciprocal_rank"]),
        }
    return out


__all__ = [
    "compute_extended_jcim_metrics",
    "compute_catree_micro_metrics",
    "format_evaluation_result",
    "summarize_seed_evaluations",
]
