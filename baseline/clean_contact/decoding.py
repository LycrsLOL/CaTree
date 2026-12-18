from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from catree.dataloader.ec_labels import LEVELS  # noqa: E402
from catree.training.metrics import (  # noqa: E402
    apply_top_down_threshold_decode,
    optimize_micro_f1_threshold,
)


def clean_maximum_separation(
    top_distances: np.ndarray,
    *,
    first_grad: bool = True,
    use_max_grad: bool = False,
) -> int:
    """Exact upstream CLEAN / CLEAN-Contact maximum-separation cutoff index.

    Faithful verbatim port of ``PNNL-CompBio/CLEAN-Contact``
    ``src/CLEAN/evaluate.py:maximum_separation(dist_lst, first_grad=True, use_max_grad=False)``:
      1. ``gamma = np.append(d[1:], np.repeat(d[-1], 10))``
      2. ``sep_lst = np.abs(d - np.mean(gamma))``
      3. ``sep_grad = np.abs(sep_lst[:-1] - sep_lst[1:])``
      4. Select first (``first_grad=True``) or last index with ``sep_grad > mean(sep_grad)``
         (or ``argmax(sep_grad)`` if ``use_max_grad=True``), guarding empty ``large_grads``.
      5. Cap ``if max_sep_i >= 5: max_sep_i = 0`` to prevent tail over-prediction.
    Predictions include indices ``0 .. max_sep_i`` inclusive (at least top-1).
    """
    d = np.asarray(top_distances, dtype=np.float64).reshape(-1)
    k = d.size
    if k <= 1:
        return 0
    opt = 0 if first_grad else -1
    gamma = np.append(d[1:], np.repeat(d[-1], 10))
    sep_lst = np.abs(d - np.mean(gamma))
    sep_grad = np.abs(sep_lst[:-1] - sep_lst[1:])
    if use_max_grad:
        max_sep_i = int(np.argmax(sep_grad))
    else:
        large_grads = np.where(sep_grad > np.mean(sep_grad))[0]
        if large_grads.size == 0:
            return 0
        max_sep_i = int(large_grads[opt])
    if max_sep_i >= 5:
        max_sep_i = 0
    return max_sep_i


def propagate_ancestors_from_ec4(
    ec4_binary: np.ndarray,
    ec4_scores: np.ndarray,
    ec4_map: Mapping[str, int],
    label_maps: Mapping[str, Mapping[str, int]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Propagate EC4 binary predictions (OR union) and scores (MAX) up to EC3/EC2/EC1.

    Guarantees 0.00% parent-child hierarchy violation across EC1-EC4.
    """
    n, n_ec4 = ec4_binary.shape
    inv4 = [""] * n_ec4
    for label, idx in ec4_map.items():
        inv4[int(idx)] = str(label)

    preds: dict[str, np.ndarray] = {"ec4": np.asarray(ec4_binary, dtype=np.uint8)}
    scores: dict[str, np.ndarray] = {"ec4": np.asarray(ec4_scores, dtype=np.float32)}

    for level in ("ec1", "ec2", "ec3"):
        depth = int(level[-1])
        cmap = label_maps[level]
        n_cls = len(cmap)
        p_lv = np.zeros((n, n_cls), dtype=np.uint8)
        s_lv = np.zeros((n, n_cls), dtype=np.float32)

        children_by_parent: dict[int, list[int]] = {}
        for idx4, ec4_str in enumerate(inv4):
            anc = ".".join(ec4_str.split(".")[:depth])
            pidx = cmap.get(anc)
            if pidx is not None:
                children_by_parent.setdefault(int(pidx), []).append(idx4)

        for pidx, ch in children_by_parent.items():
            p_lv[:, pidx] = (preds["ec4"][:, ch].max(axis=1) > 0).astype(np.uint8)
            s_lv[:, pidx] = scores["ec4"][:, ch].max(axis=1)

        preds[level] = p_lv
        scores[level] = s_lv

    return preds, scores


def decode_clean_max_separation(
    distances: np.ndarray,
    ec_order: Sequence[str],
    ec4_map: Mapping[str, int],
    label_maps: Mapping[str, Mapping[str, int]],
    *,
    top_k: int = 10,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Native CLEAN-Contact maximum-separation decoding + continuous similarity scores."""
    dist = np.asarray(distances, dtype=np.float32)
    n, n_obs = dist.shape
    n_ec4 = len(ec4_map)

    obs_idx = np.asarray([ec4_map[ec] for ec in ec_order], dtype=np.int64)
    ec4_scores = np.zeros((n, n_ec4), dtype=np.float32)
    ec4_scores[:, obs_idx] = 1.0 / (1.0 + np.maximum(dist, 0.0))

    ec4_binary = np.zeros((n, n_ec4), dtype=np.uint8)
    k = min(int(top_k), n_obs)
    if k > 0 and n > 0:
        if k < n_obs:
            top_local = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
        else:
            top_local = np.broadcast_to(np.arange(n_obs, dtype=np.int64)[None, :], (n, n_obs)).copy()
        top_dist = np.take_along_axis(dist, top_local, axis=1)
        order = np.argsort(top_dist, axis=1, kind="stable")
        top_local = np.take_along_axis(top_local, order, axis=1)
        top_dist = np.take_along_axis(top_dist, order, axis=1)

        for row in range(n):
            cutoff = clean_maximum_separation(top_dist[row])
            chosen = obs_idx[top_local[row, : cutoff + 1]]
            ec4_binary[row, chosen] = 1

    return propagate_ancestors_from_ec4(ec4_binary, ec4_scores, ec4_map, label_maps)


def calibrate_global_micro_f1_thresholds(
    val_targets: Mapping[str, np.ndarray],
    val_scores: Mapping[str, np.ndarray],
    *,
    steps: int = 181,
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
    default_threshold: float = 0.5,
) -> dict[str, float]:
    """CaTree-matched validation-only global Micro-F1 threshold calibration per level."""
    thresholds: dict[str, float] = {}
    for level in LEVELS:
        yt = np.asarray(val_targets[level])
        yp = np.asarray(val_scores[level])
        known = yt.sum(axis=1) > 0
        if not np.any(known):
            thresholds[level] = float(default_threshold)
            continue
        best_thr, _ = optimize_micro_f1_threshold(
            yt[known],
            yp[known],
            steps=int(steps),
            default_threshold=float(default_threshold),
            min_threshold=float(min_threshold),
            max_threshold=float(max_threshold),
        )
        thresholds[level] = float(best_thr)
    return thresholds


def decode_with_calibrated_thresholds(
    scores_by_level: Mapping[str, np.ndarray],
    thresholds: Mapping[str, float],
    parent_child_maps: Mapping[str, list[tuple[int, int]]],
    *,
    top_down: bool = False,
) -> dict[str, np.ndarray]:
    """Apply fixed validation-calibrated scalar thresholds (flat or top-down gated)."""
    if top_down:
        return apply_top_down_threshold_decode(
            dict(scores_by_level),
            dict(thresholds),
            dict(parent_child_maps),
            fallback_top1_ec1=False,
        )
    preds: dict[str, np.ndarray] = {}
    for level in LEVELS:
        yp = np.asarray(scores_by_level[level], dtype=np.float64)
        thr = float(thresholds[level])
        preds[level] = (yp >= thr).astype(np.uint8)
    return preds
