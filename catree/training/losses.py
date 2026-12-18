from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


EC_LEVELS = ("ec1", "ec2", "ec3", "ec4")
HIERARCHY_EDGES = (
    ("ec1", "ec2", "ec1_to_ec2"),
    ("ec2", "ec3", "ec2_to_ec3"),
    ("ec3", "ec4", "ec3_to_ec4"),
)


def _masked_mean(
    loss: torch.Tensor,
    sample_mask: torch.Tensor | None = None,
    target_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if sample_mask is None and target_mask is None:
        return loss.mean()
    row_mask = None
    if sample_mask is not None:
        mask = sample_mask.to(device=loss.device)
        if mask.dim() != 1:
            mask = mask.view(mask.size(0), -1).any(dim=1)
        row_mask = mask.to(dtype=loss.dtype).view(-1, 1)
    if target_mask is not None:
        elem_mask = target_mask.to(device=loss.device, dtype=loss.dtype).view(loss.shape)
        if row_mask is not None:
            elem_mask = elem_mask * row_mask
    else:
        elem_mask = row_mask.expand_as(loss)  # type: ignore[union-attr]
    return (loss * elem_mask).sum() / elem_mask.sum().clamp_min(1.0)


class FocalBCELoss(nn.Module):
    """Numerically stable, zero-sync FP32 Focal Binary Cross-Entropy loss."""

    def __init__(self, gamma: float = 2.0, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = float(gamma)
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.to(device=logits.device, dtype=torch.float32)
        pos_weight = self.pos_weight
        if pos_weight is not None and pos_weight.device != logits.device:
            pos_weight = pos_weight.to(device=logits.device, dtype=torch.float32)
        bce = F.binary_cross_entropy_with_logits(
            logits_f, targets_f, reduction="none", pos_weight=pos_weight
        )
        if self.gamma > 0.0:
            probs = torch.sigmoid(logits_f)
            pt = probs * targets_f + (1.0 - probs) * (1.0 - targets_f)
            loss = ((1.0 - pt).clamp_min(0.0).pow(self.gamma)) * bce
        else:
            loss = bce
        return _masked_mean(loss, sample_mask=sample_mask, target_mask=target_mask)


def _asymmetric_loss_elements(
    logits_f: torch.Tensor,
    targets_f: torch.Tensor,
    *,
    gamma_pos: float = 0.0,
    gamma_neg: float = 2.0,
    clip: float = 0.05,
    pos_weight: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Elementwise FP32 Asymmetric Loss shared by primary and conditional heads."""
    xs_pos = torch.sigmoid(logits_f)
    xs_neg = 1.0 - xs_pos
    if clip > 0.0:
        xs_neg = (xs_neg + clip).clamp_max(1.0)

    los_pos = targets_f * torch.log(xs_pos.clamp_min(eps))
    los_neg = (1.0 - targets_f) * torch.log(xs_neg.clamp_min(eps))
    if pos_weight is not None:
        los_pos = los_pos * pos_weight

    loss = -(los_pos + los_neg)
    if gamma_pos > 0.0 or gamma_neg > 0.0:
        pt = xs_pos * targets_f + xs_neg * (1.0 - targets_f)
        gamma = gamma_pos * targets_f + gamma_neg * (1.0 - targets_f)
        one_minus_pt = (1.0 - pt).clamp_min(0.0)
        needs_eps_floor = (0.0 < gamma_pos < 1.0) or (0.0 < gamma_neg < 1.0)
        pow_base = torch.where(
            gamma > 0.0,
            one_minus_pt.clamp_min(eps) if needs_eps_floor else one_minus_pt,
            torch.ones_like(one_minus_pt),
        )
        one_sided_w = torch.where(
            gamma > 0.0,
            pow_base.pow(gamma),
            torch.ones_like(one_minus_pt),
        )
        loss = loss * one_sided_w
    return loss


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss (Ridnik et al., ICCV 2021) for large-scale multi-label classification.

    Focuses capacity on hard negatives without suppressing positive gradients,
    improving probability calibration and Micro F1 across highly imbalanced EC classes.
    """

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 2.0,
        clip: float = 0.05,
        pos_weight: torch.Tensor | None = None,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        self.clip = float(clip)
        self.eps = float(eps)
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.to(device=logits.device, dtype=torch.float32)
        pw = self.pos_weight
        if pw is not None and pw.device != logits.device:
            pw = pw.to(device=logits.device, dtype=torch.float32)
        loss = _asymmetric_loss_elements(
            logits_f,
            targets_f,
            gamma_pos=self.gamma_pos,
            gamma_neg=self.gamma_neg,
            clip=self.clip,
            pos_weight=pw,
            eps=self.eps,
        )
        return _masked_mean(loss, sample_mask=sample_mask, target_mask=target_mask)


class DistributionBalancedLoss(nn.Module):
    """Distribution-balanced loss for multi-label long-tailed classification."""

    def __init__(
        self,
        class_support: torch.Tensor,
        train_sample_count: int,
        *,
        focal_gamma: float = 2.0,
        rebalance_alpha: float = 0.1,
        rebalance_beta: float = 10.0,
        rebalance_gamma: float = 0.2,
        negative_scale: float = 2.0,
        init_bias_scale: float = 0.05,
    ):
        super().__init__()
        support = class_support.float().clamp_min(1.0)
        sample_count = max(int(train_sample_count), 1)
        self.focal_gamma = float(focal_gamma)
        self.rebalance_alpha = float(rebalance_alpha)
        self.rebalance_beta = float(rebalance_beta)
        self.rebalance_gamma = float(rebalance_gamma)
        self.negative_scale = float(negative_scale)
        if self.negative_scale <= 0:
            raise ValueError("DistributionBalancedLoss.negative_scale must be positive")
        inverse_frequency = support.reciprocal()
        prior = (support / float(sample_count)).clamp(1e-6, 1.0 - 1e-6)
        self.register_buffer("inverse_frequency", inverse_frequency)
        self.register_buffer("init_bias", torch.logit(prior) * float(init_bias_scale))

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.to(device=logits.device, dtype=torch.float32)

        inverse_frequency = self.inverse_frequency.to(device=logits.device, dtype=torch.float32)
        repeat_rate = (targets_f * inverse_frequency.view(1, -1)).sum(dim=1, keepdim=True).clamp_min(
            torch.finfo(torch.float32).tiny
        )
        positive_weight = inverse_frequency.view(1, -1) / repeat_rate
        weight = torch.sigmoid(self.rebalance_beta * (positive_weight - self.rebalance_alpha)) + self.rebalance_gamma

        shifted_logits = logits_f + self.init_bias.to(device=logits.device, dtype=torch.float32).view(1, -1)
        scaled_logits = shifted_logits * targets_f + shifted_logits * (1.0 - targets_f) * self.negative_scale
        weight = weight * targets_f + weight * (1.0 - targets_f) / self.negative_scale
        bce = F.binary_cross_entropy_with_logits(scaled_logits, targets_f, reduction="none")
        probabilities = torch.sigmoid(scaled_logits)
        pt = probabilities * targets_f + (1.0 - probabilities) * (1.0 - targets_f)
        loss = weight * ((1.0 - pt).clamp_min(0.0).pow(self.focal_gamma)) * bce
        return _masked_mean(loss, sample_mask=sample_mask, target_mask=target_mask)


def hierarchy_consistency_loss(
    outputs: dict[str, torch.Tensor],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    *,
    edge_buffers: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    probs = {key: torch.sigmoid(outputs[key].float()) for key in EC_LEVELS if key in outputs}
    losses = []
    for parent_level, child_level, key in HIERARCHY_EDGES:
        if parent_level not in probs or child_level not in probs:
            continue
        if edge_buffers is not None and key in edge_buffers:
            parent_idx, child_idx = edge_buffers[key]
            if parent_idx.numel() == 0:
                continue
            if parent_idx.device != probs[parent_level].device:
                parent_idx = parent_idx.to(probs[parent_level].device)
                child_idx = child_idx.to(probs[child_level].device)
        else:
            pairs = parent_child_maps.get(key, [])
            if not pairs:
                continue
            idx = torch.tensor(pairs, dtype=torch.long, device=probs[parent_level].device)
            parent_idx, child_idx = idx[:, 0], idx[:, 1]
        parent_probs = probs[parent_level].index_select(1, parent_idx)
        child_probs = probs[child_level].index_select(1, child_idx)
        losses.append(F.relu(child_probs - parent_probs).pow(2).mean())
    if not losses:
        device = next(iter(outputs.values())).device
        return torch.zeros((), device=device, dtype=torch.float32)
    return torch.stack(losses).mean()


def _build_sibling_table(
    pairs: list[tuple[int, int]],
    num_parents: int,
    num_children: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct static padded sibling lookup tables ``(child_idx, child_mask, sibling_count)``."""
    children_by_parent: dict[int, list[int]] = {}
    for parent, child in pairs:
        p_i, c_i = int(parent), int(child)
        if p_i < 0 or p_i >= num_parents or c_i < 0:
            continue
        if num_children is not None and c_i >= num_children:
            continue
        children_by_parent.setdefault(p_i, []).append(c_i)
    k_max = max((len(children) for children in children_by_parent.values()), default=0)
    width = max(k_max, 1)
    child_idx = torch.zeros((num_parents, width), dtype=torch.long)
    child_mask = torch.zeros((num_parents, width), dtype=torch.bool)
    sibling_count = torch.zeros((num_parents,), dtype=torch.long)
    for p_i, children in children_by_parent.items():
        unique_children = sorted(set(children))
        count = len(unique_children)
        if count == 0:
            continue
        child_idx[p_i, :count] = torch.tensor(unique_children, dtype=torch.long)
        child_mask[p_i, :count] = True
        sibling_count[p_i] = count
    return child_idx, child_mask, sibling_count


def conditional_hierarchy_loss(
    outputs: dict[str, torch.Tensor],
    batch,
    parent_child_maps: dict[str, list[tuple[int, int]]],
    *,
    gamma: float = 2.0,
    loss_type: str = "asymmetric",
    asl_gamma_pos: float = 0.0,
    asl_gamma_neg: float = 2.0,
    asl_clip: float = 0.05,
    ec_level_weights: dict[str, float] | None = None,
    use_level_weights: bool = False,
    parent_index_buffers: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    """Teacher-forcing parent-masked local conditional supervision over EC2-EC4."""
    conditional_logits = outputs.get("conditional_logits")
    if not conditional_logits:
        return torch.zeros((), device=outputs["ec1"].device, dtype=torch.float32)

    mode = str(loss_type).strip().lower()
    if mode not in {"asymmetric", "asl", "focal_bce", "focal"}:
        raise ValueError(
            f"Unsupported conditional_loss_type: {loss_type!r} (expected 'asymmetric' or 'focal_bce')"
        )

    losses: list[torch.Tensor] = []
    weights: list[float] = []
    for parent_level, child_level, key in HIERARCHY_EDGES:
        logits = conditional_logits.get(child_level)
        parent_target = getattr(batch, f"y_{parent_level}", None)
        child_target = getattr(batch, f"y_{child_level}", None)
        if logits is None or parent_target is None or child_target is None:
            continue
        logits_f = logits.float()
        device = logits_f.device
        parent_target_f = parent_target.view(logits_f.size(0), -1).to(device=device, dtype=torch.float32)
        child_target_f = child_target.view(logits_f.shape).to(device=device, dtype=torch.float32)
        parent_target_mask = getattr(batch, f"y_{parent_level}_mask", None)
        child_target_mask = getattr(batch, f"y_{child_level}_mask", None)

        if parent_index_buffers is not None and child_level in parent_index_buffers:
            safe_parent_idx, valid_mask = parent_index_buffers[child_level]
            if safe_parent_idx.device != device:
                safe_parent_idx = safe_parent_idx.to(device)
                valid_mask = valid_mask.to(device)
        else:
            pairs = parent_child_maps.get(key, [])
            parent_index = torch.full((logits_f.size(1),), -1, dtype=torch.long)
            if pairs:
                pair_tensor = torch.tensor(pairs, dtype=torch.long)
                valid_pairs = (pair_tensor[:, 1] >= 0) & (pair_tensor[:, 1] < logits_f.size(1))
                parent_index[pair_tensor[valid_pairs, 1]] = pair_tensor[valid_pairs, 0]
            valid_mask = (parent_index >= 0).to(device=device)
            safe_parent_idx = parent_index.clamp_min(0).to(device=device)

        parent_pos = parent_target_f.index_select(1, safe_parent_idx) > 0
        child_known = child_target_f.sum(dim=1, keepdim=True) > 0
        valid_entries = parent_pos & child_known & valid_mask.unsqueeze(0)
        if parent_target_mask is not None:
            pmask = parent_target_mask.view(parent_target_f.shape).to(device=device, dtype=torch.bool)
            valid_entries = valid_entries & pmask.index_select(1, safe_parent_idx)
        if child_target_mask is not None:
            cmask = child_target_mask.view(child_target_f.shape).to(device=device, dtype=torch.bool)
            valid_entries = valid_entries & cmask

        if mode in {"asymmetric", "asl"}:
            elem_loss = _asymmetric_loss_elements(
                logits_f,
                child_target_f,
                gamma_pos=asl_gamma_pos,
                gamma_neg=asl_gamma_neg,
                clip=asl_clip,
            )
        else:
            bce = F.binary_cross_entropy_with_logits(logits_f, child_target_f, reduction="none")
            if gamma > 0.0:
                probabilities = torch.sigmoid(logits_f)
                pt = probabilities * child_target_f + (1.0 - probabilities) * (1.0 - child_target_f)
                elem_loss = ((1.0 - pt).clamp_min(0.0).pow(float(gamma))) * bce
            else:
                elem_loss = bce

        valid_f = valid_entries.to(dtype=torch.float32)
        losses.append((elem_loss * valid_f).sum() / valid_f.sum().clamp_min(1.0))
        weights.append(float(ec_level_weights.get(child_level, 1.0)) if (use_level_weights and ec_level_weights) else 1.0)

    if not losses:
        return torch.zeros((), device=outputs["ec1"].device, dtype=torch.float32)
    if use_level_weights and ec_level_weights:
        weight_sum = sum(weights)
        if weight_sum > 0.0:
            weighted_total = sum(w * loss for w, loss in zip(weights, losses))
            return weighted_total / weight_sum
    return torch.stack(losses).mean()


def within_parent_sibling_loss(
    outputs: dict[str, torch.Tensor],
    batch,
    parent_child_maps: dict[str, list[tuple[int, int]]],
    *,
    ec_level_weights: dict[str, float] | None = None,
    use_level_weights: bool = False,
    sibling_buffers: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    margin: float = 0.0,
) -> torch.Tensor:
    """Zero-sync vectorized within-parent multi-label sibling competition loss (ZLPR).

    For each active positive parent ``p`` (with ``sibling_count[p] > 1`` and at least
    one positive child under ``p`` in sample ``b``), computes Su Jianlin's ZLPR loss:

      ``L_pos(b, p) = log(1 + sum_{c in P_{b,p}} exp(-z_cond[b, c]))``
      ``L_neg(b, p) = log(1 + sum_{c in N_{b,p}} exp(+z_cond[b, c]))``

    Uses a static padded ``[C_parent, K_max]`` lookup table (zero loops, zero
    ``.nonzero()``, zero GPU-CPU syncs) and max-shifted 0-anchored log-sum-exp
    without any ``±inf`` tensor entries, preventing ``0 * inf = NaN`` gradients
    even when all masks are empty or logits reach extreme magnitudes.
    """
    conditional_logits = outputs.get("conditional_logits")
    if not conditional_logits:
        return torch.zeros((), device=outputs["ec1"].device, dtype=torch.float32)

    losses: list[torch.Tensor] = []
    weights: list[float] = []
    for parent_level, child_level, key in HIERARCHY_EDGES:
        logits = conditional_logits.get(child_level)
        parent_target = getattr(batch, f"y_{parent_level}", None)
        child_target = getattr(batch, f"y_{child_level}", None)
        if logits is None or parent_target is None or child_target is None:
            continue

        logits_f = logits.float()
        device = logits_f.device
        batch_size, num_children = logits_f.shape
        parent_target_f = parent_target.view(batch_size, -1).to(device=device, dtype=torch.float32)
        num_parents = parent_target_f.size(1)
        child_target_f = child_target.view(batch_size, num_children).to(device=device, dtype=torch.float32)
        parent_target_mask = getattr(batch, f"y_{parent_level}_mask", None)
        child_target_mask = getattr(batch, f"y_{child_level}_mask", None)

        if (
            sibling_buffers is not None
            and child_level in sibling_buffers
            and sibling_buffers[child_level][0].size(0) == num_parents
        ):
            sib_idx, sib_mask, sib_count = sibling_buffers[child_level]
            if sib_idx.device != device:
                sib_idx = sib_idx.to(device)
                sib_mask = sib_mask.to(device)
                sib_count = sib_count.to(device)
        else:
            sib_idx, sib_mask, sib_count = _build_sibling_table(
                parent_child_maps.get(key, []),
                num_parents=num_parents,
                num_children=num_children,
            )
            sib_idx = sib_idx.to(device)
            sib_mask = sib_mask.to(device)
            sib_count = sib_count.to(device)

        # Static gather: [B, C_parent, K_max], strictly zero dynamic shapes or CPU syncs
        sib_logits = logits_f[:, sib_idx]
        sib_targets = child_target_f[:, sib_idx]
        valid_sib = sib_mask.unsqueeze(0)  # [1, C_parent, K_max]
        if child_target_mask is not None:
            cmask = child_target_mask.view(batch_size, num_children).to(device=device, dtype=torch.bool)
            valid_sib = valid_sib & cmask[:, sib_idx]

        pos_mask = valid_sib & (sib_targets > 0.5)
        neg_mask = valid_sib & (sib_targets <= 0.5)

        child_known = child_target_f.sum(dim=1, keepdim=True) > 0  # [B, 1]
        parent_pos = parent_target_f > 0.5  # [B, C_parent]
        if parent_target_mask is not None:
            pmask = parent_target_mask.view(batch_size, num_parents).to(device=device, dtype=torch.bool)
            parent_pos = parent_pos & pmask

        pos_children_count = pos_mask.sum(dim=-1)  # [B, C_parent]
        non_degenerate_parent = (sib_count > 1).unsqueeze(0)  # [1, C_parent]
        active_parent = parent_pos & child_known & (pos_children_count > 0) & non_degenerate_parent

        # Zero-inf max-shifted ZLPR: replace masked slots with finite 0.0 before exp
        # and detach the shift constant m >= 0 (exact derivative since dL/dm == 0).
        zero = torch.zeros_like(sib_logits)
        neg_large = torch.full_like(sib_logits, -1e9)
        logit_margin = float(margin)

        pos_scores = torch.where(pos_mask, -(sib_logits - logit_margin), zero)
        pos_for_max = torch.where(pos_mask, pos_scores, neg_large)
        m_pos = pos_for_max.detach().max(dim=-1, keepdim=True).values.clamp_min(0.0)
        pos_exp_sum = torch.exp(-m_pos) + (
            torch.exp(pos_scores - m_pos) * pos_mask.to(dtype=torch.float32)
        ).sum(dim=-1, keepdim=True)
        loss_pos = (m_pos + torch.log(pos_exp_sum)).squeeze(-1)

        neg_scores = torch.where(neg_mask, sib_logits, zero)
        neg_for_max = torch.where(neg_mask, neg_scores, neg_large)
        m_neg = neg_for_max.detach().max(dim=-1, keepdim=True).values.clamp_min(0.0)
        neg_exp_sum = torch.exp(-m_neg) + (
            torch.exp(neg_scores - m_neg) * neg_mask.to(dtype=torch.float32)
        ).sum(dim=-1, keepdim=True)
        loss_neg = (m_neg + torch.log(neg_exp_sum)).squeeze(-1)

        group_loss = loss_pos + loss_neg
        active_f = active_parent.to(dtype=torch.float32)
        losses.append((group_loss * active_f).sum() / active_f.sum().clamp_min(1.0))
        weights.append(float(ec_level_weights.get(child_level, 1.0)) if (use_level_weights and ec_level_weights) else 1.0)

    if not losses:
        return torch.zeros((), device=outputs["ec1"].device, dtype=torch.float32)
    if use_level_weights and ec_level_weights:
        weight_sum = sum(weights)
        if weight_sum > 0.0:
            weighted_total = sum(w * loss for w, loss in zip(weights, losses))
            return weighted_total / weight_sum
    return torch.stack(losses).mean()


def hierarchical_supcon_loss(
    outputs: dict[str, object],
    batch,
    *,
    temperature: float = 0.1,
    ec3_weight: float = 0.4,
    ec4_weight: float = 1.0,
) -> torch.Tensor:
    """In-batch Hierarchical Supervised Contrastive Loss over EC3/EC4 protein embeddings.

    Pulls proteins sharing fine-grained EC4 (weight=ec4_weight) or EC3 sub-subclass
    (weight=ec3_weight) closer on the unit hypersphere regardless of sequence homology,
    and pushes unrelated enzymes apart. Always includes a zero-gradient tether ``0.0 * z.sum()``
    so ``contrastive_proj`` remains DDP ``find_unused_parameters=False`` safe even on
    batches with zero positive pairs.
    """
    z = outputs.get("contrastive_embed")
    if not torch.is_tensor(z) or z.dim() != 2:
        ref = outputs["ec1"]
        return torch.zeros((), device=ref.device, dtype=torch.float32)
    z_f = F.normalize(z.float(), p=2, dim=-1, eps=1e-6)
    batch_size = int(z_f.size(0))
    device = z_f.device
    ddp_tether = 0.0 * z_f.sum()
    if batch_size < 2:
        return ddp_tether

    temp = max(float(temperature), 1e-4)
    sim = torch.matmul(z_f, z_f.transpose(0, 1)) / temp
    eye = torch.eye(batch_size, dtype=torch.bool, device=device)

    pos_affinity = torch.zeros((batch_size, batch_size), device=device, dtype=torch.float32)
    y_ec4 = getattr(batch, "y_ec4", None)
    if y_ec4 is not None and float(ec4_weight) > 0.0:
        y4 = (y_ec4.view(batch_size, -1).to(device=device) > 0).to(dtype=torch.float32)
        m4 = (torch.matmul(y4, y4.transpose(0, 1)) > 0.5).to(dtype=torch.float32)
        pos_affinity = torch.maximum(pos_affinity, float(ec4_weight) * m4)
    y_ec3 = getattr(batch, "y_ec3", None)
    if y_ec3 is not None and float(ec3_weight) > 0.0:
        y3 = (y_ec3.view(batch_size, -1).to(device=device) > 0).to(dtype=torch.float32)
        m3 = (torch.matmul(y3, y3.transpose(0, 1)) > 0.5).to(dtype=torch.float32)
        pos_affinity = torch.maximum(pos_affinity, float(ec3_weight) * m3)

    pos_affinity = pos_affinity.masked_fill(eye, 0.0)
    pos_weight_sum = pos_affinity.sum(dim=1)
    valid_anchor = pos_weight_sum > 0.0

    # Numerically stable log-softmax over non-self pairs
    sim_no_self = sim.masked_fill(eye, -1e9)
    log_denom = torch.logsumexp(sim_no_self, dim=1, keepdim=True)
    log_prob = sim - log_denom
    per_anchor_loss = -(pos_affinity * log_prob).sum(dim=1) / pos_weight_sum.clamp_min(1e-6)
    valid_f = valid_anchor.to(dtype=torch.float32)
    loss = (per_anchor_loss * valid_f).sum() / valid_f.sum().clamp_min(1.0)
    return loss + ddp_tether


def attention_entropy_loss(
    outputs: dict[str, object],
    batch,
) -> torch.Tensor:
    """Normalized per-graph attention entropy regularizer in [0, 1].

    Gently discourages multi-head residue pooling from collapsing onto a single noisy
    residue while remaining scale-invariant across protein lengths.
    """
    attn = outputs.get("attention")
    if not torch.is_tensor(attn) or attn.numel() == 0:
        ref = outputs["ec1"]
        return torch.zeros((), device=ref.device, dtype=torch.float32)

    p = attn.float()
    if p.dim() == 1:
        p = p.unsqueeze(1)
    device = p.device
    num_nodes, num_heads = p.shape
    neg_p_log_p = -(p * torch.log(p.clamp_min(1e-8)))

    graph_batch = getattr(batch, "batch", None)
    if graph_batch is None:
        graph_batch = torch.zeros((num_nodes,), device=device, dtype=torch.long)
        num_graphs = 1
    else:
        if graph_batch.device != device or graph_batch.dtype != torch.long:
            graph_batch = graph_batch.to(device=device, dtype=torch.long)
        raw_ng = getattr(batch, "num_graphs", None)
        num_graphs = int(raw_ng) if raw_ng is not None else (int(graph_batch.max().item()) + 1)

    ent = torch.zeros((num_graphs, num_heads), device=device, dtype=torch.float32)
    ent.index_add_(0, graph_batch, neg_p_log_p)
    counts = torch.zeros((num_graphs, 1), device=device, dtype=torch.float32)
    counts.index_add_(0, graph_batch, torch.ones((num_nodes, 1), device=device, dtype=torch.float32))

    max_ent = torch.log(counts.clamp_min(2.0))
    valid_graphs = (counts > 1.5).to(dtype=torch.float32)
    norm_ent = (ent / max_ent).clamp(0.0, 1.0)
    penalty = (1.0 - norm_ent) * valid_graphs
    return penalty.sum() / (valid_graphs.sum().clamp_min(1.0) * float(max(num_heads, 1)))


def single_label_auxiliary_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    class_weight: torch.Tensor | None = None,
    target_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    logits_f = logits.float()
    if targets.dim() == 1:
        targets = targets.view(logits_f.shape)
    targets_f = targets.to(device=logits_f.device, dtype=torch.float32)
    eligible = (targets_f.sum(dim=1) == 1.0)
    true_index = targets_f.argmax(dim=1)

    selected_logits = logits_f
    if target_mask is not None:
        mask = target_mask.view(logits_f.shape).to(device=logits_f.device, dtype=torch.bool).clone()
        mask.scatter_(1, true_index.unsqueeze(1), True)
        selected_logits = selected_logits.masked_fill(~mask, -1e9)

    weight = None
    if class_weight is not None:
        weight = class_weight.to(device=logits_f.device, dtype=torch.float32)

    per_sample = F.cross_entropy(selected_logits, true_index, weight=weight, reduction="none")
    eligible_f = eligible.to(dtype=torch.float32)
    if weight is not None:
        denom = (weight.index_select(0, true_index) * eligible_f).sum().clamp_min(1.0)
    else:
        denom = eligible_f.sum().clamp_min(1.0)
    return (per_sample * eligible_f).sum() / denom


class HierarchicalECLoss(nn.Module):
    def __init__(
        self,
        ec_level_weights: dict[str, float] | None = None,
        focal_gamma: float = 2.0,
        pos_weights: dict[str, torch.Tensor] | None = None,
        hierarchy_weight: float = 0.0,
        parent_child_maps: dict[str, list[tuple[int, int]]] | None = None,
        ignore_empty_label_levels: Iterable[str] | None = None,
        single_label_auxiliary_weight: float = 0.0,
        single_label_auxiliary_levels: Iterable[str] | None = None,
        single_label_auxiliary_class_weight: bool = True,
        conditional_hierarchy_weight: float = 0.0,
        conditional_loss_type: str = "asymmetric",
        conditional_use_level_weights: bool = False,
        within_parent_sibling_weight: float = 0.0,
        within_parent_sibling_margin: float = 0.0,
        attention_entropy_weight: float = 0.0,
        contrastive_weight: float = 0.0,
        contrastive_temperature: float = 0.1,
        contrastive_ec3_weight: float = 0.4,
        contrastive_ec4_weight: float = 1.0,
        primary_loss: str = "focal_bce",
        class_supports: dict[str, torch.Tensor] | None = None,
        train_sample_count: int = 0,
        db_rebalance_alpha: float = 0.1,
        db_rebalance_beta: float = 10.0,
        db_rebalance_gamma: float = 0.2,
        db_negative_scale: float = 2.0,
        db_init_bias_scale: float = 0.05,
        asl_gamma_pos: float = 0.0,
        asl_gamma_neg: float = 2.0,
        asl_clip: float = 0.05,
        num_classes: dict[str, int] | None = None,
    ):
        super().__init__()
        self.level_weights = ec_level_weights or {"ec1": 1.0, "ec2": 1.0, "ec3": 1.0, "ec4": 1.0}
        self.primary_loss = str(primary_loss).strip().lower()
        if self.primary_loss not in {"focal_bce", "focal", "asymmetric", "asl", "distribution_balanced", "db"}:
            raise ValueError(f"Unsupported loss.primary_loss: {primary_loss!r}")
        self.conditional_loss_type = str(conditional_loss_type).strip().lower()
        if self.conditional_loss_type not in {"asymmetric", "asl", "focal_bce", "focal"}:
            raise ValueError(
                f"Unsupported loss.conditional_loss_type: {conditional_loss_type!r} "
                "(expected 'asymmetric' or 'focal_bce')"
            )
        self.conditional_use_level_weights = bool(conditional_use_level_weights)
        self.within_parent_sibling_weight = float(within_parent_sibling_weight)
        self.within_parent_sibling_margin = float(within_parent_sibling_margin)
        self.attention_entropy_weight = float(attention_entropy_weight)
        self.contrastive_weight = float(contrastive_weight)
        self.contrastive_temperature = float(contrastive_temperature)
        self.contrastive_ec3_weight = float(contrastive_ec3_weight)
        self.contrastive_ec4_weight = float(contrastive_ec4_weight)
        self.asl_gamma_pos = float(asl_gamma_pos)
        self.asl_gamma_neg = float(asl_gamma_neg)
        self.asl_clip = float(asl_clip)

        self.focal = FocalBCELoss(gamma=focal_gamma)
        self.asl = AsymmetricLoss(
            gamma_pos=asl_gamma_pos,
            gamma_neg=asl_gamma_neg,
            clip=asl_clip,
        )
        self.level_focal = nn.ModuleDict()
        self.level_asl = nn.ModuleDict()
        for level, pos_weight in (pos_weights or {}).items():
            self.level_focal[level] = FocalBCELoss(gamma=focal_gamma, pos_weight=pos_weight)
            self.level_asl[level] = AsymmetricLoss(
                gamma_pos=asl_gamma_pos,
                gamma_neg=asl_gamma_neg,
                clip=asl_clip,
                pos_weight=pos_weight,
            )
            if single_label_auxiliary_class_weight:
                self.register_buffer(f"{level}_single_label_weight", pos_weight.float())
        self.level_db = nn.ModuleDict()
        if self.primary_loss in {"distribution_balanced", "db"}:
            if not class_supports or train_sample_count <= 0:
                raise ValueError("Distribution-balanced loss requires class_supports and train_sample_count")
            for level, support in class_supports.items():
                self.level_db[level] = DistributionBalancedLoss(
                    torch.as_tensor(support, dtype=torch.float32),
                    train_sample_count,
                    focal_gamma=focal_gamma,
                    rebalance_alpha=db_rebalance_alpha,
                    rebalance_beta=db_rebalance_beta,
                    rebalance_gamma=db_rebalance_gamma,
                    negative_scale=db_negative_scale,
                    init_bias_scale=db_init_bias_scale,
                )

        self.hierarchy_weight = float(hierarchy_weight)
        self.parent_child_maps = parent_child_maps or {}
        self.ignore_empty_label_levels = {str(level) for level in (ignore_empty_label_levels or [])}
        self.single_label_auxiliary_weight = float(single_label_auxiliary_weight)
        self.single_label_auxiliary_levels = {str(level) for level in (single_label_auxiliary_levels or [])}
        self.conditional_hierarchy_weight = float(conditional_hierarchy_weight)

        # Pre-register static parent-child index tensors as GPU-resident buffers once at init,
        # eliminating thousands of per-batch CUDA kernel launches.
        inferred_classes = dict(num_classes or {})
        if not inferred_classes and class_supports:
            inferred_classes = {level: int(len(support)) for level, support in class_supports.items()}
        for parent_level, child_level, key in HIERARCHY_EDGES:
            pairs = self.parent_child_maps.get(key, [])
            if pairs:
                pair_tensor = torch.tensor(pairs, dtype=torch.long)
                p_idx = pair_tensor[:, 0].contiguous()
                c_idx = pair_tensor[:, 1].contiguous()
            else:
                p_idx = torch.empty((0,), dtype=torch.long)
                c_idx = torch.empty((0,), dtype=torch.long)
            self.register_buffer(f"hier_{key}_parents", p_idx)
            self.register_buffer(f"hier_{key}_children", c_idx)

            n_child = inferred_classes.get(child_level)
            if n_child is None and c_idx.numel() > 0:
                n_child = int(c_idx.max().item()) + 1
            if n_child is not None and n_child > 0:
                parent_index = torch.full((int(n_child),), -1, dtype=torch.long)
                if c_idx.numel() > 0:
                    valid_pairs = (c_idx >= 0) & (c_idx < int(n_child))
                    parent_index[c_idx[valid_pairs]] = p_idx[valid_pairs]
                self.register_buffer(f"cond_{child_level}_safe_parent", parent_index.clamp_min(0))
                self.register_buffer(f"cond_{child_level}_valid_mask", parent_index >= 0)

            n_parent = inferred_classes.get(parent_level)
            if n_parent is None and p_idx.numel() > 0:
                n_parent = int(p_idx.max().item()) + 1
            if n_parent is not None and n_parent > 0:
                sib_idx, sib_mask, sib_count = _build_sibling_table(
                    pairs,
                    num_parents=int(n_parent),
                    num_children=None if n_child is None else int(n_child),
                )
                self.register_buffer(f"sib_{child_level}_child_idx", sib_idx)
                self.register_buffer(f"sib_{child_level}_child_mask", sib_mask)
                self.register_buffer(f"sib_{child_level}_count", sib_count)

    def _edge_buffers(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        buffers: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for _, _, key in HIERARCHY_EDGES:
            p_buf = getattr(self, f"hier_{key}_parents", None)
            c_buf = getattr(self, f"hier_{key}_children", None)
            if p_buf is not None and c_buf is not None:
                buffers[key] = (p_buf, c_buf)
        return buffers

    def _parent_index_buffers(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        buffers: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for _, child_level, _ in HIERARCHY_EDGES:
            safe_p = getattr(self, f"cond_{child_level}_safe_parent", None)
            valid_m = getattr(self, f"cond_{child_level}_valid_mask", None)
            if safe_p is not None and valid_m is not None:
                buffers[child_level] = (safe_p, valid_m)
        return buffers

    def _sibling_buffers(self) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        buffers: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for _, child_level, _ in HIERARCHY_EDGES:
            sib_idx = getattr(self, f"sib_{child_level}_child_idx", None)
            sib_mask = getattr(self, f"sib_{child_level}_child_mask", None)
            sib_count = getattr(self, f"sib_{child_level}_count", None)
            if sib_idx is not None and sib_mask is not None and sib_count is not None:
                buffers[child_level] = (sib_idx, sib_mask, sib_count)
        return buffers

    def forward(self, outputs: dict[str, torch.Tensor], batch) -> torch.Tensor:
        total = torch.zeros((), device=outputs["ec1"].device, dtype=torch.float32)
        for level in EC_LEVELS:
            target = getattr(batch, f"y_{level}", None)
            if target is None:
                continue
            logits = outputs[level]
            if target.dim() == 1:
                target = target.view(logits.shape)
            target_mask = getattr(batch, f"y_{level}_mask", None)
            if target_mask is not None:
                target_mask = target_mask.view(logits.shape)
            sample_mask = target.sum(dim=1) > 0 if level in self.ignore_empty_label_levels else None
            if self.primary_loss in {"distribution_balanced", "db"}:
                primary = self.level_db[level]
            elif self.primary_loss in {"asymmetric", "asl"}:
                primary = self.level_asl[level] if level in self.level_asl else self.asl
            else:
                primary = self.level_focal[level] if level in self.level_focal else self.focal
            total = total + float(self.level_weights.get(level, 1.0)) * primary(
                logits,
                target,
                sample_mask=sample_mask,
                target_mask=target_mask,
            )
            if self.single_label_auxiliary_weight > 0 and level in self.single_label_auxiliary_levels:
                class_weight = getattr(self, f"{level}_single_label_weight", None)
                total = total + self.single_label_auxiliary_weight * single_label_auxiliary_loss(
                    logits,
                    target,
                    class_weight=class_weight,
                    target_mask=target_mask,
                )
        if self.hierarchy_weight > 0:
            total = total + self.hierarchy_weight * hierarchy_consistency_loss(
                outputs,
                self.parent_child_maps,
                edge_buffers=self._edge_buffers(),
            )
        if self.conditional_hierarchy_weight > 0:
            total = total + self.conditional_hierarchy_weight * conditional_hierarchy_loss(
                outputs,
                batch,
                self.parent_child_maps,
                gamma=self.focal.gamma,
                loss_type=self.conditional_loss_type,
                asl_gamma_pos=self.asl_gamma_pos,
                asl_gamma_neg=self.asl_gamma_neg,
                asl_clip=self.asl_clip,
                ec_level_weights=self.level_weights,
                use_level_weights=self.conditional_use_level_weights,
                parent_index_buffers=self._parent_index_buffers(),
            )
        if self.within_parent_sibling_weight > 0:
            total = total + self.within_parent_sibling_weight * within_parent_sibling_loss(
                outputs,
                batch,
                self.parent_child_maps,
                ec_level_weights=self.level_weights,
                use_level_weights=self.conditional_use_level_weights,
                sibling_buffers=self._sibling_buffers(),
                margin=self.within_parent_sibling_margin,
            )
        if self.attention_entropy_weight > 0:
            total = total + self.attention_entropy_weight * attention_entropy_loss(outputs, batch)
        if self.contrastive_weight > 0:
            total = total + self.contrastive_weight * hierarchical_supcon_loss(
                outputs,
                batch,
                temperature=self.contrastive_temperature,
                ec3_weight=self.contrastive_ec3_weight,
                ec4_weight=self.contrastive_ec4_weight,
            )
        return total
