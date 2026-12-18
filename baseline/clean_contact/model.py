from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureStandardizer:
    """Zero-leakage feature normalization fitted strictly on the training split.

    Modes:
      - ``"none"``: identity transform (canonical CLEAN-Contact for ESM-2 + ResNet-50).
      - ``"train_zscore"``: per-channel z-score fitted strictly on training split
        (essential for ESM-3 + ResNet-50 because ESM-3 contains transformer outlier
        channels at magnitude ~1e4 while ResNet-50 features are O(0.1)).
      - ``"modality_l2"``: per-sample L2 normalization applied independently to sequence
        and structure vectors (zero cross-sample statistics).
    """

    def __init__(
        self,
        mode: str = "none",
        *,
        seq_dim: int = 1280,
        struct_dim: int = 2048,
        eps: float = 1e-5,
    ) -> None:
        mode_norm = str(mode or "none").strip().lower()
        if mode_norm not in {"none", "train_zscore", "modality_l2"}:
            raise ValueError(f"Unsupported feature_norm mode: {mode!r}")
        self.mode = mode_norm
        self.seq_dim = int(seq_dim)
        self.struct_dim = int(struct_dim)
        self.eps = float(eps)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> "FeatureStandardizer":
        x_f = np.asarray(x_train, dtype=np.float32)
        expected_dim = self.seq_dim + self.struct_dim
        if x_f.ndim != 2 or x_f.shape[1] != expected_dim:
            raise ValueError(f"Expected x_train shape [N, {expected_dim}], got {x_f.shape}")
        if self.mode == "train_zscore":
            mean = x_f.mean(axis=0, dtype=np.float64)
            std = x_f.std(axis=0, dtype=np.float64)
            std = np.where(std < self.eps, 1.0, std)
            self.mean = mean.astype(np.float32)
            self.std = std.astype(np.float32)
        else:
            self.mean = None
            self.std = None
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x_f = np.asarray(x, dtype=np.float32)
        if x_f.shape[0] == 0:
            return x_f.copy()
        if self.mode == "none":
            return np.ascontiguousarray(x_f, dtype=np.float32)
        if self.mode == "train_zscore":
            if self.mean is None or self.std is None:
                raise RuntimeError("FeatureStandardizer(mode='train_zscore') must be fitted on train split first.")
            return np.ascontiguousarray((x_f - self.mean[None, :]) / self.std[None, :], dtype=np.float32)
        if self.mode == "modality_l2":
            seq = x_f[:, : self.seq_dim]
            con = x_f[:, self.seq_dim :]
            seq_n = seq / np.maximum(np.linalg.norm(seq, axis=1, keepdims=True), self.eps)
            con_n = con / np.maximum(np.linalg.norm(con, axis=1, keepdims=True), self.eps)
            return np.ascontiguousarray(np.concatenate([seq_n, con_n], axis=1), dtype=np.float32)
        raise ValueError(f"Unsupported mode: {self.mode}")

    def state_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "seq_dim": self.seq_dim,
            "struct_dim": self.struct_dim,
            "eps": self.eps,
            "mean": None if self.mean is None else torch.from_numpy(self.mean.copy()),
            "std": None if self.std is None else torch.from_numpy(self.std.copy()),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "FeatureStandardizer":
        obj = cls(
            mode=str(state.get("mode", "none")),
            seq_dim=int(state["seq_dim"]),
            struct_dim=int(state["struct_dim"]),
            eps=float(state.get("eps", 1e-5)),
        )
        mean = state.get("mean")
        std = state.get("std")
        if mean is not None and std is not None:
            obj.mean = torch.as_tensor(mean, dtype=torch.float32).cpu().numpy()
            obj.std = torch.as_tensor(std, dtype=torch.float32).cpu().numpy()
        return obj


class LayerNormNet1(nn.Module):
    """Exact upstream CLEAN-Contact main-text addition fusion network (Yang et al., Commun. Biol. 2024).

    Architecture:
      h1 = ReLU(Dropout(LayerNorm(fc1_1(struct) + fc1_2(seq))))
      h2 = ReLU(Dropout(LayerNorm(fc2(h1))))
      z  = fc3(h2)
    """

    def __init__(
        self,
        seq_dim: int,
        struct_dim: int = 2048,
        hidden_dim: int = 512,
        out_dim: int = 256,
        drop_out: float = 0.1,
        input_layernorm: bool = False,
    ) -> None:
        super().__init__()
        self.seq_dim = int(seq_dim)
        self.struct_dim = int(struct_dim)
        self.hidden_dim1 = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.drop_out = float(drop_out)
        self.input_layernorm = bool(input_layernorm)

        self.seq_in_norm = nn.LayerNorm(self.seq_dim) if self.input_layernorm else nn.Identity()
        self.struct_in_norm = nn.LayerNorm(self.struct_dim) if self.input_layernorm else nn.Identity()

        self.fc1_1 = nn.Linear(self.struct_dim, self.hidden_dim1)
        self.fc1_2 = nn.Linear(self.seq_dim, self.hidden_dim1)
        self.ln1 = nn.LayerNorm(self.hidden_dim1)
        self.fc2 = nn.Linear(self.hidden_dim1, self.hidden_dim1)
        self.ln2 = nn.LayerNorm(self.hidden_dim1)
        self.fc3 = nn.Linear(self.hidden_dim1, self.out_dim)
        self.dropout = nn.Dropout(p=self.drop_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        esm_x = self.seq_in_norm(x[:, : self.seq_dim])
        con_x = self.struct_in_norm(x[:, self.seq_dim :])
        h = self.dropout(self.ln1(self.fc1_1(con_x) + self.fc1_2(esm_x)))
        h = torch.relu(h)
        h = self.dropout(self.ln2(self.fc2(h)))
        h = torch.relu(h)
        return self.fc3(h)


class LayerNormNetConcat(nn.Module):
    """Upstream CLEAN-Contact concatenation fusion variant."""

    def __init__(
        self,
        seq_dim: int,
        struct_dim: int = 2048,
        hidden_dim: int = 512,
        out_dim: int = 256,
        drop_out: float = 0.1,
        input_layernorm: bool = False,
    ) -> None:
        super().__init__()
        self.seq_dim = int(seq_dim)
        self.struct_dim = int(struct_dim)
        self.hidden_dim1 = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.drop_out = float(drop_out)
        self.input_layernorm = bool(input_layernorm)

        self.seq_in_norm = nn.LayerNorm(self.seq_dim) if self.input_layernorm else nn.Identity()
        self.struct_in_norm = nn.LayerNorm(self.struct_dim) if self.input_layernorm else nn.Identity()

        self.fc1 = nn.Linear(self.seq_dim + self.struct_dim, self.hidden_dim1)
        self.ln1 = nn.LayerNorm(self.hidden_dim1)
        self.fc2 = nn.Linear(self.hidden_dim1, self.hidden_dim1)
        self.ln2 = nn.LayerNorm(self.hidden_dim1)
        self.fc3 = nn.Linear(self.hidden_dim1, self.out_dim)
        self.dropout = nn.Dropout(p=self.drop_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        esm_x = self.seq_in_norm(x[:, : self.seq_dim])
        con_x = self.struct_in_norm(x[:, self.seq_dim :])
        h = torch.cat([esm_x, con_x], dim=-1)
        h = self.dropout(self.ln1(self.fc1(h)))
        h = torch.relu(h)
        h = self.dropout(self.ln2(self.fc2(h)))
        h = torch.relu(h)
        return self.fc3(h)


def build_clean_contact_model(model_cfg: dict[str, Any], *, seq_dim: int, struct_dim: int = 2048) -> nn.Module:
    fusion_mode = str(model_cfg.get("fusion_mode", "addition")).strip().lower()
    hidden_dim = int(model_cfg.get("hidden_dim", 512))
    out_dim = int(model_cfg.get("out_dim", 256))
    dropout = float(model_cfg.get("dropout", 0.1))
    input_layernorm = bool(model_cfg.get("input_layernorm", False))
    if fusion_mode in {"addition", "add", "layernormnet1"}:
        return LayerNormNet1(
            seq_dim=seq_dim,
            struct_dim=struct_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            drop_out=dropout,
            input_layernorm=input_layernorm,
        )
    if fusion_mode in {"concat", "concatenation", "layernormnet_concat"}:
        return LayerNormNetConcat(
            seq_dim=seq_dim,
            struct_dim=struct_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            drop_out=dropout,
            input_layernorm=input_layernorm,
        )
    raise ValueError(f"Unsupported model.fusion_mode: {fusion_mode!r}")


@torch.no_grad()
def project_features(
    model: nn.Module,
    x_gpu: torch.Tensor,
    *,
    out_dim: int,
    batch_size: int = 8192,
) -> torch.Tensor:
    was_training = model.training
    model.eval()
    n = x_gpu.shape[0]
    out = torch.empty((n, out_dim), dtype=torch.float32, device=x_gpu.device)
    for start in range(0, n, batch_size):
        out[start : start + batch_size] = model(x_gpu[start : start + batch_size]).float()
    if was_training:
        model.train()
    return out


@torch.no_grad()
def compute_ec_centers(
    projected: torch.Tensor,
    ec_member_tensors: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Compute EC4 cluster centroids strictly from training-set members."""
    centers = torch.empty(
        (len(ec_member_tensors), projected.shape[1]),
        dtype=torch.float32,
        device=projected.device,
    )
    for idx, members in enumerate(ec_member_tensors):
        centers[idx] = projected.index_select(0, members).mean(dim=0)
    return centers


@torch.no_grad()
def compute_hard_negatives(
    centers: torch.Tensor,
    *,
    top_k: int = 30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mine top-K nearest EC4 cluster centroids with inverse-distance sampling weights."""
    dmat = torch.cdist(centers.float(), centers.float())
    n_classes = dmat.shape[0]
    dmat.fill_diagonal_(1e9)
    k = min(int(top_k), max(1, n_classes - 1))
    vals, idx = torch.topk(dmat, k=k, dim=1, largest=False)
    weights = 1.0 / vals.clamp_min(1e-4)
    probs = weights / weights.sum(dim=1, keepdim=True)
    return idx, probs


@torch.no_grad()
def compute_distances_np(
    query_proj: torch.Tensor,
    centers: torch.Tensor,
    *,
    batch_size: int = 2048,
) -> np.ndarray:
    n = query_proj.shape[0]
    c = centers.shape[0]
    out = np.empty((n, c), dtype=np.float32)
    centers_f = centers.to(device=query_proj.device, dtype=torch.float32)
    for start in range(0, n, batch_size):
        d = torch.cdist(query_proj[start : start + batch_size].float(), centers_f)
        if not torch.isfinite(d).all():
            raise FloatingPointError(f"Non-finite Euclidean distance in query rows {start}:{start + batch_size}")
        out[start : start + batch_size] = d.cpu().numpy()
    return out


@torch.no_grad()
def sample_clean_triplets(
    local_ecs_rep: torch.Tensor,
    member_counts: torch.Tensor,
    member_offsets: torch.Tensor,
    member_flat: torch.Tensor,
    hard_neg_idx: torch.Tensor,
    hard_neg_probs: torch.Tensor,
    *,
    protein_has_ec: torch.Tensor | None = None,
    max_neg_retries: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU triplet sampling with bidirectional multi-EC false-negative exclusion.

    For multi-functional enzymes carrying multiple EC4 numbers:
      1. Masks out any hard-negative EC4 class already carried by ``anc_idx`` (matching
         upstream CLEAN ``mine_negative``'s ``while result_ec in anchor_ec`` rule).
      2. Resamples whenever the chosen negative protein ``neg_idx`` also carries the
         anchor EC4 class ``local_ecs_rep``, eliminating gradient contradiction on
         multi-EC proteins.
    """
    device = local_ecs_rep.device
    num = local_ecs_rep.shape[0]

    m_cnt = member_counts[local_ecs_rep]
    m_off = member_offsets[local_ecs_rep]
    r1 = (torch.rand(num, device=device) * m_cnt).long()
    r2_shift = 1 + (torch.rand(num, device=device) * (m_cnt - 1).clamp_min(1)).long()
    r2 = (r1 + r2_shift) % m_cnt
    anc_idx = member_flat[m_off + r1]
    pos_idx = member_flat[m_off + r2]

    cand_ecs = hard_neg_idx[local_ecs_rep]
    cand_probs = hard_neg_probs[local_ecs_rep]
    if protein_has_ec is not None:
        anc_owns_cand = protein_has_ec[anc_idx.unsqueeze(1), cand_ecs]
        masked_probs = cand_probs.masked_fill(anc_owns_cand, 0.0)
        row_sum = masked_probs.sum(dim=1, keepdim=True)
        has_valid_cand = row_sum.squeeze(1) > 0
        safe_probs = torch.where(has_valid_cand.unsqueeze(1), masked_probs / row_sum.clamp_min(1e-12), cand_probs)
        neg_slot = torch.multinomial(safe_probs, num_samples=1).squeeze(1)
        neg_ec = cand_ecs[torch.arange(num, device=device), neg_slot]
        if not bool(has_valid_cand.all()):
            n_classes = member_counts.shape[0]
            fb_mask = ~has_valid_cand
            rand_shift = torch.randint(1, max(2, n_classes), (int(fb_mask.sum()),), device=device)
            neg_ec[fb_mask] = (local_ecs_rep[fb_mask] + rand_shift) % n_classes
    else:
        neg_slot = torch.multinomial(cand_probs, num_samples=1).squeeze(1)
        neg_ec = cand_ecs[torch.arange(num, device=device), neg_slot]

    n_cnt = member_counts[neg_ec]
    n_off = member_offsets[neg_ec]
    rn = (torch.rand(num, device=device) * n_cnt).long()
    neg_idx = member_flat[n_off + rn]

    if protein_has_ec is not None:
        n_classes = member_counts.shape[0]
        uniform_cutoff = max(2, max_neg_retries - 4)
        for attempt in range(max_neg_retries):
            conflict = protein_has_ec[neg_idx, local_ecs_rep] | protein_has_ec[anc_idx, neg_ec]
            if not bool(conflict.any()):
                break
            bad_pos = torch.nonzero(conflict, as_tuple=False).squeeze(1)
            bad_ecs = local_ecs_rep[bad_pos]
            if attempt < uniform_cutoff:
                new_slot = torch.multinomial(safe_probs[bad_pos], num_samples=1).squeeze(1)
                new_neg_ec = cand_ecs[bad_pos, new_slot]
            else:
                rand_shift = torch.randint(1, max(2, n_classes), (bad_pos.shape[0],), device=device)
                new_neg_ec = (bad_ecs + rand_shift) % n_classes
            neg_ec[bad_pos] = new_neg_ec
            nc = member_counts[new_neg_ec]
            no = member_offsets[new_neg_ec]
            rr = (torch.rand(bad_pos.shape[0], device=device) * nc).long()
            neg_idx[bad_pos] = member_flat[no + rr]

    perm = torch.randperm(num, device=device)
    return anc_idx[perm], pos_idx[perm], neg_idx[perm]


def compute_initial_raw_centers(
    x_all_gpu: torch.Tensor,
    ec_member_tensors: Sequence[torch.Tensor],
    *,
    seq_dim: int,
    normalize_modalities: bool = True,
) -> torch.Tensor:
    """Compute initial EC4 centers in input space for epoch-0 hard-negative mining.

    When ``normalize_modalities=True``, sequence and structure blocks are L2-normalized
    per sample so neither modality dominates raw Euclidean distance before training.
    """
    if normalize_modalities:
        seq = F.normalize(x_all_gpu[:, :seq_dim].float(), p=2, dim=-1)
        con = F.normalize(x_all_gpu[:, seq_dim:].float(), p=2, dim=-1)
        feat = torch.cat([seq, con], dim=-1)
    else:
        feat = x_all_gpu.float()
    return compute_ec_centers(feat, ec_member_tensors)
