"""CaTree Module 1 (Sequence Conservation and Pocket-Structure Encoding): Multiscale 3D geometric edge encoder."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


SEQ_SEP_DIM = 10


def encode_sequence_separation(edge_index: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Compute scale-invariant relative sequence separation features from intra-protein edge indices.

    Within a PyG Batch, every edge connects residues inside the same protein graph so
    ``edge_index[0] - edge_index[1]`` equals exact signed sequence separation ``(i - j)``
    independent of graph batch offsets.

    Returns ``[E, 10]``:
      - 8 discrete biological distance buckets: 0, 1, 2, 3..4, 5..8, 9..16, 17..32, >32
      - 1 signed direction indicator: sign(i - j) in {-1, 0, +1}
      - 1 normalized log-distance: log1p(|i - j|) / log(512), clamped to [0, 1.5]
    """
    if edge_index.numel() == 0:
        return torch.zeros((0, SEQ_SEP_DIM), device=edge_index.device, dtype=dtype)
    delta = edge_index[0] - edge_index[1]
    abs_sep = delta.abs()
    buckets = torch.stack(
        [
            abs_sep == 0,
            abs_sep == 1,
            abs_sep == 2,
            (abs_sep >= 3) & (abs_sep <= 4),
            (abs_sep >= 5) & (abs_sep <= 8),
            (abs_sep >= 9) & (abs_sep <= 16),
            (abs_sep >= 17) & (abs_sep <= 32),
            abs_sep > 32,
        ],
        dim=1,
    ).to(dtype=torch.float32)
    sign = torch.sign(delta).to(dtype=torch.float32).unsqueeze(1)
    log_sep = (torch.log1p(abs_sep.to(dtype=torch.float32)) / math.log(512.0)).clamp(0.0, 1.5).unsqueeze(1)
    return torch.cat([buckets, sign, log_sep], dim=1).to(dtype=dtype)


class RBFEdgeEncoder(nn.Module):
    """Smooth-cutoff Gaussian RBF + inverse-distance + sequence-separation edge encoder."""

    def __init__(
        self,
        num_kernels: int = 16,
        cutoff: float = 10.0,
        extra_dim: int = 1,
        hidden_dim: int | None = None,
        use_cosine_cutoff: bool = True,
        use_inv_distance: bool = True,
        use_seq_sep: bool = False,
    ):
        super().__init__()
        if num_kernels < 1:
            raise ValueError("num_kernels must be >= 1")
        self.cutoff = float(cutoff)
        centers = torch.linspace(0.0, self.cutoff, num_kernels)
        self.register_buffer("centers", centers)
        self.gamma = 1.0 / max((self.cutoff / num_kernels) ** 2, 1e-6)
        self.extra_dim = int(extra_dim)
        self.use_cosine_cutoff = bool(use_cosine_cutoff)
        self.use_inv_distance = bool(use_inv_distance)
        self.use_seq_sep = bool(use_seq_sep)
        raw_dim = (
            num_kernels
            + self.extra_dim
            + (1 if self.use_inv_distance else 0)
            + (SEQ_SEP_DIM if self.use_seq_sep else 0)
        )
        self.raw_dim = raw_dim
        if hidden_dim is not None and int(hidden_dim) > 0:
            self.proj: nn.Module | None = nn.Sequential(
                nn.Linear(raw_dim, int(hidden_dim)),
                nn.LayerNorm(int(hidden_dim)),
                nn.GELU(),
            )
            self.out_dim = int(hidden_dim)
        else:
            self.proj = None
            self.out_dim = raw_dim

    def forward(
        self,
        edge_attr: torch.Tensor,
        edge_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if edge_attr is None or edge_attr.dim() != 2:
            raise ValueError("edge_attr must be a 2D tensor")
        if edge_attr.size(1) != 1 + self.extra_dim:
            raise ValueError(f"edge_attr expected {1 + self.extra_dim} columns, got {edge_attr.size(1)}")
        distances = edge_attr[:, :1].clamp_min(0.0)
        rbf = torch.exp(-self.gamma * (distances - self.centers.view(1, -1)) ** 2)
        if self.use_cosine_cutoff:
            u = (distances / max(self.cutoff, 1e-6)).clamp(0.0, 1.0)
            envelope = 0.5 * (torch.cos(math.pi * u) + 1.0)
            # Keep sequence-neighbor edges active even if dist exceeds cutoff
            if self.extra_dim:
                seq_flag = edge_attr[:, 1:2].clamp(0.0, 1.0)
                envelope = torch.maximum(envelope, seq_flag)
            rbf = rbf * envelope
        parts = [rbf]
        if self.use_inv_distance:
            parts.append(1.0 / (1.0 + distances))
        if self.extra_dim:
            parts.append(edge_attr[:, 1:])
        if self.use_seq_sep:
            if edge_index is None:
                raise ValueError("edge_index is required when RBFEdgeEncoder.use_seq_sep=True")
            parts.append(encode_sequence_separation(edge_index, dtype=edge_attr.dtype))
        feat = torch.cat(parts, dim=1) if len(parts) > 1 else rbf
        if self.proj is not None:
            return self.proj(feat)
        return feat
