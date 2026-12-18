"""CaTree Module 2 (Catalytic Microenvironment Aggregation): Mean-anchored multi-head attention readout."""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool
    from torch_geometric.utils import softmax
except Exception:  # pragma: no cover
    global_add_pool = None
    global_max_pool = None
    global_mean_pool = None
    softmax = None


class GlobalMeanPool(nn.Module):
    """Uniform global mean pooling baseline (without attention or level specialization)."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> tuple[torch.Tensor, None]:
        if global_mean_pool is None:
            raise RuntimeError("torch_geometric is required for GlobalMeanPool")
        return global_mean_pool(self.norm(x), batch), None


class SharedAttentionPool(nn.Module):
    """Single-head shared attention pooling."""

    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, max(hidden_dim // 2, 1)),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(hidden_dim // 2, 1), 1),
        )

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if global_add_pool is None or softmax is None:
            raise RuntimeError("torch_geometric is required for SharedAttentionPool")
        scores = self.gate(x).view(-1)
        weights = softmax(scores.float(), batch).to(dtype=x.dtype).view(-1, 1)
        pooled = global_add_pool(x * weights, batch)
        return pooled, weights


class MultiHeadAttentionPool(nn.Module):
    """Multi-head attentive + global mean/(optional max) dual-scale protein readout.

    Multiple independent attention heads allow distinct catalytic pockets and domains
    in multi-functional enzymes (e.g., MultiEC-114) to be attended simultaneously, while
    global mean pooling preserves evolutionary/fold-level context. Optional per-level
    readout modulation specializes representations for EC1 (broad class) through EC4
    (fine substrate specificity).
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        *,
        include_mean_pool: bool = True,
        include_max_pool: bool = False,
        level_names: tuple[str, ...] = ("ec1", "ec2", "ec3", "ec4"),
        use_level_specific_readout: bool = True,
        residual_mean_fusion: bool = False,
        attn_gate_init: float = 0.1,
        level_delta_pre_norm: bool = True,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.include_mean_pool = bool(include_mean_pool)
        self.include_max_pool = bool(include_max_pool)
        self.level_names = tuple(level_names)
        self.use_level_specific_readout = bool(use_level_specific_readout)
        self.residual_mean_fusion = bool(residual_mean_fusion and self.include_mean_pool and not self.include_max_pool)
        self.level_delta_pre_norm = bool(level_delta_pre_norm)

        self.norm = nn.LayerNorm(hidden_dim)
        self.score_proj = nn.Linear(hidden_dim, num_heads)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        if self.residual_mean_fusion:
            # Anchored LayerScale residual around global mean pooling: starts near
            # robust GlobalMeanPool and smoothly adds catalytic-pocket attention signal.
            self.fuse = None
            self.attn_proj: nn.Module | None = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(float(dropout)),
            )
            self.attn_gate: nn.Parameter | None = nn.Parameter(
                torch.full((hidden_dim,), float(attn_gate_init))
            )
            self.out_norm: nn.Module | None = nn.LayerNorm(hidden_dim)
        else:
            concat_factor = 1 + int(self.include_mean_pool) + int(self.include_max_pool)
            self.fuse = nn.Sequential(
                nn.Linear(hidden_dim * concat_factor, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(float(dropout)),
            )
            self.attn_proj = None
            self.attn_gate = None
            self.out_norm = None

        if self.use_level_specific_readout:
            # Per-level head-reweighting and residual specialization
            self.level_head_logits = nn.ParameterDict(
                {level: nn.Parameter(torch.zeros(num_heads)) for level in self.level_names}
            )
            if self.level_delta_pre_norm:
                # Pre-Norm before zero-init Linear ensures smooth growth from exact zero
                # (avoiding post-LayerNorm instantly amplifying tiny weights to unit variance).
                self.level_delta = nn.ModuleDict(
                    {
                        level: nn.Sequential(
                            nn.LayerNorm(hidden_dim),
                            nn.Linear(hidden_dim, hidden_dim),
                        )
                        for level in self.level_names
                    }
                )
                for level in self.level_names:
                    nn.init.zeros_(self.level_delta[level][1].weight)
                    nn.init.zeros_(self.level_delta[level][1].bias)
            else:
                self.level_delta = nn.ModuleDict(
                    {
                        level: nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim),
                            nn.LayerNorm(hidden_dim),
                        )
                        for level in self.level_names
                    }
                )
                for level in self.level_names:
                    nn.init.zeros_(self.level_delta[level][0].weight)
                    nn.init.zeros_(self.level_delta[level][0].bias)
        else:
            self.level_head_logits = None
            self.level_delta = None

    def forward(
        self,
        x: torch.Tensor,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None, torch.Tensor]:
        if global_add_pool is None or softmax is None:
            raise RuntimeError("torch_geometric is required for MultiHeadAttentionPool")
        h = self.norm(x)
        scores = self.score_proj(h)  # [N, K]
        # Compute softmax in FP32 for exact numerical stability under BF16
        weights = softmax(scores.float(), batch)  # [N, K]
        values = self.value_proj(h).view(-1, self.num_heads, self.head_dim)  # [N, K, D_h]
        weighted = (values * weights.to(dtype=values.dtype).unsqueeze(-1)).reshape(-1, self.hidden_dim)
        attn_pooled = global_add_pool(weighted, batch)  # [B, D]

        if self.residual_mean_fusion and self.attn_proj is not None and self.attn_gate is not None and self.out_norm is not None:
            mean_pooled = global_mean_pool(h, batch)
            shared_repr = self.out_norm(mean_pooled + self.attn_gate * self.attn_proj(attn_pooled))
        else:
            parts = [attn_pooled]
            if self.include_mean_pool:
                parts.append(global_mean_pool(h, batch))
            if self.include_max_pool:
                parts.append(global_max_pool(h, batch))
            shared_repr = self.fuse(torch.cat(parts, dim=-1) if len(parts) > 1 else attn_pooled)

        level_reprs: dict[str, torch.Tensor] | None = None
        if self.use_level_specific_readout and self.level_head_logits is not None and self.level_delta is not None:
            head_vecs = attn_pooled.view(-1, self.num_heads, self.head_dim)  # [B, K, D_h]
            level_reprs = {}
            for level in self.level_names:
                # Reweight head channels smoothly per EC level (initialized uniform = 1.0)
                head_scale = torch.softmax(self.level_head_logits[level], dim=0) * float(self.num_heads)
                scaled_attn = (head_vecs * head_scale.view(1, self.num_heads, 1)).reshape(-1, self.hidden_dim)
                level_reprs[level] = shared_repr + self.level_delta[level](scaled_attn)
        return shared_repr, level_reprs, weights
