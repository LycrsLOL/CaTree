"""CaTree Module 2 (Catalytic Microenvironment Aggregation): Edge-conditioned residual GATv2 backbone."""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint


def _resolve_grad_checkpoint_mode(device: torch.device) -> str:
    """Resolve optional GNN-layer activation checkpointing mode from env.

    Controlled by ``CATREE_GRAD_CHECKPOINTING``:
      - unset / 0 / false / off: disabled (default)
      - 1 / true / all: checkpoint every GNN layer (cuts 4-layer GATv2 VRAM ~60% with exact math)
      - prefix3 / except_last: checkpoint all GNN layers except the last
      - even / half: checkpoint every second GNN layer
      - auto: enable ``all`` automatically on CUDA GPUs with < 40 GiB VRAM (e.g., 32 GB RTX 5090),
              and disable on 80 GB class GPUs (A100/A800)
    """
    raw = os.environ.get("CATREE_GRAD_CHECKPOINTING", "").strip().lower()
    if not raw or raw in {"0", "false", "no", "off", "none"}:
        return "off"
    if raw in {"1", "true", "yes", "on", "all"}:
        return "all"
    if raw in {"prefix3", "except_last"}:
        return "prefix3"
    if raw in {"even", "half"}:
        return "even"
    if raw == "auto":
        if device.type == "cuda" and torch.cuda.is_available():
            try:
                total_mem = int(torch.cuda.get_device_properties(device).total_memory)
                if total_mem < 40 * (1024 ** 3):
                    return "all"
            except Exception:
                return "all"
        return "off"
    return "off"

try:
    from torch_geometric.nn import GATv2Conv, GraphNorm
except Exception:  # pragma: no cover
    GATv2Conv = None
    GraphNorm = None


class SwiGLUFFN(nn.Module):
    """Per-residue SwiGLU feed-forward block for rich local channel mixing."""

    def __init__(self, hidden_dim: int, ffn_ratio: float = 1.5, dropout: float = 0.2):
        super().__init__()
        inner_dim = max(int(round(hidden_dim * float(ffn_ratio))), 1)
        # Round to multiple of 64 for optimal Tensor Core efficiency
        inner_dim = ((inner_dim + 63) // 64) * 64
        self.w_gate_val = nn.Linear(hidden_dim, inner_dim * 2)
        self.w_out = nn.Linear(inner_dim, hidden_dim)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w_gate_val(x).chunk(2, dim=-1)
        hidden = F.silu(gate) * val
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.w_out(hidden)


class ResidualGATBackbone(nn.Module):
    """Multi-layer Pre-Norm (or Post-Norm) Residual GATv2 + SwiGLU FFN backbone."""

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        heads: int,
        edge_dim: int | None,
        dropout: float,
        *,
        norm_type: str = "layernorm",
        pre_norm: bool = True,
        use_ffn: bool = True,
        ffn_ratio: float = 1.5,
        layer_scale_init: float | None = 0.2,
        add_self_loops: bool = False,
        drop_path_rate: float = 0.0,
        edge_drop_rate: float = 0.0,
    ):
        super().__init__()
        if GATv2Conv is None:
            raise RuntimeError("torch_geometric is required for ResidualGATBackbone")
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        norm_kind = str(norm_type).strip().lower()
        if norm_kind not in {"layernorm", "graphnorm"}:
            raise ValueError(f"Unsupported backbone norm_type: {norm_type!r}")
        if norm_kind == "graphnorm" and GraphNorm is None:
            raise RuntimeError("torch_geometric GraphNorm is required when norm_type='graphnorm'")

        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.norm_type = norm_kind
        self.pre_norm = bool(pre_norm)
        self.use_ffn = bool(use_ffn)
        self.use_layer_scale = layer_scale_init is not None and float(layer_scale_init) > 0.0
        self.drop_path_rate = float(drop_path_rate)
        self.edge_drop_rate = float(edge_drop_rate)
        if not 0.0 <= self.drop_path_rate < 1.0:
            raise ValueError(f"drop_path_rate must be in [0, 1), got {drop_path_rate}")
        if not 0.0 <= self.edge_drop_rate < 1.0:
            raise ValueError(f"edge_drop_rate must be in [0, 1), got {edge_drop_rate}")
        if num_layers <= 1:
            self.drop_path_rates = [self.drop_path_rate for _ in range(num_layers)]
        else:
            self.drop_path_rates = [
                self.drop_path_rate * float(idx) / float(num_layers - 1)
                for idx in range(num_layers)
            ]

        def _make_norm() -> nn.Module:
            if norm_kind == "graphnorm":
                return GraphNorm(hidden_dim)
            return nn.LayerNorm(hidden_dim)

        self.convs = nn.ModuleList(
            [
                GATv2Conv(
                    hidden_dim,
                    hidden_dim // heads,
                    heads=heads,
                    concat=True,
                    edge_dim=edge_dim,
                    dropout=dropout,
                    add_self_loops=bool(add_self_loops),
                )
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList([_make_norm() for _ in range(num_layers)])
        self.ffn_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)]) if self.use_ffn else None
        self.ffns = nn.ModuleList([SwiGLUFFN(hidden_dim, ffn_ratio=ffn_ratio, dropout=dropout) for _ in range(num_layers)]) if self.use_ffn else None

        if self.use_layer_scale:
            init_val = float(layer_scale_init)
            self.attn_scales = nn.ParameterList([nn.Parameter(torch.full((hidden_dim,), init_val)) for _ in range(num_layers)])
            self.ffn_scales = (
                nn.ParameterList([nn.Parameter(torch.full((hidden_dim,), init_val)) for _ in range(num_layers)])
                if self.use_ffn
                else None
            )
        else:
            self.attn_scales = None
            self.ffn_scales = None

    def _apply_norm(self, norm: nn.Module, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if self.norm_type == "graphnorm":
            return norm(x, batch)
        return norm(x)

    def _apply_drop_path(
        self,
        x: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int | None,
        drop_prob: float,
    ) -> torch.Tensor:
        if drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - drop_prob
        if num_graphs is not None and num_graphs > 0:
            graph_mask = torch.empty((num_graphs, 1), device=x.device, dtype=x.dtype).bernoulli_(keep_prob)
            graph_mask.div_(keep_prob)
            return x * graph_mask.index_select(0, batch)
        node_mask = torch.empty((x.size(0), 1), device=x.device, dtype=x.dtype).bernoulli_(keep_prob)
        node_mask.div_(keep_prob)
        return x * node_mask

    def _apply_edge_drop(
        self,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None,
        edge_is_seq: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.edge_drop_rate <= 0.0 or not self.training or edge_index.size(1) == 0:
            return edge_index, edge_attr
        keep_prob = 1.0 - self.edge_drop_rate
        keep = torch.rand((edge_index.size(1),), device=edge_index.device) < keep_prob
        if edge_is_seq is not None and edge_is_seq.numel() == edge_index.size(1):
            # Preserve covalent peptide-bond sequence edges so the chain never disconnects
            keep = keep | edge_is_seq
        dropped_edge_index = edge_index[:, keep]
        dropped_edge_attr = edge_attr[keep] if edge_attr is not None else None
        return dropped_edge_index, dropped_edge_attr

    def _run_single_layer(
        self,
        idx: int,
        x: torch.Tensor,
        layer_edge_index: torch.Tensor,
        layer_edge_attr: torch.Tensor | None,
        batch: torch.Tensor,
        num_graphs: int | None,
    ) -> torch.Tensor:
        conv = self.convs[idx]
        norm = self.norms[idx]
        drop_prob = self.drop_path_rates[idx]
        if self.pre_norm:
            h = self._apply_norm(norm, x, batch)
            h = conv(h, layer_edge_index, edge_attr=layer_edge_attr) if layer_edge_attr is not None else conv(h, layer_edge_index)
            h = F.gelu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            if self.attn_scales is not None:
                h = h * self.attn_scales[idx]
            h = self._apply_drop_path(h, batch, num_graphs, drop_prob)
            x = x + h
            if self.ffns is not None and self.ffn_norms is not None:
                ff = self.ffns[idx](self.ffn_norms[idx](x))
                ff = F.dropout(ff, p=self.dropout, training=self.training)
                if self.ffn_scales is not None:
                    ff = ff * self.ffn_scales[idx]
                ff = self._apply_drop_path(ff, batch, num_graphs, drop_prob)
                x = x + ff
        else:
            residual = x
            h = conv(x, layer_edge_index, edge_attr=layer_edge_attr) if layer_edge_attr is not None else conv(x, layer_edge_index)
            h = self._apply_norm(norm, h, batch)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = self._apply_drop_path(h, batch, num_graphs, drop_prob)
            x = residual + h
        return x

    def forward_layers(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None,
        batch: torch.Tensor,
        *,
        start: int = 0,
        end: int | None = None,
        num_graphs: int | None = None,
        edge_is_seq: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        end = len(self.convs) if end is None else int(end)
        start = int(start)
        if not 0 <= start <= end <= len(self.convs):
            raise ValueError(f"Invalid layer range [{start}, {end}) for {len(self.convs)} layers")
        ckpt_mode = (
            _resolve_grad_checkpoint_mode(x.device)
            if (self.training and torch.is_grad_enabled())
            else "off"
        )
        outputs: list[torch.Tensor] = []
        for idx in range(start, end):
            layer_edge_index, layer_edge_attr = self._apply_edge_drop(edge_index, edge_attr, edge_is_seq)
            should_ckpt = (
                ckpt_mode == "all"
                or (ckpt_mode == "prefix3" and idx < end - 1)
                or (ckpt_mode == "even" and (idx - start) % 2 == 0)
            )
            if should_ckpt:
                if layer_edge_attr is not None:
                    def _layer_fn(
                        x_in: torch.Tensor,
                        edge_attr_in: torch.Tensor,
                        _idx: int = idx,
                        _edge_index: torch.Tensor = layer_edge_index,
                        _batch: torch.Tensor = batch,
                        _num_graphs: int | None = num_graphs,
                    ) -> torch.Tensor:
                        return self._run_single_layer(_idx, x_in, _edge_index, edge_attr_in, _batch, _num_graphs)

                    x = _grad_checkpoint(_layer_fn, x, layer_edge_attr, use_reentrant=False, preserve_rng_state=True)
                else:
                    def _layer_fn_no_edge(
                        x_in: torch.Tensor,
                        _idx: int = idx,
                        _edge_index: torch.Tensor = layer_edge_index,
                        _batch: torch.Tensor = batch,
                        _num_graphs: int | None = num_graphs,
                    ) -> torch.Tensor:
                        return self._run_single_layer(_idx, x_in, _edge_index, None, _batch, _num_graphs)

                    x = _grad_checkpoint(_layer_fn_no_edge, x, use_reentrant=False, preserve_rng_state=True)
            else:
                x = self._run_single_layer(idx, x, layer_edge_index, layer_edge_attr, batch, num_graphs)
            outputs.append(x)
        return outputs

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None,
        batch: torch.Tensor,
        *,
        num_graphs: int | None = None,
        edge_is_seq: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        return self.forward_layers(
            x,
            edge_index,
            edge_attr,
            batch,
            num_graphs=num_graphs,
            edge_is_seq=edge_is_seq,
        )
