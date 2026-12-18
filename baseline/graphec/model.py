from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import TransformerConv
from torch_geometric.utils import to_dense_batch


# ---------------------------------------------------------------------------
# Pure-PyTorch scatter ops (zero external torch_scatter dependency)
# ---------------------------------------------------------------------------

def scatter_add(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    idx = index.long()
    out_shape = (int(dim_size),) + tuple(src.shape[1:])
    out = src.new_zeros(out_shape)
    if idx.numel() > 0:
        out.index_add_(0, idx, src)
    return out


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    idx = index.long()
    num = scatter_add(src, idx, dim_size)
    ones = torch.ones((idx.numel(),), device=src.device, dtype=src.dtype)
    cnt = scatter_add(ones, idx, dim_size).clamp_min(1.0)
    while cnt.ndim < num.ndim:
        cnt = cnt.unsqueeze(-1)
    return num / cnt


def scatter_min(src: torch.Tensor, index: torch.Tensor, dim_size: int, fill_value: float = 10.0) -> torch.Tensor:
    idx = index.long()
    out = torch.full((int(dim_size),), float("inf"), device=src.device, dtype=src.dtype)
    if idx.numel() > 0:
        out.scatter_reduce_(0, idx, src, reduce="amin", include_self=True)
    has = scatter_add(torch.ones_like(src), idx, dim_size) > 0
    return torch.where(has, out, torch.full_like(out, float(fill_value)))


# ---------------------------------------------------------------------------
# Geometric node & edge features (exact GraphEC sinusoidal PE & RBF basis)
# ---------------------------------------------------------------------------

def _positional_embeddings(delta: torch.Tensor, num_embeddings: int = 16) -> torch.Tensor:
    freq = torch.exp(
        torch.arange(0, num_embeddings, 2, dtype=torch.float32, device=delta.device)
        * -(math.log(10000.0) / num_embeddings)
    )
    angles = delta.float().unsqueeze(-1) * freq
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)


def _rbf(d: torch.Tensor, d_min: float = 0.0, d_max: float = 20.0, d_count: int = 16) -> torch.Tensor:
    mu = torch.linspace(d_min, d_max, d_count, device=d.device, dtype=torch.float32).view(1, -1)
    sigma = (d_max - d_min) / d_count
    return torch.exp(-((d.float().unsqueeze(-1) - mu) / sigma) ** 2)


GEO_NODE_DIM = 10
GEO_EDGE_DIM = 34


def compute_graph_geo_features(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    seq_pos: torch.Tensor,
    num_nodes: int,
    batch_id: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 10-dim structural node features and 34-dim geometric edge features from CaTree .pt graphs."""
    src, dst = edge_index[0].long(), edge_index[1].long()
    dist_val = edge_attr[:, 0].float().clamp(0.0, 20.0)
    seq_adj = edge_attr[:, 1].float().unsqueeze(-1)
    delta = seq_pos[src] - seq_pos[dst]

    pe = _positional_embeddings(delta, num_embeddings=16)  # [E, 16]
    rbf = _rbf(dist_val, 0.0, 20.0, 16)  # [E, 16]
    inv_d = (1.0 / (1.0 + dist_val)).unsqueeze(-1)  # [E, 1]
    h_e_geo = torch.cat([pe, rbf, inv_d, seq_adj], dim=-1)  # [E, 34]

    deg6 = scatter_add((dist_val < 6.0).float(), dst, num_nodes)
    deg8 = scatter_add((dist_val < 8.0).float(), dst, num_nodes)
    deg10 = scatter_add(torch.ones_like(dist_val), dst, num_nodes)
    long_range = scatter_add((delta.abs() >= 12).float(), dst, num_nodes)
    mean_d = scatter_mean(dist_val, dst, num_nodes)
    min_d = scatter_min(dist_val, dst, num_nodes, fill_value=10.0)
    sq_diff = (dist_val - mean_d[dst]) ** 2
    std_d = torch.sqrt(scatter_mean(sq_diff, dst, num_nodes).clamp_min(1e-6))

    num_graphs = int(batch_id.max().item()) + 1 if batch_id.numel() > 0 else 1
    graph_lens = scatter_add(torch.ones(num_nodes, device=seq_pos.device, dtype=torch.float32), batch_id, num_graphs)
    node_glens = graph_lens[batch_id].clamp_min(1.0)
    rel_pos = seq_pos.float() / node_glens
    log_len = torch.log1p(node_glens) / 8.0
    frac_lr = long_range / deg10.clamp_min(1.0)

    h_v_geo = torch.stack(
        [
            deg6 / 10.0,
            deg8 / 15.0,
            deg10 / 25.0,
            long_range / 15.0,
            mean_d / 10.0,
            min_d / 10.0,
            std_d / 5.0,
            rel_pos.clamp(0.0, 2.0),
            frac_lr,
            log_len,
        ],
        dim=-1,
    )  # [N, 10]
    return h_v_geo, h_e_geo


# ---------------------------------------------------------------------------
# Exact biomed-AI/GraphEC modules (TransformerConv + EdgeMLP + Context + ATFC)
# ---------------------------------------------------------------------------

class EdgeMLP(nn.Module):
    def __init__(self, num_hidden: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(num_hidden)
        self.W11 = nn.Linear(3 * num_hidden, num_hidden, bias=True)
        self.W12 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = nn.GELU()

    def forward(self, h_v: torch.Tensor, edge_index: torch.Tensor, h_e: torch.Tensor) -> torch.Tensor:
        h_ev = torch.cat([h_v[edge_index[0]], h_e, h_v[edge_index[1]]], dim=-1)
        h_msg = self.W12(self.act(self.W11(h_ev)))
        return self.norm(h_e + self.dropout(h_msg))


class Context(nn.Module):
    def __init__(self, num_hidden: int) -> None:
        super().__init__()
        self.V_MLP_g = nn.Sequential(
            nn.Linear(num_hidden, num_hidden),
            nn.ReLU(),
            nn.Linear(num_hidden, num_hidden),
            nn.Sigmoid(),
        )

    def forward(self, h_v: torch.Tensor, batch_id: torch.Tensor) -> torch.Tensor:
        num_graphs = int(batch_id.max().item()) + 1 if batch_id.numel() > 0 else 1
        c_v = scatter_mean(h_v, batch_id, num_graphs)
        return h_v * self.V_MLP_g(c_v[batch_id])


class GNNLayer(nn.Module):
    def __init__(self, num_hidden: int, dropout: float = 0.1, num_heads: int = 4) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.ModuleList([nn.LayerNorm(num_hidden) for _ in range(2)])
        self.attention = TransformerConv(
            in_channels=num_hidden,
            out_channels=num_hidden // num_heads,
            heads=num_heads,
            dropout=dropout,
            edge_dim=num_hidden,
            root_weight=False,
        )
        self.PositionWiseFeedForward = nn.Sequential(
            nn.Linear(num_hidden, num_hidden * 4),
            nn.ReLU(),
            nn.Linear(num_hidden * 4, num_hidden),
        )
        self.edge_update = EdgeMLP(num_hidden, dropout)
        self.context = Context(num_hidden)

    def forward(
        self,
        h_v: torch.Tensor,
        edge_index: torch.Tensor,
        h_e: torch.Tensor,
        batch_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dh = self.attention(h_v, edge_index, h_e)
        h_v = self.norm[0](h_v + self.dropout(dh))
        dh = self.PositionWiseFeedForward(h_v)
        h_v = self.norm[1](h_v + self.dropout(dh))
        h_e = self.edge_update(h_v, edge_index, h_e)
        h_v = self.context(h_v, batch_id)
        return h_v, h_e


class GraphEncoder(nn.Module):
    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        hidden_dim: int,
        num_layers: int = 3,
        drop_rate: float = 0.1,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.node_embedding = nn.Linear(node_in_dim, hidden_dim, bias=True)
        self.edge_embedding = nn.Linear(edge_in_dim, hidden_dim, bias=True)
        self.norm_nodes = nn.BatchNorm1d(hidden_dim)
        self.norm_edges = nn.BatchNorm1d(hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.W_e = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.layers = nn.ModuleList(
            [GNNLayer(hidden_dim, drop_rate, num_heads=num_heads) for _ in range(num_layers)]
        )

    def forward(
        self,
        h_v: torch.Tensor,
        edge_index: torch.Tensor,
        h_e: torch.Tensor,
        batch_id: torch.Tensor,
    ) -> torch.Tensor:
        h_v = self.W_v(self.norm_nodes(self.node_embedding(h_v)))
        h_e = self.W_e(self.norm_edges(self.edge_embedding(h_e)))
        for layer in self.layers:
            h_v, h_e = layer(h_v, edge_index, h_e, batch_id)
        return h_v


class GraphECActiveSite(nn.Module):
    """Stage 1 GraphEC-AS active-site predictor (exact biomed-AI/GraphEC Active_sites/model.py)."""

    def __init__(
        self,
        esm_dim: int = 1536,
        edge_in_dim: int = GEO_EDGE_DIM,
        hidden_dim: int = 256,
        num_layers: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.esm_dim = int(esm_dim)
        # Pre-Norm LayerNorm neutralizes raw ESM-3 outlier channels (~1e4) before concat with O(1) geo features
        self.esm_norm = nn.LayerNorm(self.esm_dim)
        node_in_dim = self.esm_dim + GEO_NODE_DIM
        self.Graph_encoder = GraphEncoder(
            node_in_dim=node_in_dim,
            edge_in_dim=edge_in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            drop_rate=dropout,
            num_heads=4,
        )
        self.fc1 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, 1, bias=True)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, batch: Data) -> torch.Tensor:
        edge_index = batch.edge_index.long()
        h_v_geo, h_e_geo = compute_graph_geo_features(
            edge_index, batch.edge_attr, batch.seq_pos, batch.x.size(0), batch.batch
        )
        h_esm = self.esm_norm(batch.x.float())
        h_v = torch.cat([h_esm, h_v_geo], dim=-1)
        h_v = self.Graph_encoder(h_v, edge_index, h_e_geo, batch.batch)
        return self.fc2(F.elu(self.fc1(h_v))).squeeze(-1)


class GraphECModel(nn.Module):
    """Stage 2 GraphEC EC predictor (exact biomed-AI/GraphEC EC_number/model.py)."""

    def __init__(
        self,
        as_model: GraphECActiveSite,
        num_classes: int,
        esm_dim: int = 1536,
        edge_in_dim: int = GEO_EDGE_DIM,
        hidden_dim: int = 256,
        num_layers: int = 3,
        dropout: float = 0.1,
        attention_heads: int = 8,
        seq_weight: float = 0.2,
    ) -> None:
        super().__init__()
        self.esm_dim = int(esm_dim)
        self.weight = float(seq_weight)
        self.as_model = as_model
        for p in self.as_model.parameters():
            p.requires_grad = False

        self.esm_norm = nn.LayerNorm(self.esm_dim)
        node_in_dim = self.esm_dim + GEO_NODE_DIM
        self.Graph_encoder = GraphEncoder(
            node_in_dim=node_in_dim,
            edge_in_dim=edge_in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            drop_rate=dropout,
            num_heads=4,
        )
        self.input_block = nn.Sequential(
            nn.LayerNorm(node_in_dim, eps=1e-6),
            nn.Linear(node_in_dim, hidden_dim),
            nn.LeakyReLU(),
        )
        self.hidden_block = nn.Sequential(
            nn.LayerNorm(hidden_dim, eps=1e-6),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.LayerNorm(hidden_dim, eps=1e-6),
        )
        self.ATFC = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.LeakyReLU(),
            nn.LayerNorm(64, eps=1e-6),
            nn.Linear(64, attention_heads),
        )
        out_in = (attention_heads + 1) * hidden_dim
        self.output_block = nn.Sequential(
            nn.Linear(out_in, out_in),
            nn.LeakyReLU(),
            nn.LayerNorm(out_in, eps=1e-6),
            nn.Dropout(dropout),
            nn.Linear(out_in, num_classes),
        )

        # Xavier init for Stage 2 trainable parameters only (preserve loaded Stage 1 weights!)
        for name, p in self.named_parameters():
            if not name.startswith("as_model.") and p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, batch: Data) -> torch.Tensor:
        edge_index = batch.edge_index.long()
        h_v_geo, h_e_geo = compute_graph_geo_features(
            edge_index, batch.edge_attr, batch.seq_pos, batch.x.size(0), batch.batch
        )
        # Frozen Stage 1 active-site probabilities
        with torch.no_grad():
            self.as_model.eval()
            as_esm = self.as_model.esm_norm(batch.x.float())
            as_in = torch.cat([as_esm, h_v_geo], dim=-1)
            as_h = self.as_model.Graph_encoder(as_in, edge_index, h_e_geo, batch.batch)
            as_logits = self.as_model.fc2(F.elu(self.as_model.fc1(as_h))).squeeze(-1)
            as_probs = torch.sigmoid(as_logits.float())

        h_in = torch.cat([self.esm_norm(batch.x.float()), h_v_geo], dim=-1)
        h_seq = self.hidden_block(self.input_block(h_in))
        h_stru = self.Graph_encoder(h_in, edge_index, h_e_geo, batch.batch)
        h_fused = self.weight * h_seq + (1.0 - self.weight) * h_stru

        h_dense, mask = to_dense_batch(h_fused, batch.batch)  # [B, Lmax, H], [B, Lmax]
        as_dense, _ = to_dense_batch(as_probs, batch.batch)  # [B, Lmax]
        as_weights = as_dense * mask.to(as_dense.dtype)
        as_denom = as_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        as_weights = (as_weights / as_denom).unsqueeze(1)  # [B, 1, Lmax]
        active_pool = torch.bmm(as_weights.to(h_dense.dtype), h_dense)  # [B, 1, H]

        att = self.ATFC(h_dense)  # [B, Lmax, 8]
        att = att.masked_fill(~mask.unsqueeze(-1), -1e4)
        att = F.softmax(att.float(), dim=1).to(h_dense.dtype).transpose(1, 2)  # [B, 8, Lmax]
        att_pool = torch.bmm(att, h_dense)  # [B, 8, H]

        pooled = torch.cat([att_pool, active_pool], dim=1).flatten(start_dim=1)  # [B, 9*H]
        return self.output_block(pooled)


def build_graphec_stage1(model_cfg: dict[str, Any], *, esm_dim: int = 1536) -> GraphECActiveSite:
    return GraphECActiveSite(
        esm_dim=int(esm_dim),
        edge_in_dim=GEO_EDGE_DIM,
        hidden_dim=int(model_cfg.get("stage1_hidden_dim", model_cfg.get("hidden_dim", 256))),
        num_layers=int(model_cfg.get("stage1_num_layers", 4)),
        dropout=float(model_cfg.get("stage1_dropout", 0.2)),
    )


def build_graphec_stage2(
    as_model: GraphECActiveSite,
    model_cfg: dict[str, Any],
    *,
    num_classes: int,
    esm_dim: int = 1536,
) -> GraphECModel:
    return GraphECModel(
        as_model=as_model,
        num_classes=int(num_classes),
        esm_dim=int(esm_dim),
        edge_in_dim=GEO_EDGE_DIM,
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        num_layers=int(model_cfg.get("num_layers", 3)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        attention_heads=int(model_cfg.get("attention_heads", 8)),
        seq_weight=float(model_cfg.get("seq_weight", 0.2)),
    )
