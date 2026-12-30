from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import global_mean_pool
except Exception:  # pragma: no cover
    global_mean_pool = None

from .backbone import ResidualGATBackbone
from .edge_encoder import RBFEdgeEncoder
from .pooling import GlobalMeanPool, MultiHeadAttentionPool, SharedAttentionPool


EC_LEVELS = ("ec1", "ec2", "ec3", "ec4")
PARENT_LEVEL = {"ec2": "ec1", "ec3": "ec2", "ec4": "ec3"}
NODE_CONTACT_DIM = 4


def _compute_node_contact_features(
    num_nodes: int,
    edge_index: torch.Tensor,
    raw_edge_attr: torch.Tensor | None,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Compute 4-dim biophysical residue burial/contact-degree features purely on GPU.

    Features per residue node ``i`` (using incident edges ``dst = edge_index[1]``):
      1. ``log1p(total_degree) / 4.0`` — total spatial neighborhood count within cutoff
      2. ``log1p(close_nonlocal_degree) / 3.5`` — contacts with ``dist < 6.0 A`` and ``|i-j| > 2`` (buried core proxy)
      3. ``log1p(longrange_degree) / 3.5`` — tertiary contacts with ``|i-j| >= 12`` (structural hub / cleft proxy)
      4. ``mean_inv_distance`` — average ``1 / (1 + dist)`` over incident edges (local packing density)
    """
    feats = torch.zeros((num_nodes, NODE_CONTACT_DIM), device=device, dtype=torch.float32)
    if num_nodes <= 0 or edge_index.numel() == 0:
        return feats.to(dtype=dtype)

    src = edge_index[0]
    dst = edge_index[1]
    abs_sep = (src - dst).abs()
    ones = torch.ones((dst.numel(),), device=device, dtype=torch.float32)

    deg_total = torch.zeros((num_nodes,), device=device, dtype=torch.float32)
    deg_total.index_add_(0, dst, ones)

    longrange_mask = (abs_sep >= 12).to(dtype=torch.float32)
    deg_longrange = torch.zeros((num_nodes,), device=device, dtype=torch.float32)
    deg_longrange.index_add_(0, dst, longrange_mask)

    deg_close_nonlocal = torch.zeros((num_nodes,), device=device, dtype=torch.float32)
    sum_inv_dist = torch.zeros((num_nodes,), device=device, dtype=torch.float32)
    if raw_edge_attr is not None and raw_edge_attr.dim() == 2 and raw_edge_attr.size(0) == dst.numel() and raw_edge_attr.size(1) >= 1:
        dist = raw_edge_attr[:, 0].float().clamp_min(0.0)
        close_nonlocal = ((dist < 6.0) & (abs_sep > 2)).to(dtype=torch.float32)
        deg_close_nonlocal.index_add_(0, dst, close_nonlocal)
        inv_dist = 1.0 / (1.0 + dist)
        sum_inv_dist.index_add_(0, dst, inv_dist)

    feats[:, 0] = torch.log1p(deg_total) / 4.0
    feats[:, 1] = torch.log1p(deg_close_nonlocal) / 3.5
    feats[:, 2] = torch.log1p(deg_longrange) / 3.5
    feats[:, 3] = sum_inv_dist / deg_total.clamp_min(1.0)
    return feats.to(dtype=dtype)


def _scale_parent_gradient(parent_logits: torch.Tensor, parent_grad_scale: float) -> torch.Tensor:
    """Scale gradients flowing back through parent logits in [0.0, 1.0]."""
    scale = float(parent_grad_scale)
    if scale <= 0.0:
        return parent_logits.detach()
    if scale >= 1.0:
        return parent_logits
    return scale * parent_logits + (1.0 - scale) * parent_logits.detach()


def _parse_level_powers(power: float | dict[str, float]) -> dict[str, float]:
    levels = ("ec2", "ec3", "ec4")
    if isinstance(power, dict):
        parsed = {level: float(power.get(level, 1.0)) for level in levels}
    else:
        val = float(power)
        parsed = {level: val for level in levels}
    for level, val in parsed.items():
        if not 0.0 < val <= 1.0:
            raise ValueError(f"conditional_hierarchy_power[{level}] must be in (0, 1], got {val}")
    return parsed


def _exact_conditional_hierarchy_logits(
    raw_logits: torch.Tensor,
    parent_logits: torch.Tensor,
    safe_parent_index: torch.Tensor,
    valid_parent_mask: torch.Tensor,
    *,
    mode: str = "hard_product",
    hierarchy_power: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Numerically exact FP32 log-space computation of logit(sigmoid(z) * f(parent)).

    Supported modes:
      - 'hard_product':  logit(sigmoid(z) * sigmoid(z_p))
      - 'power_product': logit(sigmoid(z) * sigmoid(z_p) ** gamma), gamma in (0, 1]

    Avoids probability clamping (1e-6, 1-1e-6) that kills gradients on confident
    negative EC4 predictions, avoids torch.log1p/torch.logaddexp (immune to Xeon
    AVX-512 SLEEF issues), and uses static index_select + torch.where with zero
    GPU-to-CPU synchronizations.
    """
    z = raw_logits.float()
    z_p = parent_logits.float().index_select(1, safe_parent_index)
    log_p = F.logsigmoid(z)
    log1m_p = F.logsigmoid(-z)
    log1m_p_parent = F.logsigmoid(-z_p)

    if mode == "hard_product":
        log_f = F.logsigmoid(z_p)
        log1m_f = log1m_p_parent
    elif mode == "power_product":
        if isinstance(hierarchy_power, torch.Tensor):
            gamma = hierarchy_power.to(device=z.device, dtype=torch.float32).clamp(1e-4, 1.0)
        else:
            gamma_val = 1.0 if hierarchy_power is None else float(hierarchy_power)
            gamma = torch.tensor(gamma_val, device=z.device, dtype=torch.float32).clamp(1e-4, 1.0)
        log_p_parent = F.logsigmoid(z_p)
        log_f = gamma * log_p_parent

        use_asymp = z_p > 5.0
        q = torch.sigmoid(-z_p)
        one_minus_gamma = 1.0 - gamma
        corr = (
            1.0
            + 0.5 * one_minus_gamma * q
            + (one_minus_gamma * (2.0 - gamma) / 6.0) * (q * q)
        )
        log1m_f_asymp = torch.log(gamma) + log1m_p_parent + torch.log(corr.clamp_min(1e-6))

        small_a = (~use_asymp) & (log_f > -1e-3)
        safe_a = torch.where(small_a, log_f, torch.full_like(log_f, -1e-2))
        log1m_f_small_a = torch.log((-safe_a).clamp_min(1e-30)) + torch.log(
            (1.0 + 0.5 * safe_a + (safe_a * safe_a) / 6.0).clamp_min(1e-6)
        )

        safe_log_f_direct = torch.where(use_asymp | small_a, torch.full_like(log_f, -1.0), log_f)
        log1m_f_direct = torch.log((1.0 - torch.exp(safe_log_f_direct)).clamp_min(1e-30))

        log1m_f = torch.where(use_asymp, log1m_f_asymp, torch.where(small_a, log1m_f_small_a, log1m_f_direct))
    else:
        raise ValueError(
            f"Unsupported conditional_hierarchy_mode: {mode!r} (expected 'hard_product' or 'power_product')"
        )

    log_pf = log_p + log_f
    term_b = log_p + log1m_f
    m = torch.maximum(log1m_p, term_b)
    log1m_pf = m + torch.log(torch.exp(log1m_p - m) + torch.exp(term_b - m))
    gated_logits = log_pf - log1m_pf
    return torch.where(valid_parent_mask.unsqueeze(0), gated_logits, z)


class TreeLabelEmbeddingEncoder(nn.Module):
    """Top-down tree-propagated label node embeddings for the 4-level EC prefix tree.

    Maintains a learnable local residual ``node_delta[level]`` and scalar bias
    ``node_bias[level]`` per node, and builds level embeddings top-down using
    pre-registered GPU ``safe_parent_index`` buffers with zero Python node loops:

      - ``E["ec1"] = LayerNorm(node_delta["ec1"])``
      - ``E[level] = LayerNorm(node_delta[level] + gate[level] * Prop[level](E[parent][parent_idx]))``

    When ``use_tree_propagation=False`` (ablation mode), each level uses flat
    independent label embeddings ``LayerNorm(node_delta[level])`` with no unused
    parameters (DDP ``find_unused_parameters=False`` safe).
    """

    def __init__(
        self,
        num_classes: dict[str, int],
        label_embed_dim: int = 256,
        parent_child_maps: dict[str, list[tuple[int, int]]] | None = None,
        prop_gate_init: float = 0.5,
        use_tree_propagation: bool = True,
    ):
        super().__init__()
        self.label_embed_dim = int(label_embed_dim)
        if self.label_embed_dim <= 0:
            raise ValueError(f"label_embed_dim must be positive, got {label_embed_dim}")
        self.use_tree_propagation = bool(use_tree_propagation)
        parent_child_maps = parent_child_maps or {}

        self.node_delta = nn.ParameterDict()
        self.node_bias = nn.ParameterDict()
        self.level_norms = nn.ModuleDict()
        self.propagators = nn.ModuleDict()
        self.prop_gates = nn.ParameterDict()

        for level in EC_LEVELS:
            c_l = int(num_classes[level])
            delta = nn.Parameter(torch.empty(c_l, self.label_embed_dim))
            nn.init.normal_(delta, mean=0.0, std=0.5)
            self.node_delta[level] = delta
            self.node_bias[level] = nn.Parameter(torch.zeros(c_l))
            self.level_norms[level] = nn.LayerNorm(self.label_embed_dim)

            parent_level = PARENT_LEVEL.get(level)
            if self.use_tree_propagation and parent_level is not None:
                self.propagators[level] = nn.Sequential(
                    nn.Linear(self.label_embed_dim, self.label_embed_dim),
                    nn.GELU(),
                    nn.Linear(self.label_embed_dim, self.label_embed_dim),
                )
                self.prop_gates[level] = nn.Parameter(
                    torch.full((self.label_embed_dim,), float(prop_gate_init))
                )
                parent_index = torch.full((c_l,), -1, dtype=torch.long)
                n_parent = int(num_classes[parent_level])
                for parent, child in parent_child_maps.get(f"{parent_level}_to_{level}", []):
                    p_i, c_i = int(parent), int(child)
                    if 0 <= c_i < c_l and 0 <= p_i < n_parent:
                        parent_index[c_i] = p_i
                self.register_buffer(f"{level}_parent_index", parent_index)
                self.register_buffer(f"{level}_safe_parent_index", parent_index.clamp_min(0))
                self.register_buffer(f"{level}_valid_parent_mask", parent_index >= 0)

    def forward(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        embeddings: dict[str, torch.Tensor] = {}
        biases: dict[str, torch.Tensor] = {}

        embeddings["ec1"] = self.level_norms["ec1"](self.node_delta["ec1"])
        biases["ec1"] = self.node_bias["ec1"]

        for level in ("ec2", "ec3", "ec4"):
            if self.use_tree_propagation:
                parent_level = PARENT_LEVEL[level]
                safe_parent_index = getattr(self, f"{level}_safe_parent_index")
                valid_parent_mask = getattr(self, f"{level}_valid_parent_mask")
                parent_emb = embeddings[parent_level].index_select(0, safe_parent_index)
                propagated = self.propagators[level](parent_emb) * self.prop_gates[level].unsqueeze(0)
                propagated = propagated * valid_parent_mask.unsqueeze(-1).to(dtype=propagated.dtype)
                embeddings[level] = self.level_norms[level](self.node_delta[level] + propagated)
            else:
                embeddings[level] = self.level_norms[level](self.node_delta[level])
            biases[level] = self.node_bias[level]

        return embeddings, biases


class TreeConditionalReactionHead(nn.Module):
    """CaTree Module 3 — Reaction-to-Substrate EC Tree.

    Fused Conditional Cascaded Chain Decomposition + Dual-Prototype Cosine Matching Head.

    Combines:
      1. ``TreeLabelEmbeddingEncoder`` top-down tree node vectors ``E[ec1..ec4]``.
      2. Tree-vector parent context modulation (normalized probability-weighted sum
         over ``E[parent_level]`` injected via gated FiLM).
      3. Multi-prototype query cosine matching in FP32 with smooth ``logsumexp``
         aggregation across ``M`` prototypes (naturally supporting multi-functional enzymes).
      4. Exact FP32 log-space chain probability coupling (``hard_product`` /
         ``power_product``) with controllable ``parent_grad_scale``.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_classes: dict[str, int],
        dropout: float = 0.3,
        label_embed_dim: int = 256,
        num_query_prototypes: int = 4,
        query_proto_temp: float = 8.0,
        logit_scale_init: float = 10.0,
        use_tree_label_propagation: bool = True,
        use_hierarchical_reaction_conditioning: bool = True,
        hierarchical_reaction_conditioning_mode: str = "film_residual",
        hierarchical_reaction_gate_init: float = 0.1,
        parent_context_topk: int = 8,
        parent_context_power: float = 2.0,
        parent_grad_scale: float = 0.2,
        use_conditional_hierarchy: bool = True,
        conditional_hierarchy_mode: str = "hard_product",
        conditional_hierarchy_power: float | dict[str, float] = 1.0,
        learnable_hierarchy_power: bool = False,
        parent_child_maps: dict[str, list[tuple[int, int]]] | None = None,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.label_embed_dim = int(label_embed_dim)
        self.num_query_prototypes = int(num_query_prototypes)
        self.query_proto_temp = float(query_proto_temp)
        if self.num_query_prototypes <= 0:
            raise ValueError(f"num_query_prototypes must be positive, got {num_query_prototypes}")
        if self.query_proto_temp <= 0.0:
            raise ValueError(f"query_proto_temp must be positive, got {query_proto_temp}")

        self.use_hierarchical_reaction_conditioning = bool(use_hierarchical_reaction_conditioning)
        conditioning_mode = str(hierarchical_reaction_conditioning_mode).strip().lower()
        if conditioning_mode not in {"film_residual", "concat"}:
            raise ValueError(
                "TreeConditionalReactionHead hierarchical_reaction_conditioning_mode "
                f"must be 'film_residual' or 'concat', got {hierarchical_reaction_conditioning_mode!r}"
            )
        self.hierarchical_reaction_conditioning_mode = conditioning_mode
        self.parent_context_topk = max(int(parent_context_topk), 0)
        self.parent_context_power = float(parent_context_power)
        if self.parent_context_power <= 0.0:
            raise ValueError(f"parent_context_power must be positive, got {parent_context_power}")
        self.parent_grad_scale = float(parent_grad_scale)
        if not 0.0 <= self.parent_grad_scale <= 1.0:
            raise ValueError(f"parent_grad_scale must be in [0.0, 1.0], got {parent_grad_scale}")

        self.use_conditional_hierarchy = bool(use_conditional_hierarchy and parent_child_maps)
        conditional_mode = str(conditional_hierarchy_mode).strip().lower()
        if conditional_mode not in {"hard_product", "power_product"}:
            raise ValueError(
                "conditional_hierarchy_mode must be 'hard_product' or 'power_product'"
            )
        self.conditional_hierarchy_mode = conditional_mode
        self.learnable_hierarchy_power = bool(learnable_hierarchy_power)
        level_powers = _parse_level_powers(conditional_hierarchy_power)

        parent_child_maps = parent_child_maps or {}
        self.tree_encoder = TreeLabelEmbeddingEncoder(
            num_classes=num_classes,
            label_embed_dim=self.label_embed_dim,
            parent_child_maps=parent_child_maps,
            use_tree_propagation=use_tree_label_propagation,
        )

        self.reaction_context = nn.ModuleDict()
        self.film_modulators = nn.ModuleDict()
        self.reaction_residual_gates = nn.ModuleDict()
        self.film_norms = nn.ModuleDict()
        self.query_projs = nn.ModuleDict()
        self.logit_scale = nn.ParameterDict()
        self.conditional_hierarchy_power_logits = nn.ParameterDict()

        gate_init = min(max(float(hierarchical_reaction_gate_init), 1e-4), 1.0 - 1e-4)
        scale_init = min(max(float(logit_scale_init), 1.0), 30.0)

        for level in EC_LEVELS:
            head_input_dim = self.hidden_dim
            parent_level = PARENT_LEVEL.get(level)
            if self.use_hierarchical_reaction_conditioning and parent_level is not None:
                self.reaction_context[level] = nn.Sequential(
                    nn.Linear(self.label_embed_dim, self.hidden_dim),
                    nn.LayerNorm(self.hidden_dim),
                    nn.GELU(),
                )
                if self.hierarchical_reaction_conditioning_mode == "concat":
                    head_input_dim += self.hidden_dim
                else:
                    self.film_modulators[level] = nn.Linear(self.hidden_dim * 2, self.hidden_dim * 2)
                    nn.init.zeros_(self.film_modulators[level].weight)
                    nn.init.zeros_(self.film_modulators[level].bias)
                    self.reaction_residual_gates[level] = nn.Linear(self.hidden_dim * 2, 1)
                    nn.init.zeros_(self.reaction_residual_gates[level].weight)
                    nn.init.constant_(
                        self.reaction_residual_gates[level].bias,
                        math.log(gate_init / (1.0 - gate_init)),
                    )
                    self.film_norms[level] = nn.LayerNorm(self.hidden_dim)

            self.query_projs[level] = nn.Sequential(
                nn.Linear(head_input_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, self.num_query_prototypes * self.label_embed_dim),
            )
            self.logit_scale[level] = nn.Parameter(torch.tensor(scale_init, dtype=torch.float32))

            if self.use_conditional_hierarchy and parent_level is not None:
                c_l = int(num_classes[level])
                n_parent = int(num_classes[parent_level])
                parent_index = torch.full((c_l,), -1, dtype=torch.long)
                for parent, child in parent_child_maps.get(f"{parent_level}_to_{level}", []):
                    p_i, c_i = int(parent), int(child)
                    if 0 <= c_i < c_l and 0 <= p_i < n_parent:
                        parent_index[c_i] = p_i
                self.register_buffer(f"{level}_parent_index", parent_index)
                self.register_buffer(f"{level}_safe_parent_index", parent_index.clamp_min(0))
                self.register_buffer(f"{level}_valid_parent_mask", parent_index >= 0)

                if self.conditional_hierarchy_mode == "power_product":
                    init_p = level_powers[level]
                    if self.learnable_hierarchy_power:
                        p_clamped = min(max(init_p, 1e-3), 1.0 - 1e-3)
                        self.conditional_hierarchy_power_logits[level] = nn.Parameter(
                            torch.tensor(math.log(p_clamped / (1.0 - p_clamped)), dtype=torch.float32)
                        )
                    else:
                        self.register_buffer(
                            f"{level}_hierarchy_power",
                            torch.tensor(init_p, dtype=torch.float32),
                        )

    def forward(
        self,
        protein_repr: torch.Tensor,
        level_reprs: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, object]:
        output: dict[str, object] = {}
        conditional_logits: dict[str, torch.Tensor] = {}
        reaction_conditioning_gates: dict[str, torch.Tensor] = {}
        conditional_hierarchy_powers: dict[str, torch.Tensor] = {}

        tree_embeddings, tree_biases = self.tree_encoder()

        for level in EC_LEVELS:
            base_repr = (
                level_reprs[level]
                if (level_reprs is not None and level in level_reprs)
                else protein_repr
            )
            head_input = base_repr
            parent_level = PARENT_LEVEL.get(level)
            coupled_parent_logits: torch.Tensor | None = None

            if parent_level is not None:
                parent_logits = output[parent_level]
                coupled_parent_logits = _scale_parent_gradient(parent_logits, self.parent_grad_scale)
                if self.use_hierarchical_reaction_conditioning:
                    # Sparse Top-K power-sharpened parent context in FP32 to prevent
                    # ASL-clipped negative parent probabilities from drowning positive signal.
                    parent_logits_f = coupled_parent_logits.float()
                    parent_tree_emb = tree_embeddings[parent_level].float()
                    n_parent_cls = parent_logits_f.size(1)
                    if 0 < self.parent_context_topk < n_parent_cls:
                        top_vals, top_idx = torch.topk(parent_logits_f, k=self.parent_context_topk, dim=-1)
                        top_w = torch.sigmoid(top_vals).pow(self.parent_context_power)
                        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                        top_emb = parent_tree_emb.index_select(0, top_idx.reshape(-1)).view(
                            parent_logits_f.size(0), self.parent_context_topk, self.label_embed_dim
                        )
                        parent_ctx_f = (top_w.unsqueeze(-1) * top_emb).sum(dim=1)
                    else:
                        p_parent = torch.sigmoid(parent_logits_f).pow(self.parent_context_power)
                        parent_ctx_f = (p_parent @ parent_tree_emb) / p_parent.sum(
                            dim=-1, keepdim=True
                        ).clamp_min(1e-6)
                    reaction_context = self.reaction_context[level](
                        parent_ctx_f.to(dtype=base_repr.dtype)
                    )
                    if self.hierarchical_reaction_conditioning_mode == "concat":
                        head_input = torch.cat([head_input, reaction_context], dim=-1)
                    else:
                        pair = torch.cat([base_repr, reaction_context], dim=-1)
                        scale, shift = self.film_modulators[level](pair).chunk(2, dim=-1)
                        reaction_gate = torch.sigmoid(self.reaction_residual_gates[level](pair))
                        head_input = self.film_norms[level](
                            base_repr + reaction_gate * (base_repr * torch.tanh(scale) + shift)
                        )
                        reaction_conditioning_gates[level] = reaction_gate

            # Multi-prototype query matching in FP32
            batch_size = head_input.size(0)
            queries = self.query_projs[level](head_input).view(
                batch_size, self.num_query_prototypes, self.label_embed_dim
            )
            q_norm = F.normalize(queries.float(), p=2, dim=-1, eps=1e-6)
            e_norm = F.normalize(tree_embeddings[level].float(), p=2, dim=-1, eps=1e-6)
            sim = torch.matmul(q_norm, e_norm.transpose(0, 1))  # [B, M, C_l]

            if self.num_query_prototypes == 1:
                agg_sim = sim.squeeze(1)
            else:
                scaled_sim = sim * self.query_proto_temp
                max_sim = scaled_sim.max(dim=1, keepdim=True).values
                agg_sim = (
                    max_sim.squeeze(1)
                    + torch.log(torch.exp(scaled_sim - max_sim).sum(dim=1).clamp_min(1e-30))
                ) / self.query_proto_temp

            logit_scale = self.logit_scale[level].float().clamp(1.0, 30.0)
            raw_cond_logits = agg_sim * logit_scale + tree_biases[level].float().unsqueeze(0)

            if self.use_conditional_hierarchy and parent_level is not None and coupled_parent_logits is not None:
                safe_parent_index = getattr(self, f"{level}_safe_parent_index")
                valid_parent_mask = getattr(self, f"{level}_valid_parent_mask")
                hierarchy_power = None
                if self.conditional_hierarchy_mode == "power_product":
                    if self.learnable_hierarchy_power:
                        hierarchy_power = 1e-4 + (1.0 - 1e-4) * torch.sigmoid(
                            self.conditional_hierarchy_power_logits[level].float()
                        )
                    else:
                        hierarchy_power = getattr(self, f"{level}_hierarchy_power")
                    conditional_hierarchy_powers[level] = hierarchy_power

                output[level] = _exact_conditional_hierarchy_logits(
                    raw_cond_logits,
                    coupled_parent_logits,
                    safe_parent_index,
                    valid_parent_mask,
                    mode=self.conditional_hierarchy_mode,
                    hierarchy_power=hierarchy_power,
                )
                conditional_logits[level] = raw_cond_logits
            else:
                output[level] = raw_cond_logits

        if conditional_logits:
            output["conditional_logits"] = conditional_logits
        if reaction_conditioning_gates:
            output["hierarchical_reaction_conditioning_gates"] = reaction_conditioning_gates
        if conditional_hierarchy_powers:
            output["conditional_hierarchy_powers"] = conditional_hierarchy_powers
        return output


class ResidueMicroenvironmentEncoding(nn.Module):
    """Aggregate multi-scale residue states with learned per-residue softmax layer weights."""

    def __init__(self, hidden_dim: int, dropout: float = 0.0, use_gelu: bool = True):
        super().__init__()
        mid_dim = max(hidden_dim // 4, 32) if use_gelu else max(hidden_dim // 2, 1)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, mid_dim),
            nn.GELU() if use_gelu else nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, 1),
        )

    def forward(self, layer_outputs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if not layer_outputs:
            raise ValueError("layer_outputs must not be empty")
        if len(layer_outputs) == 1:
            weights = torch.ones(
                (layer_outputs[0].size(0), 1),
                dtype=layer_outputs[0].dtype,
                device=layer_outputs[0].device,
            )
            return layer_outputs[0], weights
        stacked = torch.stack(layer_outputs, dim=1)  # [N, L, D]
        scores = self.gate(stacked).squeeze(-1)  # [N, L]
        weights = torch.softmax(scores.float(), dim=1).to(dtype=stacked.dtype)
        return (stacked * weights.unsqueeze(-1)).sum(dim=1), weights


class CaTree(nn.Module):
    """CaTree: Coupling 3D Catalytic Microenvironments with Conditional EC Hierarchy.

    Three coupled architectural modules:
      1. Sequence Conservation and Pocket-Structure Encoding (`input_proj`, `node_geom_proj`, `edge_encoder`)
      2. Catalytic Microenvironment Aggregation (`backbone`, `pooling`, `global_esm_proj`, `contrastive_proj`)
      3. Reaction-to-Substrate EC Tree (`hierarchical_reaction_conditioning`)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: dict[str, int],
        num_layers: int = 4,
        heads: int = 8,
        dropout: float = 0.25,
        use_gnn: bool = True,
        use_edge_encoder: bool = True,
        edge_rbf_dim: int = 16,
        edge_hidden_dim: int | None = 64,
        edge_cutoff: float = 10.0,
        use_edge_cosine_cutoff: bool = True,
        use_edge_inv_distance: bool = True,
        use_edge_seq_sep: bool = False,
        use_node_contact_degree: bool = False,
        node_contact_gate_init: float = 0.1,
        norm_type: str = "layernorm",
        pre_norm: bool = True,
        use_ffn: bool = True,
        ffn_ratio: float = 1.5,
        layer_scale_init: float | None = 0.2,
        add_self_loops: bool = False,
        drop_path_rate: float = 0.0,
        edge_drop_rate: float = 0.0,
        input_dropout: float = 0.1,
        use_input_prenorm: bool = False,
        use_residue_microenvironment_encoding: bool = True,
        include_input_in_microenvironment: bool = True,
        pooling_type: str = "multi_head",
        pool_heads: int = 8,
        include_mean_pool: bool = True,
        include_max_pool: bool = False,
        use_level_specific_readout: bool = True,
        residual_mean_fusion: bool = False,
        attn_pool_gate_init: float = 0.1,
        level_delta_pre_norm: bool = True,
        use_global_esm_residual: bool = True,
        use_tree_label_propagation: bool = True,
        use_hierarchical_reaction_conditioning: bool = True,
        hierarchical_reaction_conditioning_mode: str = "film_residual",
        hierarchical_reaction_gate_init: float = 0.1,
        parent_context_topk: int = 8,
        parent_context_power: float = 2.0,
        use_conditional_hierarchy: bool = True,
        conditional_hierarchy_mode: str = "hard_product",
        label_embed_dim: int = 256,
        num_query_prototypes: int = 4,
        query_proto_temp: float = 8.0,
        logit_scale_init: float = 10.0,
        parent_grad_scale: float = 0.2,
        conditional_hierarchy_power: float | dict[str, float] = 1.0,
        learnable_hierarchy_power: bool = False,
        use_contrastive_head: bool = False,
        contrastive_dim: int = 256,
        parent_child_maps: dict[str, list[tuple[int, int]]] | None = None,
    ):
        super().__init__()
        self.use_gnn = bool(use_gnn)
        self.use_edge_encoder = bool(use_edge_encoder and self.use_gnn)
        self.use_node_contact_degree = bool(use_node_contact_degree and self.use_gnn)
        self.use_input_prenorm = bool(use_input_prenorm)
        self.edge_cutoff = float(edge_cutoff)
        self.include_input_in_microenvironment = bool(include_input_in_microenvironment)
        self.pooling_type = str(pooling_type).strip().lower()
        self.use_global_esm_residual = bool(use_global_esm_residual)
        self.use_contrastive_head = bool(use_contrastive_head)

        # Module 1: Sequence Conservation and Pocket-Structure Encoding
        input_layers: list[nn.Module] = []
        if self.use_input_prenorm:
            # Normalize raw ESM-3 channels (which can contain extreme outlier dimensions)
            # before linear projection.
            input_layers.append(nn.LayerNorm(input_dim))
        input_layers.extend(
            [
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU() if pre_norm else nn.PReLU(),
                nn.Dropout(float(input_dropout)) if float(input_dropout) > 0.0 else nn.Identity(),
            ]
        )
        self.input_proj = nn.Sequential(*input_layers)

        if self.use_node_contact_degree:
            self.node_geom_proj: nn.Module | None = nn.Sequential(
                nn.Linear(NODE_CONTACT_DIM, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.node_geom_gate: nn.Parameter | None = nn.Parameter(
                torch.full((hidden_dim,), float(node_contact_gate_init))
            )
        else:
            self.node_geom_proj = None
            self.node_geom_gate = None

        if self.use_gnn:
            if self.use_edge_encoder:
                self.edge_encoder: nn.Module | None = RBFEdgeEncoder(
                    edge_rbf_dim,
                    cutoff=edge_cutoff,
                    extra_dim=1,
                    hidden_dim=edge_hidden_dim,
                    use_cosine_cutoff=use_edge_cosine_cutoff,
                    use_inv_distance=use_edge_inv_distance,
                    use_seq_sep=use_edge_seq_sep,
                )
                backbone_edge_dim: int | None = self.edge_encoder.out_dim
            else:
                self.edge_encoder = None
                backbone_edge_dim = None

            # Module 2: Catalytic Microenvironment Aggregation (3D Contact-Graph GNN + Readout)
            self.backbone: nn.Module | None = ResidualGATBackbone(
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                heads=heads,
                edge_dim=backbone_edge_dim,
                dropout=dropout,
                norm_type=norm_type,
                pre_norm=pre_norm,
                use_ffn=use_ffn,
                ffn_ratio=ffn_ratio,
                layer_scale_init=layer_scale_init,
                add_self_loops=add_self_loops,
                drop_path_rate=drop_path_rate,
                edge_drop_rate=edge_drop_rate,
            )
            self.residue_microenvironment_encoding: nn.Module | None = (
                ResidueMicroenvironmentEncoding(hidden_dim, dropout=dropout, use_gelu=pre_norm)
                if use_residue_microenvironment_encoding
                else None
            )
        else:
            self.edge_encoder = None
            self.backbone = None
            self.residue_microenvironment_encoding = None

        if self.pooling_type in {"multi_head", "multihead", "mha"}:
            self.pooling: nn.Module = MultiHeadAttentionPool(
                hidden_dim,
                num_heads=int(pool_heads),
                dropout=dropout,
                include_mean_pool=include_mean_pool,
                include_max_pool=include_max_pool,
                level_names=EC_LEVELS,
                use_level_specific_readout=use_level_specific_readout,
                residual_mean_fusion=residual_mean_fusion,
                attn_gate_init=attn_pool_gate_init,
                level_delta_pre_norm=level_delta_pre_norm,
            )
        elif self.pooling_type in {"shared", "single_head"}:
            self.pooling = SharedAttentionPool(hidden_dim, dropout=dropout)
        elif self.pooling_type in {"mean", "global_mean"}:
            self.pooling = GlobalMeanPool(hidden_dim)
        else:
            raise ValueError(
                f"Unsupported model.pooling_type: {pooling_type!r} (expected 'multi_head', 'shared', or 'mean')"
            )

        if self.use_global_esm_residual:
            esm_layers: list[nn.Module] = []
            if self.use_input_prenorm:
                esm_layers.append(nn.LayerNorm(input_dim))
            esm_layers.extend(
                [
                    nn.Linear(input_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            self.global_esm_proj = nn.Sequential(*esm_layers)
            self.global_esm_gate = nn.Parameter(torch.full((hidden_dim,), 0.2))
            self.global_esm_norm = nn.LayerNorm(hidden_dim)
        else:
            self.global_esm_proj = None
            self.global_esm_gate = None
            self.global_esm_norm = None

        if self.use_contrastive_head:
            self.contrastive_proj: nn.Module | None = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, int(contrastive_dim)),
            )
        else:
            self.contrastive_proj = None

        # Module 3: Reaction-to-Substrate EC Tree
        self.hierarchical_reaction_conditioning = TreeConditionalReactionHead(
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
            label_embed_dim=label_embed_dim,
            num_query_prototypes=num_query_prototypes,
            query_proto_temp=query_proto_temp,
            logit_scale_init=logit_scale_init,
            use_tree_label_propagation=use_tree_label_propagation,
            use_hierarchical_reaction_conditioning=use_hierarchical_reaction_conditioning,
            hierarchical_reaction_conditioning_mode=hierarchical_reaction_conditioning_mode,
            hierarchical_reaction_gate_init=hierarchical_reaction_gate_init,
            parent_context_topk=parent_context_topk,
            parent_context_power=parent_context_power,
            parent_grad_scale=float(parent_grad_scale),
            use_conditional_hierarchy=use_conditional_hierarchy,
            conditional_hierarchy_mode=conditional_hierarchy_mode,
            conditional_hierarchy_power=conditional_hierarchy_power,
            learnable_hierarchy_power=learnable_hierarchy_power,
            parent_child_maps=parent_child_maps,
        )

    def forward(self, data) -> dict[str, object]:
        # Cast x directly to active autocast dtype (e.g., BF16) or parameter dtype (FP32)
        if torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_dtype(data.x.device.type)
        else:
            target_dtype = self.input_proj[0].weight.dtype
        raw_x = data.x.to(dtype=target_dtype)
        residue_input = self.input_proj(raw_x)
        raw_batch = getattr(data, "batch", None)
        if raw_batch is None:
            batch = torch.zeros(residue_input.size(0), dtype=torch.long, device=residue_input.device)
            num_graphs: int | None = 1
        else:
            batch = (
                raw_batch.to(device=residue_input.device, dtype=torch.long)
                if (raw_batch.device != residue_input.device or raw_batch.dtype != torch.long)
                else raw_batch
            )
            raw_num_graphs = getattr(data, "num_graphs", None)
            num_graphs = int(raw_num_graphs) if raw_num_graphs is not None else None

        if self.use_gnn and self.backbone is not None:
            edge_index = data.edge_index
            if edge_index.device != residue_input.device or edge_index.dtype != torch.long:
                edge_index = edge_index.to(device=residue_input.device, dtype=torch.long)
            raw_edge_attr = getattr(data, "edge_attr", None)
            if raw_edge_attr is not None and (
                raw_edge_attr.device != residue_input.device or raw_edge_attr.dtype != residue_input.dtype
            ):
                raw_edge_attr = raw_edge_attr.to(device=residue_input.device, dtype=residue_input.dtype)

            if self.node_geom_proj is not None and self.node_geom_gate is not None:
                node_geom = _compute_node_contact_features(
                    residue_input.size(0),
                    edge_index,
                    raw_edge_attr,
                    dtype=residue_input.dtype,
                    device=residue_input.device,
                )
                residue_input = residue_input + self.node_geom_gate * self.node_geom_proj(node_geom)

            if self.edge_encoder is not None and raw_edge_attr is not None:
                edge_attr: torch.Tensor | None = self.edge_encoder(raw_edge_attr, edge_index=edge_index)
            else:
                edge_attr = None

            edge_is_seq = (
                raw_edge_attr[:, 1] > 0.5
                if (raw_edge_attr is not None and raw_edge_attr.dim() == 2 and raw_edge_attr.size(1) >= 2)
                else None
            )

            layer_outputs = self.backbone(
                residue_input,
                edge_index,
                edge_attr,
                batch,
                num_graphs=num_graphs,
                edge_is_seq=edge_is_seq,
            )
            if self.residue_microenvironment_encoding is None:
                residue_repr = layer_outputs[-1]
                layer_weights = None
            else:
                micro_inputs = [residue_input, *layer_outputs] if self.include_input_in_microenvironment else layer_outputs
                residue_repr, layer_weights = self.residue_microenvironment_encoding(micro_inputs)
        else:
            residue_repr = residue_input
            layer_weights = None

        if isinstance(self.pooling, MultiHeadAttentionPool):
            protein_repr, level_reprs, attention_weights = self.pooling(residue_repr, batch)
        else:
            protein_repr, attention_weights = self.pooling(residue_repr, batch)
            level_reprs = None

        if self.use_global_esm_residual and self.global_esm_proj is not None and global_mean_pool is not None:
            global_esm = self.global_esm_proj(global_mean_pool(raw_x, batch))
            esm_skip = global_esm * self.global_esm_gate
            if level_reprs is not None:
                level_reprs = {
                    level: self.global_esm_norm(repr_val + esm_skip)
                    for level, repr_val in level_reprs.items()
                }
            else:
                protein_repr = self.global_esm_norm(protein_repr + esm_skip)

        output = self.hierarchical_reaction_conditioning(protein_repr, level_reprs=level_reprs)
        if self.contrastive_proj is not None:
            output["contrastive_embed"] = F.normalize(
                self.contrastive_proj(protein_repr).float(), p=2, dim=-1, eps=1e-6
            )
        if attention_weights is not None:
            output["attention"] = attention_weights
        if layer_weights is not None:
            output["residue_microenvironment_weights"] = layer_weights
        return output
