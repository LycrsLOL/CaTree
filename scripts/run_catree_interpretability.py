#!/usr/bin/env python3
"""CaTree (7.18M) 5-Pillar Mechanistic Interpretability Evaluation Suite for JCIM.

Implements every protocol, control, counterfactual intervention, and statistical test
specified in Supporting Information Method 1 Section 5 (5.1–5.5 & Table M1.5):
  - 5.1 Zero-shot catalytic/binding site & 6/8 A 3D shell localization
        (8-head pooling attention + class-specific Integrated Gradients on h^(4) & end-to-end x)
  - 5.2 Anti-shortcut controls:
        * Within-protein 4D burial-matched non-catalytic core null model + buried-core-only AUROC
        * Adebayo parameter-randomization sanity check
        * Paired 3D ablation controls (w/o 3D Contact-Graph GNN, w/o 3D Geom & Burial)
  - 5.3 Causal faithfulness & 3D topology counterfactuals:
        * Progressive deletion/insertion curves (AOPC, Comprehensiveness, Sufficiency)
          vs. random (5x MC), bottom-k%, and burial-matched non-catalytic core
        * In silico knock-out of ground-truth Active Sites & 6 A catalytic shells
          vs. exact size- and burial-matched non-catalytic core twins
        * Counterfactual 3D non-covalent edge ablation & distance-permutation
          (pocket non-covalent edges vs. matched background edges; frozen ESM-3 & intact peptide chain)
        * 4-layer 8-head GATv2 edge-attention enrichment by edge type & pocket incidence
  - 5.4 EC hierarchy & dual-prototype mechanistic decomposition:
        * Coarse EC1 (z_c1) vs. fine conditional EC4 (z_c4^cond) attribution shift on dual-annotated enzymes
        * Dual-prototype (M=2) Prototype Specialization Index (PSI) & spatial domain routing on EC4 >= 2
        * Sibling margin (Delta z_sib) uncertainty / error-detection AUROC
        * 256D SupCon embedding hierarchy separation vs. c26_04 & c26_07
  - 5.5 3-seed statistics (Mean +/- Std, ddof=1; two-sided paired Wilcoxon + BH-FDR q < 0.05 +
        rank-biserial r_rb & Cliff's delta), cross-seed attribution reproducibility on shared 438
        ext2025+ext2026 proteins, and criteria-driven 3D PDB structural case studies + PyMOL scripts.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats as sp_stats
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.nn import global_mean_pool

# Ensure repository root is importable
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from catree.config import load_config
from catree.dataloader.ec_labels import LEVELS, parse_ec_list
from catree.dataloader.label_repair import dataset_graph_dir, graph_path_for_row, read_csv_rows
from catree.models.hierarchical_model import _compute_node_contact_features
from catree.training.metrics import apply_top_down_threshold_decode
from catree.training.train import _existing_graph_index, _load_label_maps, _make_model, load_or_create_splits


# =============================================================================
# Utility helpers: Site parsing, statistical tests, BH-FDR, effect sizes
# =============================================================================

def parse_site_positions_0idx(raw: Any, num_nodes: int) -> list[int]:
    """Parse 1-indexed UniProt site strings like '118;209' or '529-537;553' into sorted 0-indexed positions."""
    if raw is None:
        return []
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none", "[]"}:
        return []
    out: set[int] = set()
    for tok in text.replace(",", ";").split(";"):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) == 2 and parts[0].strip().isdigit() and parts[1].strip().isdigit():
                a, b = int(parts[0].strip()) - 1, int(parts[1].strip()) - 1
                if 0 <= a <= b:
                    for pos in range(a, min(b + 1, num_nodes)):
                        out.add(pos)
        elif tok.isdigit():
            pos = int(tok) - 1
            if 0 <= pos < num_nodes:
                out.add(pos)
    return sorted(out)


def is_experimental_pdb(pdb_id: str) -> bool:
    s = (pdb_id or "").strip()
    return bool(s) and not s.upper().startswith("AF-") and s.lower() not in {"nan", "none"}


def paired_wilcoxon_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank test + rank-biserial r_rb + Cliff's delta."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = int(a.size)
    if n < 5:
        return {"n": n, "mean_a": float(np.mean(a)) if n else 0.0, "mean_b": float(np.mean(b)) if n else 0.0,
                "mean_diff": float(np.mean(a - b)) if n else 0.0, "p_value": 1.0, "r_rb": 0.0, "cliffs_delta": 0.0}
    diff = a - b
    nz = diff[diff != 0.0]
    if nz.size < 3:
        pval = 1.0
        r_rb = 0.0
    else:
        res = sp_stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        pval = float(res[1])
        # Rank-biserial correlation: (W+ - W-) / (W+ + W-)
        ranks = sp_stats.rankdata(np.abs(nz))
        w_pos = float(np.sum(ranks[nz > 0]))
        w_neg = float(np.sum(ranks[nz < 0]))
        r_rb = (w_pos - w_neg) / max(w_pos + w_neg, 1e-12)
    # Exact Cliff's delta via sorting O(n log n)
    b_sorted = np.sort(b)
    less = np.searchsorted(b_sorted, a, side="left")
    greater = b_sorted.size - np.searchsorted(b_sorted, a, side="right")
    cliffs = float(np.sum(less) - np.sum(greater)) / float(n * n)
    return {
        "n": n,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "median_a": float(np.median(a)),
        "median_b": float(np.median(b)),
        "mean_diff": float(np.mean(diff)),
        "p_value": pval,
        "r_rb": float(r_rb),
        "cliffs_delta": float(cliffs),
    }


def apply_bh_fdr(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR q-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    ranked = np.asarray(p_values, dtype=np.float64)[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / float(i + 1))
        q[i] = val
        prev = val
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return [float(x) for x in out]


def compute_localization_metrics(scores: np.ndarray, pos_indices: list[int]) -> dict[str, float] | None:
    """Compute AUROC, ER@5%, ER@10%, NormAUPRC (AUPRC / pi), Hit@10, Hit@5% for a single protein."""
    n = int(scores.shape[0])
    if not pos_indices or len(pos_indices) >= n or n < 5:
        return None
    y = np.zeros(n, dtype=np.int32)
    y[pos_indices] = 1
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == n:
        return None
    pi = n_pos / float(n)
    # Tiny deterministic tie-break not needed if continuous; roc_auc handles ties fairly
    auroc = float(roc_auc_score(y, scores))
    auprc = float(average_precision_score(y, scores))
    order = np.argsort(-scores, kind="mergesort")

    k5 = max(1, int(math.floor(0.05 * n)))
    k10 = max(1, int(math.floor(0.10 * n)))
    k_top10 = min(10, n)

    prec5 = float(y[order[:k5]].mean())
    prec10 = float(y[order[:k10]].mean())
    er5 = prec5 / pi
    er10 = prec10 / pi
    hit10 = 1.0 if y[order[:k_top10]].sum() > 0 else 0.0
    hit5p = 1.0 if y[order[:k5]].sum() > 0 else 0.0
    return {
        "auroc": auroc,
        "auprc": auprc,
        "norm_auprc": auprc / pi,
        "er5": er5,
        "er10": er10,
        "hit10": hit10,
        "hit5p": hit5p,
        "pi": pi,
    }


def match_burial_controls(
    burial_feats: np.ndarray,
    target_indices: list[int],
    exclude_indices: set[int],
    rng: np.random.Generator,
) -> list[int]:
    """Greedy 1-to-1 nearest-neighbor matching in standardized 2D (deg_total, deg_close_nonlocal) space
    within the SAME protein among non-excluded background residues.
    """
    n = burial_feats.shape[0]
    avail = [i for i in range(n) if i not in exclude_indices]
    if len(avail) < len(target_indices) or not target_indices:
        return []
    # Standardize (deg_total, deg_close_nonlocal) within this protein
    b2 = burial_feats[:, :2].astype(np.float64)
    mu = b2.mean(axis=0, keepdims=True)
    sd = b2.std(axis=0, keepdims=True) + 1e-6
    z = (b2 - mu) / sd

    avail_arr = np.asarray(avail, dtype=np.int64)
    used = np.zeros(avail_arr.size, dtype=bool)
    matched: list[int] = []
    # Randomize matching order slightly for unbiased tie-breaking
    t_order = list(target_indices)
    rng.shuffle(t_order)
    for t_idx in t_order:
        dists = np.linalg.norm(z[avail_arr] - z[t_idx], axis=1)
        dists[used] = np.inf
        best_j = int(np.argmin(dists))
        used[best_j] = True
        matched.append(int(avail_arr[best_j]))
    return sorted(matched)


def compute_3d_shell(edge_index: np.ndarray, edge_dist: np.ndarray, seed_sites: list[int], radius: float) -> list[int]:
    """Exact 3D C-alpha shell around `seed_sites` using the stored <=10 A contact graph edges."""
    if not seed_sites:
        return []
    shell = set(seed_sites)
    src = edge_index[0]
    dst = edge_index[1]
    mask = (edge_dist <= radius) & np.isin(src, seed_sites)
    for j in dst[mask]:
        shell.add(int(j))
    return sorted(shell)


# =============================================================================
# Data record structure
# =============================================================================

@dataclass
class ProteinRecord:
    uid: str
    split_name: str  # "test", "ext2025", "ext2026"
    graph_path: str
    pdb_id: str
    ec_raw: str
    ec_indices: dict[str, list[int]]
    num_nodes: int
    active_sites: list[int]
    binding_sites: list[int]
    union_sites: list[int]
    shell_6a: list[int]
    shell_8a: list[int]
    # Cached CPU tensors (only populated for proteins needing detailed eval or lightweight)
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    burial: np.ndarray  # [N, 4] float32


# =============================================================================
# Model forward, Dual-View Attribution (Attention + IG), GATv2 Edge Attention,
# and Prototype Extraction
# =============================================================================

def load_catree_model(
    cfg: dict,
    ckpt_path: Path,
    label_maps: dict[str, dict[str, int]],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    device: torch.device,
    *,
    randomize_weights: bool = False,
    rand_seed: int = 999,
) -> torch.nn.Module:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = dict(cfg)
    ckpt_cfg = payload.get("config")
    if isinstance(ckpt_cfg, dict):
        if ckpt_cfg.get("model"):
            model_cfg["model"] = ckpt_cfg["model"]
        if ckpt_cfg.get("graph"):
            model_cfg["graph"] = ckpt_cfg["graph"]
    if randomize_weights:
        torch.manual_seed(rand_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(rand_seed)
    model = _make_model(model_cfg, label_maps, parent_child_maps).to(device)
    if not randomize_weights:
        state_dict = payload.get("model_state_dict", payload)
        model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def forward_single_detailed(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    *,
    extract_gat_attn: bool = False,
) -> dict[str, Any]:
    """Exact FP32 single-protein forward pass returning logits, cond logits, probs,
    pooling attention [N, K], h^(4) [N, D], esm_skip [1, D], prototypes [2, 256],
    prototype cosine sim [2, C_ec4], contrastive_embed [256], and optional 4-layer GATv2 edge attention.
    """
    device = x.device
    raw_x = x.float()
    n = raw_x.size(0)
    batch = torch.zeros(n, dtype=torch.long, device=device)
    residue_input = model.input_proj(raw_x)

    gat_edge_attns: list[tuple[torch.Tensor, torch.Tensor]] = []
    if model.use_gnn and model.backbone is not None:
        ei = edge_index.long()
        ea_raw = edge_attr.float()
        if model.node_geom_proj is not None and model.node_geom_gate is not None:
            node_geom = _compute_node_contact_features(n, ei, ea_raw, dtype=residue_input.dtype, device=device)
            residue_input = residue_input + model.node_geom_gate * model.node_geom_proj(node_geom)
        ea_enc = model.edge_encoder(ea_raw, edge_index=ei) if (model.edge_encoder is not None) else None

        h = residue_input
        bb = model.backbone
        for idx, conv in enumerate(bb.convs):
            norm = bb.norms[idx]
            if bb.pre_norm:
                h_in = bb._apply_norm(norm, h, batch)
                if extract_gat_attn:
                    out_c, (ret_ei, alpha) = conv(h_in, ei, edge_attr=ea_enc, return_attention_weights=True)
                    gat_edge_attns.append((ret_ei.detach().cpu(), alpha.detach().float().cpu()))
                else:
                    out_c = conv(h_in, ei, edge_attr=ea_enc) if ea_enc is not None else conv(h_in, ei)
                out_c = F.gelu(out_c)
                if bb.attn_scales is not None:
                    out_c = out_c * bb.attn_scales[idx]
                h = h + out_c
                if bb.ffns is not None and bb.ffn_norms is not None:
                    ff = bb.ffns[idx](bb.ffn_norms[idx](h))
                    if bb.ffn_scales is not None:
                        ff = ff * bb.ffn_scales[idx]
                    h = h + ff
            else:
                residual = h
                if extract_gat_attn:
                    out_c, (ret_ei, alpha) = conv(h, ei, edge_attr=ea_enc, return_attention_weights=True)
                    gat_edge_attns.append((ret_ei.detach().cpu(), alpha.detach().float().cpu()))
                else:
                    out_c = conv(h, ei, edge_attr=ea_enc) if ea_enc is not None else conv(h, ei)
                out_c = bb._apply_norm(norm, out_c, batch)
                out_c = F.relu(out_c)
                h = residual + out_c
        h4 = h
    else:
        h4 = residue_input

    protein_repr, level_reprs, attn_weights = model.pooling(h4, batch)
    esm_skip = None
    if model.use_global_esm_residual and model.global_esm_proj is not None:
        global_esm = model.global_esm_proj(global_mean_pool(raw_x, batch))
        esm_skip = global_esm * model.global_esm_gate
        protein_repr = model.global_esm_norm(protein_repr + esm_skip)

    head = model.hierarchical_reaction_conditioning
    out = head(protein_repr, level_reprs=level_reprs)

    # Extract EC4 dual prototypes & cosine similarity matrix S_{m,c}
    tree_embs, _ = head.tree_encoder()
    q_ec4 = head.query_projs["ec4"](protein_repr).view(1, head.num_query_prototypes, head.label_embed_dim)
    q_norm = F.normalize(q_ec4.float(), p=2, dim=-1, eps=1e-6).squeeze(0)  # [M, 256]
    e_norm = F.normalize(tree_embs["ec4"].float(), p=2, dim=-1, eps=1e-6)  # [C_ec4, 256]
    proto_sim_ec4 = torch.matmul(q_norm, e_norm.transpose(0, 1))  # [M, C_ec4]

    contrastive_embed = None
    if model.contrastive_proj is not None:
        contrastive_embed = F.normalize(model.contrastive_proj(protein_repr).float(), p=2, dim=-1, eps=1e-6).squeeze(0)

    return {
        "h4": h4,
        "esm_skip": esm_skip,
        "protein_repr": protein_repr,
        "attn_weights": attn_weights.float(),  # [N, K]
        "logits": {lv: out[lv].float().squeeze(0) for lv in LEVELS},
        "probs": {lv: torch.sigmoid(out[lv].float()).squeeze(0) for lv in LEVELS},
        "cond_logits": {
            lv: (out["conditional_logits"][lv].float().squeeze(0)
                 if ("conditional_logits" in out and lv in out["conditional_logits"])
                 else out[lv].float().squeeze(0))
            for lv in LEVELS
        },
        "proto_q_ec4": q_norm,  # [M, 256]
        "proto_sim_ec4": proto_sim_ec4,  # [M, C_ec4]
        "contrastive_embed": contrastive_embed,
        "gat_edge_attns": gat_edge_attns,
    }


def integrated_gradients_h4(
    model: torch.nn.Module,
    h4: torch.Tensor,
    esm_skip: torch.Tensor | None,
    target_level: str,
    target_class: int,
    *,
    use_conditional_logit: bool = False,
    prototype_idx: int | None = None,
    steps: int = 20,
) -> np.ndarray:
    """Exact vectorized m-step Integrated Gradients from target logit (or prototype similarity)
    back to final residue representation h^(4) [N, D], returning L2-norm attribution per residue [N].
    Runs all m=20 steps in ONE batched GPU forward+backward pass (< 2 ms/protein on RTX 5090!).
    """
    device = h4.device
    n, d = h4.shape
    alphas = (torch.arange(steps, device=device, dtype=torch.float32) + 0.5) / float(steps)  # [m]
    h_base = h4.detach().float()
    # [m*N, D]
    h_scaled = (alphas.view(steps, 1, 1) * h_base.unsqueeze(0)).reshape(steps * n, d).detach().requires_grad_(True)
    batch = torch.arange(steps, device=device, dtype=torch.long).repeat_interleave(n)

    protein_repr, level_reprs, _ = model.pooling(h_scaled, batch)
    if esm_skip is not None and model.global_esm_norm is not None:
        esm_rep = esm_skip.detach().float().expand(steps, -1)
        protein_repr = model.global_esm_norm(protein_repr + esm_rep)

    head = model.hierarchical_reaction_conditioning
    if prototype_idx is not None:
        tree_embs, _ = head.tree_encoder()
        q = head.query_projs[target_level](protein_repr).view(steps, head.num_query_prototypes, head.label_embed_dim)
        q_norm = F.normalize(q[:, prototype_idx, :].float(), p=2, dim=-1, eps=1e-6)
        e_vec = F.normalize(tree_embs[target_level][target_class].float(), p=2, dim=-1, eps=1e-6)
        scalar = (q_norm * e_vec.unsqueeze(0)).sum(dim=-1).sum()
    else:
        out = head(protein_repr, level_reprs=level_reprs)
        if use_conditional_logit and "conditional_logits" in out and target_level in out["conditional_logits"]:
            logits = out["conditional_logits"][target_level]
        else:
            logits = out[target_level]
        scalar = logits[:, target_class].sum()

    grads = torch.autograd.grad(scalar, h_scaled, create_graph=False, retain_graph=False)[0]
    avg_grad = grads.view(steps, n, d).mean(dim=0)  # [N, D]
    ig = (h_base * avg_grad).norm(p=2, dim=-1)  # [N]
    return ig.detach().cpu().numpy().astype(np.float64)


def integrated_gradients_input_x(
    model: torch.nn.Module,
    raw_x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    target_level: str,
    target_class: int,
    *,
    steps: int = 20,
) -> np.ndarray:
    """End-to-end m-step Integrated Gradients back to raw ESM-3 input x [N, 1536] through
    all 4 GATv2 layers + pooling + Global ESM-3 residual + Tree head.
    """
    device = raw_x.device
    x0 = raw_x.detach().float()
    n, d = x0.shape
    ei = edge_index.long()
    ea = edge_attr.float()
    batch = torch.zeros(n, dtype=torch.long, device=device)

    # Precompute static geometry tensors once (independent of x scaling)
    node_geom = None
    if model.use_gnn and model.node_geom_proj is not None:
        node_geom = _compute_node_contact_features(n, ei, ea, dtype=torch.float32, device=device)
    ea_enc = model.edge_encoder(ea, edge_index=ei).detach() if (model.use_gnn and model.edge_encoder is not None) else None

    grad_accum = torch.zeros_like(x0)
    # Chunk by 4 steps at a time to balance VRAM and GPU utilization on long proteins (up to 2000 aa)
    chunk = 4 if n <= 1200 else 2
    alphas = (torch.arange(steps, device=device, dtype=torch.float32) + 0.5) / float(steps)

    for s0 in range(0, steps, chunk):
        a_sub = alphas[s0 : s0 + chunk]
        k = int(a_sub.numel())
        x_in = (a_sub.view(k, 1, 1) * x0.unsqueeze(0)).reshape(k * n, d).detach().requires_grad_(True)
        b_vec = torch.arange(k, device=device, dtype=torch.long).repeat_interleave(n)

        res_in = model.input_proj(x_in)
        if model.use_gnn and model.backbone is not None:
            # Tile graph k times
            offsets = (torch.arange(k, device=device, dtype=torch.long) * n).view(k, 1, 1)
            ei_k = (ei.unsqueeze(0) + offsets).permute(1, 0, 2).reshape(2, k * ei.size(1))
            ea_k = ea_enc.repeat(k, 1) if ea_enc is not None else None
            if node_geom is not None and model.node_geom_proj is not None and model.node_geom_gate is not None:
                ng_k = model.node_geom_proj(node_geom).detach().repeat(k, 1)
                res_in = res_in + model.node_geom_gate * ng_k
            h_list = model.backbone(res_in, ei_k, ea_k, b_vec, num_graphs=k)
            h4 = h_list[-1]
        else:
            h4 = res_in

        prot_repr, lvl_reprs, _ = model.pooling(h4, b_vec)
        if model.use_global_esm_residual and model.global_esm_proj is not None:
            esm_skip = model.global_esm_proj(global_mean_pool(x_in, b_vec)) * model.global_esm_gate
            prot_repr = model.global_esm_norm(prot_repr + esm_skip)

        out = model.hierarchical_reaction_conditioning(prot_repr, level_reprs=lvl_reprs)
        scalar = out[target_level][:, target_class].sum()
        g = torch.autograd.grad(scalar, x_in, create_graph=False, retain_graph=False)[0]
        grad_accum += g.view(k, n, d).sum(dim=0)

    avg_grad = grad_accum / float(steps)
    ig = (x0 * avg_grad).norm(p=2, dim=-1)
    return ig.detach().cpu().numpy().astype(np.float64)


@torch.no_grad()
def forward_prob_target(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    target_class: int,
) -> tuple[float, float]:
    """Fast single-protein forward returning (marginal_prob, marginal_logit) for EC4 target_class."""
    out = forward_single_detailed(model, x, edge_index, edge_attr, extract_gat_attn=False)
    return float(out["probs"]["ec4"][target_class].item()), float(out["logits"]["ec4"][target_class].item())


# =============================================================================
# Data loading for one seed
# =============================================================================

def load_seed_records(
    cfg: dict,
    seed: int,
    label_maps: dict[str, dict[str, int]],
    split_name: str,  # "test", "ext2025", "ext2026"
) -> list[ProteinRecord]:
    source_ds = "train" if split_name == "test" else split_name
    csv_path = cfg["datasets"][source_ds]["csv"]
    graph_dir = dataset_graph_dir(cfg, source_ds)
    existing_names, existing_lower_map = _existing_graph_index(graph_dir)

    if split_name == "test":
        wanted_paths = load_or_create_splits(cfg)["test"]
        wanted_set = set(wanted_paths)
    else:
        wanted_paths = []
        wanted_set = None

    rows_by_path: dict[str, dict[str, str]] = {}
    ordered_paths: list[str] = []
    for row in read_csv_rows(csv_path):
        if split_name == "test":
            sp = (row.get("split") or row.get("Split") or "").strip().lower()
            if sp != "test":
                continue
        gp = graph_path_for_row(cfg, source_ds, row, existing_names=existing_names, existing_lower_map=existing_lower_map)
        if gp is None:
            continue
        pstr = str(gp)
        if wanted_set is not None and pstr not in wanted_set:
            continue
        if pstr not in rows_by_path:
            rows_by_path[pstr] = row
            if wanted_set is None:
                ordered_paths.append(pstr)

    final_paths = wanted_paths if wanted_set is not None else ordered_paths
    records: list[ProteinRecord] = []
    for pstr in final_paths:
        row = rows_by_path.get(pstr)
        if row is None:
            continue
        raw = torch.load(pstr, map_location="cpu", weights_only=False)
        x = raw.x  # keep FP16 on CPU to save RAM
        ei = raw.edge_index.long()
        ea = raw.edge_attr.float()
        n = int(x.size(0))

        uid = (row.get("uniprot_id") or row.get("ID") or Path(pstr).stem).strip()
        pdb_id = (row.get("PDB ID") or row.get("pdb_id") or "").strip()
        ec_raw = (row.get("EC") or row.get("ec") or "").strip()
        as_raw = row.get("Active Sites") or row.get("active_sites") or ""
        bs_raw = row.get("Binding Sites") or row.get("Binding sites") or row.get("binding_sites") or ""

        ec_indices: dict[str, list[int]] = {lv: [] for lv in LEVELS}
        for parsed in parse_ec_list(ec_raw):
            for lv in LEVELS:
                lbl = getattr(parsed, lv)
                if lbl is not None and lbl in label_maps[lv]:
                    idx = int(label_maps[lv][lbl])
                    if idx not in ec_indices[lv]:
                        ec_indices[lv].append(idx)

        active = parse_site_positions_0idx(as_raw, n)
        binding = parse_site_positions_0idx(bs_raw, n)
        union = sorted(set(active) | set(binding))

        ei_np = ei.numpy()
        dist_np = ea[:, 0].numpy() if ea.numel() else np.zeros(0, dtype=np.float32)
        shell6 = compute_3d_shell(ei_np, dist_np, active, 6.0) if active else []
        shell8 = compute_3d_shell(ei_np, dist_np, active, 8.0) if active else []

        burial = _compute_node_contact_features(n, ei, ea, dtype=torch.float32, device=torch.device("cpu")).numpy()

        records.append(ProteinRecord(
            uid=uid,
            split_name=split_name,
            graph_path=pstr,
            pdb_id=pdb_id,
            ec_raw=ec_raw,
            ec_indices=ec_indices,
            num_nodes=n,
            active_sites=active,
            binding_sites=binding,
            union_sites=union,
            shell_6a=shell6,
            shell_8a=shell8,
            x=x,
            edge_index=ei,
            edge_attr=ea,
            burial=burial,
        ))
    return records


# =============================================================================
# Per-seed full 5-pillar runner
# =============================================================================

def run_seed(
    seed: int,
    out_dir: Path,
    device: torch.device,
    repo_root: Path,
    c26_root: Path,
    ig_steps: int = 20,
    run_input_ig: bool = True,
) -> dict[str, Any]:
    t_seed0 = time.time()
    rng = np.random.default_rng(20261217 + seed)
    seed_tag = f"seed{seed}"
    print(f"\n{'='*72}\n[SEED {seed}] Starting 5-Pillar Interpretability Evaluation\n{'='*72}", flush=True)

    cfg_path = repo_root / "configs/catree.yaml"
    if not cfg_path.exists():
        cfg_path = repo_root / "configs/catree20261214/catree20261214.yaml"
    cfg = load_config(cfg_path, profile=seed_tag)
    label_maps, parent_child_maps = _load_label_maps(cfg)
    inv_label_maps = {lv: {v: k for k, v in label_maps[lv].items()} for lv in LEVELS}

    # Build sibling map for EC4 under each EC3 parent
    ec3_to_ec4: dict[int, list[int]] = defaultdict(list)
    ec4_to_ec3: dict[int, int] = {}
    for p_i, c_i in parent_child_maps.get("ec3_to_ec4", []):
        ec3_to_ec4[int(p_i)].append(int(c_i))
        ec4_to_ec3[int(c_i)] = int(p_i)

    # Load exact calibrated thresholds from metrics_full/evaluation_test_best.json
    eval_json_path = c26_root / f"full/{seed_tag}/metrics_full/evaluation_test_best.json"
    eval_payload = json.loads(eval_json_path.read_text(encoding="utf-8"))
    thrs = {lv: float(eval_payload["metrics"][f"test_{lv}_threshold_mean"]) for lv in LEVELS}
    print(f"[SEED {seed}] Loaded calibrated thresholds: {thrs}", flush=True)

    # Load all test + ext2025 + ext2026 records
    t0 = time.time()
    test_recs = load_seed_records(cfg, seed, label_maps, "test")
    ext25_recs = load_seed_records(cfg, seed, label_maps, "ext2025")
    ext26_recs = load_seed_records(cfg, seed, label_maps, "ext2026")
    ext_recs = ext25_recs + ext26_recs
    print(
        f"[SEED {seed}] Loaded records in {time.time()-t0:.1f}s: "
        f"test={len(test_recs)} (AS={sum(bool(r.active_sites) for r in test_recs)}, "
        f"BS={sum(bool(r.binding_sites) for r in test_recs)}, "
        f"Union={sum(bool(r.union_sites) for r in test_recs)}, "
        f"Both={sum(bool(r.active_sites and r.binding_sites) for r in test_recs)}), "
        f"ext={len(ext_recs)} (AS={sum(bool(r.active_sites) for r in ext_recs)}, "
        f"BS={sum(bool(r.binding_sites) for r in ext_recs)})",
        flush=True,
    )

    # Load models
    def _resolve_ablation_dir(clean_slug: str, legacy_slug: str) -> Path:
        p_clean = c26_root / f"ablations/{clean_slug}/{seed_tag}"
        return p_clean if p_clean.exists() else (c26_root / f"ablations/{legacy_slug}/{seed_tag}")

    full_ckpt = c26_root / f"full/{seed_tag}/checkpoints/best.pt"
    no_gnn_dir = _resolve_ablation_dir("a01_no_3d_gnn", "c26_01_no_3d_gnn")
    no_gnn_ckpt = no_gnn_dir / "checkpoints/best.pt"
    no_geom_ckpt = _resolve_ablation_dir("a02_no_3d_geom_burial", "c26_02_no_3d_geom_burial") / "checkpoints/best.pt"
    no_hm_ckpt = _resolve_ablation_dir("a04_no_hier_metric_losses", "c26_04_no_hier_metric_losses") / "checkpoints/best.pt"
    no_tc_ckpt = _resolve_ablation_dir("a07_no_tree_coupling", "c26_07_no_tree_coupling") / "checkpoints/best.pt"

    m_full = load_catree_model(cfg, full_ckpt, label_maps, parent_child_maps, device)
    m_rand = load_catree_model(cfg, full_ckpt, label_maps, parent_child_maps, device, randomize_weights=True, rand_seed=999 + seed)
    m_no_gnn = load_catree_model(cfg, no_gnn_ckpt, label_maps, parent_child_maps, device)
    m_no_geom = load_catree_model(cfg, no_geom_ckpt, label_maps, parent_child_maps, device)

    # -------------------------------------------------------------------------
    # STEP A: Full-dataset inference on Test & External (predictions, sibling
    # margin, prototypes, 256D SupCon embeddings, exact top-down decoding)
    # -------------------------------------------------------------------------
    print(f"[SEED {seed}] Step A: Running full inference + decoding on Test & External...", flush=True)
    def run_all_inference(model: torch.nn.Module, recs: list[ProteinRecord]):
        probs_all = {lv: np.zeros((len(recs), len(label_maps[lv])), dtype=np.float32) for lv in LEVELS}
        cond_all = {lv: np.zeros((len(recs), len(label_maps[lv])), dtype=np.float32) for lv in LEVELS}
        proto_q = np.zeros((len(recs), 2, 256), dtype=np.float32)
        proto_sim = np.zeros((len(recs), 2, len(label_maps["ec4"])), dtype=np.float32)
        supcon = np.zeros((len(recs), 256), dtype=np.float32)
        for i, rec in enumerate(recs):
            out = forward_single_detailed(
                model,
                rec.x.to(device),
                rec.edge_index.to(device),
                rec.edge_attr.to(device),
                extract_gat_attn=False,
            )
            for lv in LEVELS:
                probs_all[lv][i] = out["probs"][lv].cpu().numpy()
                cond_all[lv][i] = out["cond_logits"][lv].cpu().numpy()
            proto_q[i] = out["proto_q_ec4"].cpu().numpy()
            proto_sim[i] = out["proto_sim_ec4"].cpu().numpy()
            if out["contrastive_embed"] is not None:
                supcon[i] = out["contrastive_embed"].cpu().numpy()
        preds = apply_top_down_threshold_decode(
            probs_all,
            thrs,
            parent_child_maps,
            fallback_top1_ec1=False,
            fallback_margin_ratio=2.0,
            fallback_min_prob=0.15,
            fallback_min_prob_ratio=0.55,
        )
        return probs_all, cond_all, preds, proto_q, proto_sim, supcon

    test_probs, test_cond, test_preds, test_pq, test_psim, test_supcon = run_all_inference(m_full, test_recs)
    ext_probs, ext_cond, ext_preds, ext_pq, ext_psim, ext_supcon = run_all_inference(m_full, ext_recs)

    # Also get no_gnn EC4 predictions on Test (for Case A screening: CaTree right, w/o 3D GNN wrong!)
    no_gnn_eval_p = no_gnn_dir / "metrics_full/evaluation_test_best.json"
    if no_gnn_eval_p.exists():
        no_gnn_thrs = {lv: float(json.loads(no_gnn_eval_p.read_text())["metrics"][f"test_{lv}_threshold_mean"]) for lv in LEVELS}
    else:
        no_gnn_thrs = thrs
    test_probs_nognn = {lv: np.zeros((len(test_recs), len(label_maps[lv])), dtype=np.float32) for lv in LEVELS}
    for i, rec in enumerate(test_recs):
        out_ng = forward_single_detailed(m_no_gnn, rec.x.to(device), rec.edge_index.to(device), rec.edge_attr.to(device))
        for lv in LEVELS:
            test_probs_nognn[lv][i] = out_ng["probs"][lv].cpu().numpy()
    test_preds_nognn = apply_top_down_threshold_decode(
        test_probs_nognn, no_gnn_thrs, parent_child_maps,
        fallback_top1_ec1=False, fallback_margin_ratio=2.0, fallback_min_prob=0.15, fallback_min_prob_ratio=0.55,
    )

    # -------------------------------------------------------------------------
    # STEP B (Pillars 5.1 & 5.2): Zero-Shot Catalytic/Binding/Shell Localization
    # + Burial-Matched Control + Buried-Core AUROC + Adebayo Random + 3D Ablations
    # -------------------------------------------------------------------------
    print(f"[SEED {seed}] Step B: Pillars 5.1 & 5.2 (Localization + Burial & Ablation Controls)...", flush=True)

    target_defs = ["active", "binding", "union", "shell_6a", "shell_8a"]

    def get_target_list(rec: ProteinRecord, tdef: str) -> list[int]:
        return {
            "active": rec.active_sites,
            "binding": rec.binding_sites,
            "union": rec.union_sites,
            "shell_6a": rec.shell_6a,
            "shell_8a": rec.shell_8a,
        }[tdef]

    def eval_localization_suite(recs: list[ProteinRecord], probs_dict: dict[str, np.ndarray], split_tag: str):
        # Store per-protein metric dicts keyed by (model_view, target_def) -> list[(uid, metric_dict)]
        results_by_key: dict[tuple[str, str], dict[str, dict[str, float]]] = defaultdict(dict)
        # Store burial-matched comparisons: list of (true_mean_score, ctrl_mean_score, true_pct, ctrl_pct, burial_diff)
        burial_cmp: dict[tuple[str, str], list[tuple[float, float, float, float, float]]] = defaultdict(list)
        buried_core_auroc: dict[tuple[str, str], list[float]] = defaultdict(list)
        # Head-wise specialization across K=8 heads on Active & Binding
        head_auroc: dict[str, list[list[float]]] = {"active": [], "binding": [], "union": []}
        # Save per-protein IG_h4 & Attn on external for cross-seed reproducibility
        saved_ext_maps: dict[str, dict[str, list[float]]] = {}
        # Cache full-model ig_h4 & attn per uid for downstream Pillars 5.3–5.5
        cached_attrs: dict[str, dict[str, np.ndarray]] = {}

        for i, rec in enumerate(recs):
            has_any = bool(rec.union_sites)
            if not has_any and split_tag != "ext":
                continue

            x_dev = rec.x.to(device)
            ei_dev = rec.edge_index.to(device)
            ea_dev = rec.edge_attr.to(device)

            # Blind predicted Top-1 EC4 class for zero-shot attribution
            pred_ec4 = int(np.argmax(probs_dict["ec4"][i]))

            # 1. Full CaTree: Attention + IG(h4) + optional IG(input x)
            out_f = forward_single_detailed(m_full, x_dev, ei_dev, ea_dev, extract_gat_attn=False)
            attn_heads = out_f["attn_weights"].cpu().numpy().astype(np.float64)  # [N, 8]
            attn_mean = attn_heads.mean(axis=1)
            attn_max = attn_heads.max(axis=1)
            ig_h4 = integrated_gradients_h4(m_full, out_f["h4"], out_f["esm_skip"], "ec4", pred_ec4, steps=ig_steps)
            views: dict[str, np.ndarray] = {
                "catree_attn": attn_mean,
                "catree_attn_max": attn_max,
                "catree_ig_h4": ig_h4,
            }
            if run_input_ig and has_any:
                ig_x = integrated_gradients_input_x(m_full, x_dev, ei_dev, ea_dev, "ec4", pred_ec4, steps=ig_steps)
                views["catree_ig_x"] = ig_x

            cached_attrs[rec.uid] = {k: v for k, v in views.items()}
            if split_tag == "ext":
                saved_ext_maps[rec.uid] = {
                    "ig_h4": ig_h4.astype(np.float32).tolist(),
                    "attn": attn_mean.astype(np.float32).tolist(),
                }

            if not has_any:
                continue

            # Head-wise specialization on active / binding / union
            for h_tdef in ("active", "binding", "union"):
                tlist = get_target_list(rec, h_tdef)
                if tlist and len(tlist) < rec.num_nodes:
                    y = np.zeros(rec.num_nodes, dtype=np.int32)
                    y[tlist] = 1
                    head_auroc[h_tdef].append([float(roc_auc_score(y, attn_heads[:, h])) for h in range(attn_heads.shape[1])])

            # 2. Adebayo Random-Weight Sanity Check
            out_r = forward_single_detailed(m_rand, x_dev, ei_dev, ea_dev)
            r_pred = int(torch.argmax(out_r["probs"]["ec4"]).item())
            views["rand_attn"] = out_r["attn_weights"].cpu().numpy().mean(axis=1).astype(np.float64)
            views["rand_ig_h4"] = integrated_gradients_h4(m_rand, out_r["h4"], out_r["esm_skip"], "ec4", r_pred, steps=ig_steps)

            # 3. 3D Architecture Ablation Controls (c26_01 w/o 3D GNN & c26_02 w/o 3D Geom & Burial)
            out_ng = forward_single_detailed(m_no_gnn, x_dev, ei_dev, ea_dev)
            ng_pred = int(torch.argmax(out_ng["probs"]["ec4"]).item())
            views["no_3d_gnn_attn"] = out_ng["attn_weights"].cpu().numpy().mean(axis=1).astype(np.float64)
            views["no_3d_gnn_ig_h4"] = integrated_gradients_h4(m_no_gnn, out_ng["h4"], out_ng["esm_skip"], "ec4", ng_pred, steps=ig_steps)

            out_nb = forward_single_detailed(m_no_geom, x_dev, ei_dev, ea_dev)
            nb_pred = int(torch.argmax(out_nb["probs"]["ec4"]).item())
            views["no_geom_burial_attn"] = out_nb["attn_weights"].cpu().numpy().mean(axis=1).astype(np.float64)
            views["no_geom_burial_ig_h4"] = integrated_gradients_h4(m_no_geom, out_nb["h4"], out_nb["esm_skip"], "ec4", nb_pred, steps=ig_steps)

            # 4. Evaluate metrics across all views & target masks
            for tdef in target_defs:
                tlist = get_target_list(rec, tdef)
                if not tlist:
                    continue
                for vname, scores in views.items():
                    m_dict = compute_localization_metrics(scores, tlist)
                    if m_dict is not None:
                        results_by_key[(vname, tdef)][rec.uid] = m_dict

            # 5. Pillar 5.2: Within-protein 4D burial-matched non-catalytic core control
            #    AND Buried-Core-Only AUROC (top 40% most buried residues only!)
            burial_rank_score = rec.burial[:, 0] + rec.burial[:, 1]
            buried_thr = np.quantile(burial_rank_score, 0.60)
            buried_mask = burial_rank_score >= buried_thr

            for tdef in ("active", "binding", "union"):
                tlist = get_target_list(rec, tdef)
                if not tlist:
                    continue
                excl = set(rec.union_sites) | set(rec.shell_6a)
                ctrl = match_burial_controls(rec.burial, tlist, excl, rng)
                if not ctrl:
                    ctrl = match_burial_controls(rec.burial, tlist, set(rec.union_sites), rng)
                if ctrl:
                    b_diff = float(np.mean(rec.burial[tlist, 0]) - np.mean(rec.burial[ctrl, 0]))
                    for vname in ("catree_ig_h4", "catree_attn", "catree_ig_x"):
                        if vname not in views:
                            continue
                        sc = views[vname]
                        # Percentile rank inside protein [0, 1]
                        pct = sp_stats.rankdata(sc) / float(sc.size)
                        burial_cmp[(vname, tdef)].append((
                            float(np.mean(sc[tlist])),
                            float(np.mean(sc[ctrl])),
                            float(np.mean(pct[tlist])),
                            float(np.mean(pct[ctrl])),
                            b_diff,
                        ))
                # Buried-core-only AUROC
                b_idx = np.where(buried_mask)[0]
                t_in_b = [p for p in tlist if buried_mask[p]]
                if t_in_b and len(t_in_b) < b_idx.size:
                    y_b = np.isin(b_idx, t_in_b).astype(np.int32)
                    for vname in ("catree_ig_h4", "catree_attn", "catree_ig_x"):
                        if vname in views:
                            buried_core_auroc[(vname, tdef)].append(float(roc_auc_score(y_b, views[vname][b_idx])))

        # Summarize
        loc_summary: dict[str, Any] = {}
        for (vname, tdef), uid_map in sorted(results_by_key.items()):
            if not uid_map:
                continue
            loc_summary.setdefault(vname, {})[tdef] = {
                "n": len(uid_map),
                **{
                    k: float(np.mean([d[k] for d in uid_map.values()]))
                    for k in ("auroc", "auprc", "norm_auprc", "er5", "er10", "hit10", "hit5p", "pi")
                },
            }

        # Paired ablation statistical comparisons on exact shared UIDs
        ablation_tests: dict[str, Any] = {}
        for tdef in ("active", "binding", "union", "shell_6a"):
            for view_suffix in ("ig_h4", "attn"):
                f_map = results_by_key.get((f"catree_{view_suffix}", tdef), {})
                for cmp_name in ("rand", "no_3d_gnn", "no_geom_burial"):
                    c_map = results_by_key.get((f"{cmp_name}_{view_suffix}", tdef), {})
                    common = sorted(set(f_map) & set(c_map))
                    if len(common) >= 5:
                        ablation_tests[f"catree_vs_{cmp_name}__{view_suffix}__{tdef}__auroc"] = paired_wilcoxon_stats(
                            np.array([f_map[u]["auroc"] for u in common]),
                            np.array([c_map[u]["auroc"] for u in common]),
                        )
                        ablation_tests[f"catree_vs_{cmp_name}__{view_suffix}__{tdef}__er10"] = paired_wilcoxon_stats(
                            np.array([f_map[u]["er10"] for u in common]),
                            np.array([c_map[u]["er10"] for u in common]),
                        )

        # Burial-matched summaries & paired Wilcoxon tests
        burial_summary: dict[str, Any] = {}
        for (vname, tdef), rows in sorted(burial_cmp.items()):
            arr = np.asarray(rows, dtype=np.float64)
            st_raw = paired_wilcoxon_stats(arr[:, 0], arr[:, 1])
            st_pct = paired_wilcoxon_stats(arr[:, 2], arr[:, 3])
            burial_summary[f"{vname}__{tdef}"] = {
                "n": int(arr.shape[0]),
                "mean_burial_deg_diff": float(np.mean(np.abs(arr[:, 4]))),
                "raw_score_test": st_raw,
                "pct_rank_test": st_pct,
                "fold_ratio_raw": float(np.mean(arr[:, 0]) / max(np.mean(arr[:, 1]), 1e-12)),
                "buried_core_only_auroc": float(np.mean(buried_core_auroc.get((vname, tdef), [np.nan]))),
                "buried_core_only_n": len(buried_core_auroc.get((vname, tdef), [])),
            }

        head_summary = {
            tdef: {
                "n": len(mat),
                "per_head_auroc": [float(x) for x in np.mean(np.asarray(mat), axis=0)] if mat else [],
                "best_head_auroc": float(np.max(np.mean(np.asarray(mat), axis=0))) if mat else 0.0,
                "worst_head_auroc": float(np.min(np.mean(np.asarray(mat), axis=0))) if mat else 0.0,
            }
            for tdef, mat in head_auroc.items()
        }

        return loc_summary, ablation_tests, burial_summary, head_summary, cached_attrs, saved_ext_maps, results_by_key

    test_loc, test_abl_tests, test_burial, test_heads, test_attrs, _, test_loc_raw = eval_localization_suite(
        test_recs, test_probs, "test"
    )
    ext_loc, ext_abl_tests, ext_burial, ext_heads, ext_attrs, ext_maps_saved, ext_loc_raw = eval_localization_suite(
        ext_recs, ext_probs, "ext"
    )
    print(
        f"[SEED {seed}] Step B done ({time.time()-t_seed0:.0f}s): "
        f"Test Active IG_h4 AUROC={test_loc['catree_ig_h4']['active']['auroc']:.4f} "
        f"ER@10%={test_loc['catree_ig_h4']['active']['er10']:.2f}x | "
        f"Test Shell6A IG_h4 AUROC={test_loc['catree_ig_h4']['shell_6a']['auroc']:.4f} | "
        f"Ext Active IG_h4 AUROC={ext_loc['catree_ig_h4']['active']['auroc']:.4f}",
        flush=True,
    )

    # Free ablation models temporarily? Keep m_no_gnn / m_no_geom off GPU to save VRAM
    del m_rand, m_no_gnn, m_no_geom
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # STEP C (Pillar 5.3): Causal Faithfulness Perturbations + In Silico Active
    # Site Knock-Out + Counterfactual 3D Edge Intervention + GATv2 Edge Attention
    # -------------------------------------------------------------------------
    print(f"[SEED {seed}] Step C: Pillar 5.3 (Causal Faithfulness, Knock-Out & 3D Edge Counterfactuals)...", flush=True)

    fracs = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
    del_curves: dict[str, list[list[float]]] = {k: [] for k in ("ig_h4", "attn", "random", "bottom_ig", "burial_only")}
    ins_curves: dict[str, list[list[float]]] = {k: [] for k in ("ig_h4", "attn", "random")}

    # Knock-out deltas (delta_prob, delta_logit)
    ko_records: dict[str, list[tuple[float, float]]] = defaultdict(list)
    # 3D Non-covalent edge counterfactual deltas
    edge_cf: dict[str, list[tuple[float, float]]] = defaultdict(list)
    # GATv2 edge attention enrichment ratios per layer & edge type
    gat_enr_by_layer: dict[int, dict[str, list[float]]] = {
        l: defaultdict(list) for l in range(4)
    }

    for i, rec in enumerate(test_recs):
        if not rec.union_sites or rec.uid not in test_attrs:
            continue
        # Evaluate causal perturbations on correctly predicted EC4 enzymes (so baseline P(c) is meaningful!)
        gt_ec4 = rec.ec_indices["ec4"]
        if not gt_ec4:
            continue
        pred_pos = set(np.where(test_preds["ec4"][i] > 0)[0].tolist())
        hit_gt = [c for c in gt_ec4 if c in pred_pos]
        if not hit_gt:
            continue
        target_c = max(hit_gt, key=lambda c: float(test_probs["ec4"][i, c]))

        x_dev = rec.x.to(device).float()
        ei_dev = rec.edge_index.to(device).long()
        ea_dev = rec.edge_attr.to(device).float()
        n = rec.num_nodes
        base_p, base_z = forward_prob_target(m_full, x_dev, ei_dev, ea_dev, target_c)

        ig_sc = test_attrs[rec.uid]["catree_ig_h4"]
        at_sc = test_attrs[rec.uid]["catree_attn"]
        ig_order = np.argsort(-ig_sc, kind="mergesort")
        at_order = np.argsort(-at_sc, kind="mergesort")
        bot_order = np.argsort(ig_sc, kind="mergesort")
        # Burial-only non-catalytic ranking (top burial residues excluding union_sites)
        burial_sc = rec.burial[:, 0] + rec.burial[:, 1]
        burial_noncat = burial_sc.copy()
        burial_noncat[rec.union_sites] = -1e9
        bur_order = np.argsort(-burial_noncat, kind="mergesort")

        # C1. Progressive Deletion (Comprehensiveness) & Insertion (Sufficiency)
        d_ig, d_at, d_rn, d_bt, d_bu = [], [], [], [], []
        s_ig, s_at, s_rn = [], [], []
        for f in fracs:
            k = max(1, int(round(f * n)))
            # Deletion: zero selected residues' features
            for arr, ord_idx in ((d_ig, ig_order[:k]), (d_at, at_order[:k]), (d_bt, bot_order[:k]), (d_bu, bur_order[:k])):
                x_m = x_dev.clone()
                x_m[ord_idx] = 0.0
                p_m, _ = forward_prob_target(m_full, x_m, ei_dev, ea_dev, target_c)
                arr.append(base_p - p_m)
            # Random 5x MC deletion
            rn_drops = []
            for _ in range(5):
                r_idx = rng.choice(n, size=k, replace=False)
                x_m = x_dev.clone()
                x_m[r_idx] = 0.0
                p_m, _ = forward_prob_target(m_full, x_m, ei_dev, ea_dev, target_c)
                rn_drops.append(base_p - p_m)
            d_rn.append(float(np.mean(rn_drops)))

            # Sufficiency (keep ONLY top-k% residues, zero the rest)
            for arr, ord_idx in ((s_ig, ig_order[:k]), (s_at, at_order[:k])):
                x_k = torch.zeros_like(x_dev)
                x_k[ord_idx] = x_dev[ord_idx]
                p_k, _ = forward_prob_target(m_full, x_k, ei_dev, ea_dev, target_c)
                arr.append(base_p - p_k)
            r_idx = rng.choice(n, size=k, replace=False)
            x_k = torch.zeros_like(x_dev)
            x_k[r_idx] = x_dev[r_idx]
            p_k, _ = forward_prob_target(m_full, x_k, ei_dev, ea_dev, target_c)
            s_rn.append(base_p - p_k)

        del_curves["ig_h4"].append(d_ig)
        del_curves["attn"].append(d_at)
        del_curves["random"].append(d_rn)
        del_curves["bottom_ig"].append(d_bt)
        del_curves["burial_only"].append(d_bu)
        ins_curves["ig_h4"].append(s_ig)
        ins_curves["attn"].append(s_at)
        ins_curves["random"].append(s_rn)

        # C2. In Silico Active-Site & 6A Shell Knock-Out vs. Burial-Matched & Random Controls
        if rec.active_sites:
            excl = set(rec.union_sites) | set(rec.shell_6a)
            ctrl_as = match_burial_controls(rec.burial, rec.active_sites, excl, rng)
            if not ctrl_as:
                ctrl_as = match_burial_controls(rec.burial, rec.active_sites, set(rec.union_sites), rng)
            if ctrl_as:
                x_as = x_dev.clone(); x_as[rec.active_sites] = 0.0
                p_as, z_as = forward_prob_target(m_full, x_as, ei_dev, ea_dev, target_c)

                x_cb = x_dev.clone(); x_cb[ctrl_as] = 0.0
                p_cb, z_cb = forward_prob_target(m_full, x_cb, ei_dev, ea_dev, target_c)

                non_as = [u for u in range(n) if u not in set(rec.union_sites)]
                rn_p, rn_z = [], []
                for _ in range(5):
                    r_pick = rng.choice(non_as, size=len(rec.active_sites), replace=False)
                    x_r = x_dev.clone(); x_r[r_pick] = 0.0
                    pr, zr = forward_prob_target(m_full, x_r, ei_dev, ea_dev, target_c)
                    rn_p.append(base_p - pr); rn_z.append(base_z - zr)

                ko_records["active_true"].append((base_p - p_as, base_z - z_as))
                ko_records["active_burial_ctrl"].append((base_p - p_cb, base_z - z_cb))
                ko_records["active_random_ctrl"].append((float(np.mean(rn_p)), float(np.mean(rn_z))))

            # 6A Shell Knock-Out vs. Size- & Burial-Matched Control
            if rec.shell_6a and len(rec.shell_6a) < n // 2:
                excl6 = set(rec.union_sites) | set(rec.shell_8a)
                ctrl_s6 = match_burial_controls(rec.burial, rec.shell_6a, excl6, rng)
                if not ctrl_s6:
                    ctrl_s6 = match_burial_controls(rec.burial, rec.shell_6a, set(rec.shell_6a), rng)
                if ctrl_s6:
                    x_s6 = x_dev.clone(); x_s6[rec.shell_6a] = 0.0
                    p_s6, z_s6 = forward_prob_target(m_full, x_s6, ei_dev, ea_dev, target_c)
                    x_c6 = x_dev.clone(); x_c6[ctrl_s6] = 0.0
                    p_c6, z_c6 = forward_prob_target(m_full, x_c6, ei_dev, ea_dev, target_c)
                    ko_records["shell6a_true"].append((base_p - p_s6, base_z - z_s6))
                    ko_records["shell6a_burial_ctrl"].append((base_p - p_c6, base_z - z_c6))

            # C3. Counterfactual 3D Non-Covalent Edge Intervention (ESM-3 x FROZEN, peptide chain INTACT!)
            ei_np = rec.edge_index.numpy()
            ea_np = rec.edge_attr.numpy()
            is_noncov = ea_np[:, 1] < 0.5
            pocket_nodes = set(rec.shell_6a) | set(rec.active_sites)
            in_pocket = np.isin(ei_np[0], list(pocket_nodes)) | np.isin(ei_np[1], list(pocket_nodes))
            pocket_nc_idx = np.where(is_noncov & in_pocket)[0]
            bg_nc_idx = np.where(is_noncov & (~in_pocket))[0]
            all_nc_idx = np.where(is_noncov)[0]

            if pocket_nc_idx.size >= 4 and bg_nc_idx.size >= pocket_nc_idx.size:
                # 1) Delete pocket non-covalent edges
                keep_p = np.ones(ei_np.shape[1], dtype=bool)
                keep_p[pocket_nc_idx] = False
                p_dp, z_dp = forward_prob_target(
                    m_full, x_dev, ei_dev[:, keep_p], ea_dev[keep_p], target_c
                )
                # 2) Delete matched-count background non-covalent edges (3x MC)
                bg_dp, bg_dz = [], []
                for _ in range(3):
                    pick_bg = rng.choice(bg_nc_idx, size=pocket_nc_idx.size, replace=False)
                    keep_b = np.ones(ei_np.shape[1], dtype=bool)
                    keep_b[pick_bg] = False
                    pb, zb = forward_prob_target(m_full, x_dev, ei_dev[:, keep_b], ea_dev[keep_b], target_c)
                    bg_dp.append(base_p - pb); bg_dz.append(base_z - zb)

                # 3) Distance-shuffle pocket non-covalent edges vs matched background
                ea_sp = ea_dev.clone()
                perm_p = torch.tensor(rng.permutation(pocket_nc_idx), device=device, dtype=torch.long)
                ea_sp[pocket_nc_idx, 0] = ea_dev[perm_p, 0]
                p_sp, z_sp = forward_prob_target(m_full, x_dev, ei_dev, ea_sp, target_c)

                pick_bg = rng.choice(bg_nc_idx, size=pocket_nc_idx.size, replace=False)
                ea_sb = ea_dev.clone()
                perm_b = torch.tensor(rng.permutation(pick_bg), device=device, dtype=torch.long)
                ea_sb[pick_bg, 0] = ea_dev[perm_b, 0]
                p_sb, z_sb = forward_prob_target(m_full, x_dev, ei_dev, ea_sb, target_c)

                # 4) Delete ALL non-covalent spatial edges (1D peptide chain only!)
                keep_seq = ~is_noncov
                p_1d, z_1d = forward_prob_target(m_full, x_dev, ei_dev[:, keep_seq], ea_dev[keep_seq], target_c)

                edge_cf["del_pocket_nc"].append((base_p - p_dp, base_z - z_dp))
                edge_cf["del_bg_nc_matched"].append((float(np.mean(bg_dp)), float(np.mean(bg_dz))))
                edge_cf["shuf_pocket_dist"].append((base_p - p_sp, base_z - z_sp))
                edge_cf["shuf_bg_dist_matched"].append((base_p - p_sb, base_z - z_sb))
                edge_cf["del_all_nc_1d_only"].append((base_p - p_1d, base_z - z_1d))

            # C4. 4-Layer 8-Head GATv2 Edge-Attention Audit
            out_gat = forward_single_detailed(m_full, x_dev, ei_dev, ea_dev, extract_gat_attn=True)
            for l_idx, (ret_ei, alpha) in enumerate(out_gat["gat_edge_attns"]):
                rei = ret_ei.numpy()
                if rei.shape[1] != ei_np.shape[1]:
                    continue
                alpha_mean = alpha.mean(dim=1).numpy()  # [E], average across 8 GATv2 heads
                dst = rei[1]
                deg = np.bincount(dst, minlength=n).astype(np.float64)
                # Normalized enrichment: alpha_ij * deg(j) (uniform baseline = 1.0x!)
                enr = alpha_mean * deg[dst]

                abs_sep = np.abs(rei[0] - rei[1])
                dist = ea_np[:, 0]
                m_pep = ea_np[:, 1] > 0.5
                m_close_nc = (~m_pep) & (dist < 6.0) & (abs_sep > 2)
                m_long_nc = (~m_pep) & (abs_sep >= 12)
                m_med_nc = (~m_pep) & (~m_close_nc) & (~m_long_nc)
                m_pock_nc = (~m_pep) & in_pocket
                m_bg_nc = (~m_pep) & (~in_pocket)

                for key, mask in (
                    ("peptide", m_pep),
                    ("close_core_nc", m_close_nc),
                    ("long_range_nc", m_long_nc),
                    ("medium_nc", m_med_nc),
                    ("pocket_nc", m_pock_nc),
                    ("bg_nc", m_bg_nc),
                ):
                    if np.any(mask):
                        gat_enr_by_layer[l_idx][key].append(float(np.mean(enr[mask])))

    # Summarize Pillar 5.3
    def summarize_curves(cdict: dict[str, list[list[float]]]):
        out = {}
        for k, mat in cdict.items():
            if not mat:
                continue
            arr = np.asarray(mat, dtype=np.float64)  # [N_prot, len(fracs)]
            aopc = arr.mean(axis=1)
            out[k] = {
                "n": int(arr.shape[0]),
                "fracs": fracs,
                "mean_curve": [float(x) for x in arr.mean(axis=0)],
                "aopc_mean": float(aopc.mean()),
                "aopc_std": float(aopc.std(ddof=1)) if aopc.size > 1 else 0.0,
            }
        return out

    del_summary = summarize_curves(del_curves)
    ins_summary = summarize_curves(ins_curves)
    faith_tests = {}
    if del_curves["ig_h4"]:
        ig_aopc = np.asarray(del_curves["ig_h4"]).mean(axis=1)
        for cmp_k in ("random", "bottom_ig", "burial_only", "attn"):
            cmp_aopc = np.asarray(del_curves[cmp_k]).mean(axis=1)
            faith_tests[f"aopc_ig_vs_{cmp_k}"] = paired_wilcoxon_stats(ig_aopc, cmp_aopc)
    if ko_records["active_true"]:
        ko_t = np.asarray(ko_records["active_true"])
        ko_b = np.asarray(ko_records["active_burial_ctrl"])
        ko_r = np.asarray(ko_records["active_random_ctrl"])
        faith_tests["ko_active_vs_burial_prob"] = paired_wilcoxon_stats(ko_t[:, 0], ko_b[:, 0])
        faith_tests["ko_active_vs_burial_logit"] = paired_wilcoxon_stats(ko_t[:, 1], ko_b[:, 1])
        faith_tests["ko_active_vs_random_prob"] = paired_wilcoxon_stats(ko_t[:, 0], ko_r[:, 0])
    if ko_records["shell6a_true"]:
        s6_t = np.asarray(ko_records["shell6a_true"])
        s6_b = np.asarray(ko_records["shell6a_burial_ctrl"])
        faith_tests["ko_shell6a_vs_burial_prob"] = paired_wilcoxon_stats(s6_t[:, 0], s6_b[:, 0])
        faith_tests["ko_shell6a_vs_burial_logit"] = paired_wilcoxon_stats(s6_t[:, 1], s6_b[:, 1])
    if edge_cf["del_pocket_nc"]:
        dp_p = np.asarray(edge_cf["del_pocket_nc"])
        dp_b = np.asarray(edge_cf["del_bg_nc_matched"])
        sp_p = np.asarray(edge_cf["shuf_pocket_dist"])
        sp_b = np.asarray(edge_cf["shuf_bg_dist_matched"])
        d1d = np.asarray(edge_cf["del_all_nc_1d_only"])
        faith_tests["edge_del_pocket_vs_bg_prob"] = paired_wilcoxon_stats(dp_p[:, 0], dp_b[:, 0])
        faith_tests["edge_del_pocket_vs_bg_logit"] = paired_wilcoxon_stats(dp_p[:, 1], dp_b[:, 1])
        faith_tests["edge_shuf_pocket_vs_bg_prob"] = paired_wilcoxon_stats(sp_p[:, 0], sp_b[:, 0])
        faith_tests["edge_del_all_nc_mean_drop_prob"] = float(d1d[:, 0].mean())
        faith_tests["edge_del_all_nc_mean_drop_logit"] = float(d1d[:, 1].mean())

    gat_summary = {}
    for l_idx in range(4):
        gat_summary[f"layer_{l_idx+1}"] = {
            k: {"n": len(v), "mean_enrichment": float(np.mean(v))} for k, v in gat_enr_by_layer[l_idx].items() if v
        }
        p_v = gat_enr_by_layer[l_idx]["pocket_nc"]
        b_v = gat_enr_by_layer[l_idx]["bg_nc"]
        if len(p_v) == len(b_v) and len(p_v) >= 5:
            gat_summary[f"layer_{l_idx+1}"]["pocket_vs_bg_test"] = paired_wilcoxon_stats(np.asarray(p_v), np.asarray(b_v))

    print(
        f"[SEED {seed}] Step C done ({time.time()-t_seed0:.0f}s): "
        f"AOPC IG={del_summary.get('ig_h4',{}).get('aopc_mean',0):.4f} vs Burial={del_summary.get('burial_only',{}).get('aopc_mean',0):.4f} "
        f"vs Rand={del_summary.get('random',{}).get('aopc_mean',0):.4f}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # STEP D (Pillar 5.4): EC1 vs Conditional EC4 Attribution Shift, Dual-
    # Prototype Specialization, Sibling Margin Calibration & 256D SupCon Geometry
    # -------------------------------------------------------------------------
    print(f"[SEED {seed}] Step D: Pillar 5.4 (EC1-vs-EC4 Shift, Dual-Prototype PSI, Sibling Margin & SupCon)...", flush=True)

    # D1. Coarse EC1 vs. Fine Conditional EC4 Attribution Shift on dual-annotated enzymes
    shift_rows = []
    for i, rec in enumerate(test_recs):
        if not (rec.active_sites and rec.binding_sites):
            continue
        # Ensure non-overlapping pure-binding residues for sharpest biochemical contrast
        pure_bind = sorted(set(rec.binding_sites) - set(rec.active_sites))
        if not pure_bind or not rec.ec_indices["ec1"] or not rec.ec_indices["ec4"]:
            continue
        x_dev = rec.x.to(device)
        ei_dev = rec.edge_index.to(device)
        ea_dev = rec.edge_attr.to(device)
        out_f = forward_single_detailed(m_full, x_dev, ei_dev, ea_dev)
        c1 = max(rec.ec_indices["ec1"], key=lambda c: float(out_f["probs"]["ec1"][c].item()))
        c4 = max(rec.ec_indices["ec4"], key=lambda c: float(out_f["probs"]["ec4"][c].item()))

        ig_ec1 = integrated_gradients_h4(m_full, out_f["h4"], out_f["esm_skip"], "ec1", c1, use_conditional_logit=False, steps=ig_steps)
        ig_ec4_cond = integrated_gradients_h4(m_full, out_f["h4"], out_f["esm_skip"], "ec4", c4, use_conditional_logit=True, steps=ig_steps)

        # Normalize to unit sum per protein so magnitudes across EC1 & EC4 are strictly comparable
        ig1_n = ig_ec1 / max(float(ig_ec1.sum()), 1e-12)
        ig4_n = ig_ec4_cond / max(float(ig_ec4_cond.sum()), 1e-12)

        m1_as = compute_localization_metrics(ig1_n, rec.active_sites)
        m4_as = compute_localization_metrics(ig4_n, rec.active_sites)
        m1_bs = compute_localization_metrics(ig1_n, pure_bind)
        m4_bs = compute_localization_metrics(ig4_n, pure_bind)
        if not (m1_as and m4_as and m1_bs and m4_bs):
            continue

        # Binding-to-(Active+Binding) mean-per-residue share
        a1_as, a1_bs = float(np.mean(ig1_n[rec.active_sites])), float(np.mean(ig1_n[pure_bind]))
        a4_as, a4_bs = float(np.mean(ig4_n[rec.active_sites])), float(np.mean(ig4_n[pure_bind]))
        bind_share_ec1 = a1_bs / max(a1_as + a1_bs, 1e-12)
        bind_share_ec4 = a4_bs / max(a4_as + a4_bs, 1e-12)
        shift_rows.append((
            m1_as["er10"], m4_as["er10"],
            m1_bs["er10"], m4_bs["er10"],
            m1_as["auroc"], m4_as["auroc"],
            m1_bs["auroc"], m4_bs["auroc"],
            bind_share_ec1, bind_share_ec4,
        ))

    shift_summary: dict[str, Any] = {}
    if shift_rows:
        sa = np.asarray(shift_rows, dtype=np.float64)
        shift_summary = {
            "n_dual_annotated": int(sa.shape[0]),
            "active_er10_ec1_vs_ec4cond": paired_wilcoxon_stats(sa[:, 0], sa[:, 1]),
            "binding_er10_ec4cond_vs_ec1": paired_wilcoxon_stats(sa[:, 3], sa[:, 2]),
            "active_auroc_ec1_vs_ec4cond": paired_wilcoxon_stats(sa[:, 4], sa[:, 5]),
            "binding_auroc_ec4cond_vs_ec1": paired_wilcoxon_stats(sa[:, 7], sa[:, 6]),
            "binding_share_ec4cond_vs_ec1": paired_wilcoxon_stats(sa[:, 9], sa[:, 8]),
        }

    # D2. Dual-Prototype (M=2) Functional Specialization on Multi-Functional (EC4 >= 2) vs Single-Function Enzymes
    multi_div, single_div = [], []
    multi_psi, multi_distinct = [], []
    multi_spatial_cos_dist, multi_spatial_jaccard = [], []
    multi_case_details = []

    for i, rec in enumerate(test_recs):
        gt4 = rec.ec_indices["ec4"]
        if not gt4:
            continue
        q0, q1 = test_pq[i, 0], test_pq[i, 1]
        div = float(1.0 - np.dot(q0, q1))
        if len(gt4) == 1:
            single_div.append(div)
        else:
            multi_div.append(div)
            # Pick top-2 distinct ground-truth EC4 functions
            gt4_sorted = sorted(gt4, key=lambda c: float(test_probs["ec4"][i, c]), reverse=True)
            ca, cb = gt4_sorted[0], gt4_sorted[1]
            s = test_psim[i]  # [2, C_ec4]
            d_a = float(s[0, ca] - s[1, ca])
            d_b = float(s[0, cb] - s[1, cb])
            psi = 0.5 * abs(d_a - d_b)
            win_a = 0 if s[0, ca] >= s[1, ca] else 1
            win_b = 0 if s[0, cb] >= s[1, cb] else 1
            distinct = 1.0 if win_a != win_b else 0.0
            multi_psi.append(psi)
            multi_distinct.append(distinct)

            # Spatial residue gradient separation between winning prototypes for ca vs cb
            x_dev = rec.x.to(device)
            ei_dev = rec.edge_index.to(device)
            ea_dev = rec.edge_attr.to(device)
            out_f = forward_single_detailed(m_full, x_dev, ei_dev, ea_dev)
            g_a = integrated_gradients_h4(m_full, out_f["h4"], out_f["esm_skip"], "ec4", ca, prototype_idx=win_a, steps=12)
            g_b = integrated_gradients_h4(m_full, out_f["h4"], out_f["esm_skip"], "ec4", cb, prototype_idx=win_b, steps=12)
            cos_ab = float(np.dot(g_a, g_b) / max(np.linalg.norm(g_a) * np.linalg.norm(g_b), 1e-12))
            k10 = max(1, int(math.floor(0.10 * rec.num_nodes)))
            top_a = set(np.argsort(-g_a)[:k10].tolist())
            top_b = set(np.argsort(-g_b)[:k10].tolist())
            jacc = len(top_a & top_b) / max(len(top_a | top_b), 1)
            multi_spatial_cos_dist.append(1.0 - cos_ab)
            multi_spatial_jaccard.append(jacc)

            # Check if both predicted correctly
            pred_set = set(np.where(test_preds["ec4"][i] > 0)[0].tolist())
            both_hit = (ca in pred_set) and (cb in pred_set)
            multi_case_details.append({
                "uid": rec.uid, "pdb_id": rec.pdb_id, "is_pdb": is_experimental_pdb(rec.pdb_id),
                "ec_raw": rec.ec_raw, "ca": inv_label_maps["ec4"][ca], "cb": inv_label_maps["ec4"][cb],
                "both_hit": both_hit, "distinct_proto": bool(distinct), "psi": psi,
                "proto_div": div, "spatial_cos_dist": 1.0 - cos_ab, "spatial_jacc10": jacc,
                "n_active": len(rec.active_sites), "n_binding": len(rec.binding_sites),
                "s_p0_ca": float(s[0, ca]), "s_p1_ca": float(s[1, ca]),
                "s_p0_cb": float(s[0, cb]), "s_p1_cb": float(s[1, cb]),
            })

    # Mann-Whitney U test: Prototype divergence in multi-functional vs single-function enzymes
    mw_div = sp_stats.mannwhitneyu(multi_div, single_div, alternative="two-sided") if (len(multi_div) >= 5 and len(single_div) >= 5) else None
    proto_summary = {
        "n_multi": len(multi_div),
        "n_single": len(single_div),
        "multi_proto_div_mean": float(np.mean(multi_div)) if multi_div else 0.0,
        "single_proto_div_mean": float(np.mean(single_div)) if single_div else 0.0,
        "div_mannwhitney_p": float(mw_div[1]) if mw_div is not None else 1.0,
        "multi_psi_mean": float(np.mean(multi_psi)) if multi_psi else 0.0,
        "multi_distinct_assignment_rate": float(np.mean(multi_distinct)) if multi_distinct else 0.0,
        "multi_spatial_cos_dist_mean": float(np.mean(multi_spatial_cos_dist)) if multi_spatial_cos_dist else 0.0,
        "multi_spatial_top10_jaccard_mean": float(np.mean(multi_spatial_jaccard)) if multi_spatial_jaccard else 0.0,
    }

    # D3. Sibling Margin Delta z_sib Uncertainty Calibration & Error Detection
    def eval_sibling_margin(recs: list[ProteinRecord], probs_d: dict[str, np.ndarray], cond_d: dict[str, np.ndarray], preds_d: dict[str, np.ndarray]):
        margins_corr, margins_err, margins_oov = [], [], []
        probs_corr, probs_err = [], []
        y_is_correct, s_margin, s_prob = [], [], []
        per_sample = []
        for i, rec in enumerate(recs):
            pred_c4s = np.where(preds_d["ec4"][i] > 0)[0].tolist()
            top_c4 = int(np.argmax(probs_d["ec4"][i])) if not pred_c4s else max(pred_c4s, key=lambda c: float(probs_d["ec4"][i, c]))
            parent_c3 = ec4_to_ec3.get(top_c4, -1)
            sibs = [s for s in ec3_to_ec4.get(parent_c3, []) if s != top_c4]
            if not sibs:
                continue
            z_top = float(cond_d["ec4"][i, top_c4])
            z_best_sib = float(np.max(cond_d["ec4"][i, sibs]))
            delta_sib = z_top - z_best_sib
            p_top = float(probs_d["ec4"][i, top_c4])

            gt4 = set(rec.ec_indices["ec4"])
            if not gt4:
                # OOD unseen EC4 or partial annotation
                margins_oov.append(delta_sib)
                continue
            is_corr = 1 if (top_c4 in gt4) else 0
            y_is_correct.append(is_corr)
            s_margin.append(delta_sib)
            s_prob.append(p_top)
            if is_corr:
                margins_corr.append(delta_sib); probs_corr.append(p_top)
            else:
                margins_err.append(delta_sib); probs_err.append(p_top)
            per_sample.append((rec.uid, is_corr, delta_sib, p_top, top_c4))

        auroc_m = float(roc_auc_score(y_is_correct, s_margin)) if (len(set(y_is_correct)) == 2) else 0.0
        auroc_p = float(roc_auc_score(y_is_correct, s_prob)) if (len(set(y_is_correct)) == 2) else 0.0
        mw = sp_stats.mannwhitneyu(margins_corr, margins_err, alternative="two-sided") if (len(margins_corr) >= 5 and len(margins_err) >= 5) else None
        return {
            "n_eval": len(y_is_correct),
            "n_correct": len(margins_corr),
            "n_error": len(margins_err),
            "n_oov_unseen_ec4": len(margins_oov),
            "margin_correct_mean": float(np.mean(margins_corr)) if margins_corr else 0.0,
            "margin_error_mean": float(np.mean(margins_err)) if margins_err else 0.0,
            "margin_oov_mean": float(np.mean(margins_oov)) if margins_oov else 0.0,
            "error_detection_auroc_sibling_margin": auroc_m,
            "error_detection_auroc_marginal_prob": auroc_p,
            "corr_vs_err_mannwhitney_p": float(mw[1]) if mw is not None else 1.0,
        }, per_sample

    sib_test, sib_test_samples = eval_sibling_margin(test_recs, test_probs, test_cond, test_preds)
    sib_ext, _ = eval_sibling_margin(ext_recs, ext_probs, ext_cond, ext_preds)

    # D4. 256D Contrastive Embedding Space Hierarchical Separation (CaTree vs c26_04 vs c26_07)
    def eval_supcon_geometry(emb: np.ndarray, recs: list[ProteinRecord]) -> dict[str, float]:
        # Normalize rows
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        valid = (norms[:, 0] > 1e-6)
        idx = [i for i, r in enumerate(recs) if valid[i] and len(r.ec_indices["ec4"]) == 1 and len(r.ec_indices["ec3"]) == 1 and len(r.ec_indices["ec1"]) == 1]
        if len(idx) < 50:
            return {"n": len(idx)}
        e = emb[idx] / norms[idx]
        sim = e @ e.T
        ec4 = np.array([recs[i].ec_indices["ec4"][0] for i in idx])
        ec3 = np.array([recs[i].ec_indices["ec3"][0] for i in idx])
        ec1 = np.array([recs[i].ec_indices["ec1"][0] for i in idx])
        triu = np.triu(np.ones_like(sim, dtype=bool), k=1)

        m_same4 = triu & (ec4[:, None] == ec4[None, :])
        m_sib3 = triu & (ec3[:, None] == ec3[None, :]) & (ec4[:, None] != ec4[None, :])
        m_same1 = triu & (ec1[:, None] == ec1[None, :]) & (ec3[:, None] != ec3[None, :])
        m_diff1 = triu & (ec1[:, None] != ec1[None, :])

        s4 = float(sim[m_same4].mean()) if np.any(m_same4) else 0.0
        s3 = float(sim[m_sib3].mean()) if np.any(m_sib3) else 0.0
        s1 = float(sim[m_same1].mean()) if np.any(m_same1) else 0.0
        s0 = float(sim[m_diff1].mean()) if np.any(m_diff1) else 0.0
        return {
            "n": len(idx),
            "same_ec4_cos": s4,
            "sibling_ec3_diff_ec4_cos": s3,
            "same_ec1_diff_ec3_cos": s1,
            "diff_ec1_cos": s0,
            "gap_ec4_vs_sibling": s4 - s3,
            "gap_ec4_vs_diff_ec1": s4 - s0,
        }

    # Extract protein_repr (when contrastive_proj disabled in c26_04) & contrastive_embed (full & c26_07)
    def get_embeds_for_ckpt(ckpt_p: Path, recs: list[ProteinRecord]) -> np.ndarray:
        mdl = load_catree_model(cfg, ckpt_p, label_maps, parent_child_maps, device)
        arr = []
        for rec in recs:
            o = forward_single_detailed(mdl, rec.x.to(device), rec.edge_index.to(device), rec.edge_attr.to(device))
            v = o["contrastive_embed"] if o["contrastive_embed"] is not None else F.normalize(o["protein_repr"].float(), p=2, dim=-1).squeeze(0)
            arr.append(v.cpu().numpy())
        del mdl
        torch.cuda.empty_cache()
        return np.asarray(arr, dtype=np.float32)

    supcon_geom = {
        "catree_test": eval_supcon_geometry(test_supcon, test_recs),
        "catree_ext": eval_supcon_geometry(ext_supcon, ext_recs),
        "no_hier_metric_test": eval_supcon_geometry(get_embeds_for_ckpt(no_hm_ckpt, test_recs), test_recs),
        "no_tree_coupling_test": eval_supcon_geometry(get_embeds_for_ckpt(no_tc_ckpt, test_recs), test_recs),
    }

    # -------------------------------------------------------------------------
    # STEP E (Pillar 5.5): Pre-Registered Criteria-Driven 3D PDB Case Screening
    # -------------------------------------------------------------------------
    print(f"[SEED {seed}] Step E: Screening pre-registered 4-archetype 3D PDB structural case studies...", flush=True)
    cases: dict[str, list[dict[str, Any]]] = {"caseA_3d_rescue": [], "caseB_temporal_ood": [], "caseC_bifunctional": [], "caseD_boundary_error": []}

    # Case A: Low-homology experimental PDB where full CaTree predicts exact EC4 & high Active-Site localization,
    #         while w/o 3D Contact-Graph GNN fails!
    for i, rec in enumerate(test_recs):
        if not (is_experimental_pdb(rec.pdb_id) and rec.active_sites and rec.ec_indices["ec4"]):
            continue
        gt4 = set(rec.ec_indices["ec4"])
        p_full_set = set(np.where(test_preds["ec4"][i] > 0)[0].tolist())
        p_ng_set = set(np.where(test_preds_nognn["ec4"][i] > 0)[0].tolist())
        if p_full_set == gt4 and p_ng_set != gt4:
            loc_m = test_loc_raw.get(("catree_ig_h4", "active"), {}).get(rec.uid)
            if loc_m and loc_m["auroc"] >= 0.85:
                top_c = max(gt4, key=lambda c: float(test_probs["ec4"][i, c]))
                cases["caseA_3d_rescue"].append({
                    "uid": rec.uid, "pdb_id": rec.pdb_id, "ec": rec.ec_raw, "length": rec.num_nodes,
                    "active_sites_1idx": [p + 1 for p in rec.active_sites],
                    "binding_sites_1idx": [p + 1 for p in rec.binding_sites],
                    "catree_ec4_prob": float(test_probs["ec4"][i, top_c]),
                    "no_3d_gnn_ec4_prob": float(test_probs_nognn["ec4"][i, top_c]),
                    "no_3d_gnn_pred": [inv_label_maps["ec4"][c] for c in sorted(p_ng_set)],
                    "ig_active_auroc": loc_m["auroc"], "ig_active_er10": loc_m["er10"], "ig_active_hit10": loc_m["hit10"],
                })
    cases["caseA_3d_rescue"].sort(key=lambda d: (d["ig_active_auroc"], d["catree_ec4_prob"] - d["no_3d_gnn_ec4_prob"]), reverse=True)

    # Case B: Post-2024 Temporal OOD (ext2025/ext2026) with Active/Binding sites & exact EC4 hit
    for i, rec in enumerate(ext_recs):
        if not (rec.active_sites and rec.ec_indices["ec4"]):
            continue
        gt4 = set(rec.ec_indices["ec4"])
        p_full_set = set(np.where(ext_preds["ec4"][i] > 0)[0].tolist())
        if gt4.issubset(p_full_set):
            loc_m = ext_loc_raw.get(("catree_ig_h4", "active"), {}).get(rec.uid)
            if loc_m:
                top_c = max(gt4, key=lambda c: float(ext_probs["ec4"][i, c]))
                cases["caseB_temporal_ood"].append({
                    "uid": rec.uid, "split": rec.split_name, "pdb_id": rec.pdb_id, "is_pdb": is_experimental_pdb(rec.pdb_id),
                    "ec": rec.ec_raw, "length": rec.num_nodes,
                    "active_sites_1idx": [p + 1 for p in rec.active_sites],
                    "binding_sites_1idx": [p + 1 for p in rec.binding_sites],
                    "catree_ec4_prob": float(ext_probs["ec4"][i, top_c]),
                    "used_fallback": float(ext_probs["ec4"][i, top_c]) < thrs["ec4"],
                    "ig_active_auroc": loc_m["auroc"], "ig_active_er10": loc_m["er10"], "ig_active_hit10": loc_m["hit10"],
                })
    cases["caseB_temporal_ood"].sort(key=lambda d: (int(d["is_pdb"]), d["ig_active_auroc"]), reverse=True)

    # Case C: Bifunctional (EC4 >= 2) with dual-prototype distinct assignment & both EC4 hit
    cases["caseC_bifunctional"] = sorted(
        [d for d in multi_case_details if d["both_hit"] and d["distinct_proto"]],
        key=lambda d: (int(d["is_pdb"]), d["psi"], d["spatial_cos_dist"]),
        reverse=True,
    )

    # Case D: Transparent sibling-EC4 error/ambiguity diagnostic (EC1-EC3 exact, EC4 sibling error, low Delta z_sib, good pocket localization)
    sib_map = {u: (ic, ds, pt, tc) for (u, ic, ds, pt, tc) in sib_test_samples}
    for i, rec in enumerate(test_recs):
        if not (is_experimental_pdb(rec.pdb_id) and rec.active_sites and rec.ec_indices["ec4"] and rec.uid in sib_map):
            continue
        is_corr, dsib, ptop, top_c = sib_map[rec.uid]
        if is_corr != 0:
            continue
        # Check EC1-EC3 exact hit
        ec3_ok = set(rec.ec_indices["ec3"]).issubset(set(np.where(test_preds["ec3"][i] > 0)[0].tolist()))
        loc_m = test_loc_raw.get(("catree_ig_h4", "active"), {}).get(rec.uid)
        if ec3_ok and loc_m and loc_m["auroc"] >= 0.75:
            cases["caseD_boundary_error"].append({
                "uid": rec.uid, "pdb_id": rec.pdb_id, "true_ec": rec.ec_raw,
                "pred_ec4": inv_label_maps["ec4"][top_c], "length": rec.num_nodes,
                "active_sites_1idx": [p + 1 for p in rec.active_sites],
                "delta_z_sib": dsib, "pred_ec4_prob": ptop,
                "ig_active_auroc": loc_m["auroc"], "ig_active_er10": loc_m["er10"],
            })
    cases["caseD_boundary_error"].sort(key=lambda d: (d["delta_z_sib"], -d["ig_active_auroc"]))

    # Save top-3 case study per-residue CSVs + PyMOL scripts for Seed 42 (canonical visualization seed)
    if seed == 42:
        cs_dir = out_dir / "case_studies_seed42"
        cs_dir.mkdir(parents=True, exist_ok=True)
        rec_lookup = {r.uid: r for r in test_recs + ext_recs}
        attr_lookup = {**test_attrs, **ext_attrs}
        for cname, clist in cases.items():
            for rank_i, item in enumerate(clist[:3], start=1):
                uid = item["uid"]
                rec = rec_lookup.get(uid)
                at = attr_lookup.get(uid)
                if rec is None or at is None:
                    continue
                ig = at["catree_ig_h4"]
                att = at["catree_attn"]
                ig_norm = (ig - ig.min()) / max(ig.max() - ig.min(), 1e-12)
                att_norm = (att - att.min()) / max(att.max() - att.min(), 1e-12)
                csv_p = cs_dir / f"{cname}_top{rank_i}_{uid}_{rec.pdb_id or 'AF'}.csv"
                with csv_p.open("w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["res_1idx", "ig_h4", "ig_h4_norm01", "attn", "attn_norm01", "is_active", "is_binding", "is_shell6a", "burial_deg_total"])
                    as_set, bs_set, s6_set = set(rec.active_sites), set(rec.binding_sites), set(rec.shell_6a)
                    for idx_r in range(rec.num_nodes):
                        w.writerow([
                            idx_r + 1, f"{ig[idx_r]:.6f}", f"{ig_norm[idx_r]:.6f}",
                            f"{att[idx_r]:.6f}", f"{att_norm[idx_r]:.6f}",
                            int(idx_r in as_set), int(idx_r in bs_set), int(idx_r in s6_set),
                            f"{rec.burial[idx_r, 0]:.4f}",
                        ])
                # Write ready-to-run PyMOL coloring script (.pml)
                if is_experimental_pdb(rec.pdb_id):
                    pdb_code = rec.pdb_id.split("_")[0].split(":")[0][:4]
                    pml_p = cs_dir / f"{cname}_top{rank_i}_{uid}_{pdb_code}.pml"
                    as_sel = "+".join(str(p + 1) for p in rec.active_sites) if rec.active_sites else "none"
                    bs_sel = "+".join(str(p + 1) for p in rec.binding_sites) if rec.binding_sites else "none"
                    pml_lines = [
                        f"# CaTree 3D Interpretability Visualization ({cname}: {uid}, PDB {pdb_code})",
                        f"fetch {pdb_code}, async=0",
                        "remove solvent",
                        "hide everything",
                        "show cartoon",
                        "alter all, b=0.0",
                    ]
                    for idx_r in range(rec.num_nodes):
                        pml_lines.append(f"alter resi {idx_r+1}, b={ig_norm[idx_r]:.4f}")
                    pml_lines.extend([
                        "spectrum b, white_yellow_orange_red, minimum=0.0, maximum=1.0",
                        f"select active_sites, resi {as_sel}",
                        "show sticks, active_sites",
                        "color cyan, active_sites",
                    ])
                    if bs_sel != "none":
                        pml_lines.extend([
                            f"select binding_sites, resi {bs_sel}",
                            "show sticks, binding_sites and not active_sites",
                            "color marine, binding_sites and not active_sites",
                        ])
                    pml_lines.extend(["zoom active_sites, 14", "set ray_opaque_background, off"])
                    pml_p.write_text("\n".join(pml_lines) + "\n", encoding="utf-8")

    seed_result = {
        "seed": seed,
        "elapsed_seconds": round(time.time() - t_seed0, 1),
        "thresholds": thrs,
        "pillar_5_1_localization": {"test": test_loc, "ext": ext_loc, "test_heads": test_heads, "ext_heads": ext_heads},
        "pillar_5_2_controls": {
            "test_ablation_tests": test_abl_tests,
            "ext_ablation_tests": ext_abl_tests,
            "test_burial_matched": test_burial,
            "ext_burial_matched": ext_burial,
        },
        "pillar_5_3_causal": {
            "deletion_curves": del_summary,
            "insertion_curves": ins_summary,
            "faithfulness_tests": faith_tests,
            "gatv2_edge_attention": gat_summary,
        },
        "pillar_5_4_hierarchy_prototypes": {
            "ec1_vs_ec4cond_shift": shift_summary,
            "dual_prototype": proto_summary,
            "sibling_margin_test": sib_test,
            "sibling_margin_ext": sib_ext,
            "supcon_geometry": supcon_geom,
        },
        "pillar_5_5_case_candidates": {k: v[:10] for k, v in cases.items()},
    }

    per_seed_dir = out_dir / "per_seed"
    per_seed_dir.mkdir(parents=True, exist_ok=True)
    (per_seed_dir / f"seed{seed}_results.json").write_text(json.dumps(seed_result, indent=2), encoding="utf-8")
    (per_seed_dir / f"seed{seed}_ext_attr_maps.json").write_text(json.dumps(ext_maps_saved), encoding="utf-8")
    print(f"[SEED {seed}] Saved all results in {time.time()-t_seed0:.1f}s -> {per_seed_dir}", flush=True)
    return seed_result


# =============================================================================
# Cross-Seed Aggregation, BH-FDR Correction & Markdown Summary Generator
# =============================================================================

def mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "n_seeds": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "values": [float(x) for x in arr],
        "n_seeds": int(arr.size),
    }


def aggregate_3seeds(seed_results: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    seeds = [r["seed"] for r in seed_results]
    # 1. Cross-seed attribution reproducibility on shared ext2025 + ext2026 proteins
    ext_maps = {}
    for s in seeds:
        p = out_dir / f"per_seed/seed{s}_ext_attr_maps.json"
        if p.exists():
            ext_maps[s] = json.loads(p.read_text(encoding="utf-8"))

    repro_pairs = {}
    for view in ("ig_h4", "attn"):
        pair_rhos, pair_jaccs = [], []
        pair_detail = {}
        for idx_a in range(len(seeds)):
            for idx_b in range(idx_a + 1, len(seeds)):
                sa, sb = seeds[idx_a], seeds[idx_b]
                common = sorted(set(ext_maps.get(sa, {})) & set(ext_maps.get(sb, {})))
                rhos, jaccs = [], []
                for u in common:
                    va = np.asarray(ext_maps[sa][u][view], dtype=np.float64)
                    vb = np.asarray(ext_maps[sb][u][view], dtype=np.float64)
                    if va.size != vb.size or va.size < 10:
                        continue
                    r_val = float(sp_stats.spearmanr(va, vb)[0])
                    if np.isfinite(r_val):
                        rhos.append(r_val)
                    k10 = max(1, int(math.floor(0.10 * va.size)))
                    ta = set(np.argsort(-va)[:k10].tolist())
                    tb = set(np.argsort(-vb)[:k10].tolist())
                    jaccs.append(len(ta & tb) / max(len(ta | tb), 1))
                pair_detail[f"seed{sa}_vs_seed{sb}"] = {
                    "n": len(rhos),
                    "spearman_rho_mean": float(np.mean(rhos)) if rhos else 0.0,
                    "spearman_rho_median": float(np.median(rhos)) if rhos else 0.0,
                    "top10_jaccard_mean": float(np.mean(jaccs)) if jaccs else 0.0,
                }
                pair_rhos.extend(rhos); pair_jaccs.extend(jaccs)
        repro_pairs[view] = {
            "pairs": pair_detail,
            "overall_spearman_rho_mean": float(np.mean(pair_rhos)) if pair_rhos else 0.0,
            "overall_top10_jaccard_mean": float(np.mean(pair_jaccs)) if pair_jaccs else 0.0,
        }

    # 2. Collect all p-values across primary hypotheses on seed 42 (and median across 3 seeds) for BH-FDR
    def agg_nested_loc(split_k: str):
        out: dict[str, Any] = {}
        views = sorted({v for r in seed_results for v in r["pillar_5_1_localization"][split_k].keys()})
        for v in views:
            tdefs = sorted({t for r in seed_results for t in r["pillar_5_1_localization"][split_k].get(v, {}).keys()})
            out[v] = {}
            for t in tdefs:
                entry = {}
                for m in ("auroc", "norm_auprc", "er5", "er10", "hit10", "hit5p"):
                    vals = [r["pillar_5_1_localization"][split_k][v][t][m] for r in seed_results if v in r["pillar_5_1_localization"][split_k] and t in r["pillar_5_1_localization"][split_k][v]]
                    entry[m] = mean_std(vals)
                entry["n_per_seed"] = [r["pillar_5_1_localization"][split_k][v][t]["n"] for r in seed_results if v in r["pillar_5_1_localization"][split_k] and t in r["pillar_5_1_localization"][split_k][v]]
                out[v][t] = entry
        return out

    # Aggregate burial-matched controls
    burial_agg: dict[str, Any] = {}
    b_keys = sorted({k for r in seed_results for k in r["pillar_5_2_controls"]["test_burial_matched"].keys()})
    for bk in b_keys:
        burial_agg[bk] = {
            "fold_ratio_raw": mean_std([r["pillar_5_2_controls"]["test_burial_matched"][bk]["fold_ratio_raw"] for r in seed_results]),
            "true_pct_rank": mean_std([r["pillar_5_2_controls"]["test_burial_matched"][bk]["pct_rank_test"]["mean_a"] for r in seed_results]),
            "ctrl_pct_rank": mean_std([r["pillar_5_2_controls"]["test_burial_matched"][bk]["pct_rank_test"]["mean_b"] for r in seed_results]),
            "r_rb": mean_std([r["pillar_5_2_controls"]["test_burial_matched"][bk]["pct_rank_test"]["r_rb"] for r in seed_results]),
            "cliffs_delta": mean_std([r["pillar_5_2_controls"]["test_burial_matched"][bk]["pct_rank_test"]["cliffs_delta"] for r in seed_results]),
            "buried_core_only_auroc": mean_std([r["pillar_5_2_controls"]["test_burial_matched"][bk]["buried_core_only_auroc"] for r in seed_results]),
            "p_values": [r["pillar_5_2_controls"]["test_burial_matched"][bk]["pct_rank_test"]["p_value"] for r in seed_results],
            "max_p": float(max(r["pillar_5_2_controls"]["test_burial_matched"][bk]["pct_rank_test"]["p_value"] for r in seed_results)),
        }

    # Aggregate Pillar 5.3 AOPC, Knock-Out, 3D Edge Counterfactuals & GATv2 Attention
    aopc_agg = {}
    for k in ("ig_h4", "attn", "random", "bottom_ig", "burial_only"):
        aopc_agg[k] = {
            "aopc": mean_std([r["pillar_5_3_causal"]["deletion_curves"][k]["aopc_mean"] for r in seed_results]),
            "curve_mean": [float(x) for x in np.mean([r["pillar_5_3_causal"]["deletion_curves"][k]["mean_curve"] for r in seed_results], axis=0)],
        }
    suff_agg = {}
    for k in ("ig_h4", "attn", "random"):
        suff_agg[k] = {
            "aopc_suff": mean_std([r["pillar_5_3_causal"]["insertion_curves"][k]["aopc_mean"] for r in seed_results]),
            "curve_mean": [float(x) for x in np.mean([r["pillar_5_3_causal"]["insertion_curves"][k]["mean_curve"] for r in seed_results], axis=0)],
        }

    ft_keys = [
        "aopc_ig_vs_random", "aopc_ig_vs_bottom_ig", "aopc_ig_vs_burial_only", "aopc_ig_vs_attn",
        "ko_active_vs_burial_prob", "ko_active_vs_burial_logit", "ko_active_vs_random_prob",
        "ko_shell6a_vs_burial_prob", "ko_shell6a_vs_burial_logit",
        "edge_del_pocket_vs_bg_prob", "edge_del_pocket_vs_bg_logit", "edge_shuf_pocket_vs_bg_prob",
    ]
    causal_tests_agg = {}
    for fk in ft_keys:
        if all(fk in r["pillar_5_3_causal"]["faithfulness_tests"] for r in seed_results):
            causal_tests_agg[fk] = {
                "mean_a": mean_std([r["pillar_5_3_causal"]["faithfulness_tests"][fk]["mean_a"] for r in seed_results]),
                "mean_b": mean_std([r["pillar_5_3_causal"]["faithfulness_tests"][fk]["mean_b"] for r in seed_results]),
                "r_rb": mean_std([r["pillar_5_3_causal"]["faithfulness_tests"][fk]["r_rb"] for r in seed_results]),
                "p_values": [r["pillar_5_3_causal"]["faithfulness_tests"][fk]["p_value"] for r in seed_results],
                "max_p": float(max(r["pillar_5_3_causal"]["faithfulness_tests"][fk]["p_value"] for r in seed_results)),
            }
    causal_tests_agg["edge_del_all_nc_drop_prob"] = mean_std([r["pillar_5_3_causal"]["faithfulness_tests"].get("edge_del_all_nc_mean_drop_prob", 0.0) for r in seed_results])

    gat_agg = {}
    for l_idx in range(1, 5):
        lk = f"layer_{l_idx}"
        gat_agg[lk] = {}
        for et in ("peptide", "close_core_nc", "long_range_nc", "medium_nc", "pocket_nc", "bg_nc"):
            vals = [r["pillar_5_3_causal"]["gatv2_edge_attention"][lk][et]["mean_enrichment"] for r in seed_results if et in r["pillar_5_3_causal"]["gatv2_edge_attention"][lk]]
            if vals:
                gat_agg[lk][et] = mean_std(vals)
        if all("pocket_vs_bg_test" in r["pillar_5_3_causal"]["gatv2_edge_attention"][lk] for r in seed_results):
            gat_agg[lk]["pocket_vs_bg_max_p"] = float(max(r["pillar_5_3_causal"]["gatv2_edge_attention"][lk]["pocket_vs_bg_test"]["p_value"] for r in seed_results))

    # Pillar 5.4 aggregation
    shift_agg = {}
    for sk in ("active_er10_ec1_vs_ec4cond", "binding_er10_ec4cond_vs_ec1", "active_auroc_ec1_vs_ec4cond", "binding_auroc_ec4cond_vs_ec1", "binding_share_ec4cond_vs_ec1"):
        if all(sk in r["pillar_5_4_hierarchy_prototypes"]["ec1_vs_ec4cond_shift"] for r in seed_results):
            shift_agg[sk] = {
                "mean_a": mean_std([r["pillar_5_4_hierarchy_prototypes"]["ec1_vs_ec4cond_shift"][sk]["mean_a"] for r in seed_results]),
                "mean_b": mean_std([r["pillar_5_4_hierarchy_prototypes"]["ec1_vs_ec4cond_shift"][sk]["mean_b"] for r in seed_results]),
                "r_rb": mean_std([r["pillar_5_4_hierarchy_prototypes"]["ec1_vs_ec4cond_shift"][sk]["r_rb"] for r in seed_results]),
                "max_p": float(max(r["pillar_5_4_hierarchy_prototypes"]["ec1_vs_ec4cond_shift"][sk]["p_value"] for r in seed_results)),
            }

    proto_agg = {
        k: mean_std([r["pillar_5_4_hierarchy_prototypes"]["dual_prototype"][k] for r in seed_results])
        for k in ("multi_proto_div_mean", "single_proto_div_mean", "multi_psi_mean", "multi_distinct_assignment_rate", "multi_spatial_cos_dist_mean", "multi_spatial_top10_jaccard_mean")
    }
    proto_agg["div_mannwhitney_max_p"] = float(max(r["pillar_5_4_hierarchy_prototypes"]["dual_prototype"]["div_mannwhitney_p"] for r in seed_results))

    sib_agg = {}
    for tag in ("sibling_margin_test", "sibling_margin_ext"):
        sib_agg[tag] = {
            k: mean_std([r["pillar_5_4_hierarchy_prototypes"][tag][k] for r in seed_results])
            for k in ("margin_correct_mean", "margin_error_mean", "margin_oov_mean", "error_detection_auroc_sibling_margin", "error_detection_auroc_marginal_prob")
        }
        sib_agg[tag]["corr_vs_err_max_p"] = float(max(r["pillar_5_4_hierarchy_prototypes"][tag]["corr_vs_err_mannwhitney_p"] for r in seed_results))

    supcon_agg = {}
    for tag in ("catree_test", "catree_ext", "no_hier_metric_test", "no_tree_coupling_test"):
        supcon_agg[tag] = {
            k: mean_std([r["pillar_5_4_hierarchy_prototypes"]["supcon_geometry"][tag][k] for r in seed_results])
            for k in ("same_ec4_cos", "sibling_ec3_diff_ec4_cos", "same_ec1_diff_ec3_cos", "diff_ec1_cos", "gap_ec4_vs_sibling", "gap_ec4_vs_diff_ec1")
            if k in seed_results[0]["pillar_5_4_hierarchy_prototypes"]["supcon_geometry"][tag]
        }

    # Global BH-FDR across all conservative max-over-3-seeds p-values
    fdr_registry: list[tuple[str, float]] = []
    for bk, bv in burial_agg.items():
        fdr_registry.append((f"burial__{bk}", bv["max_p"]))
    for fk, fv in causal_tests_agg.items():
        if isinstance(fv, dict) and "max_p" in fv:
            fdr_registry.append((f"causal__{fk}", fv["max_p"]))
    for sk, sv in shift_agg.items():
        fdr_registry.append((f"shift__{sk}", sv["max_p"]))
    fdr_registry.append(("proto__div_multi_vs_single", proto_agg["div_mannwhitney_max_p"]))
    fdr_registry.append(("sib__test_corr_vs_err", sib_agg["sibling_margin_test"]["corr_vs_err_max_p"]))
    fdr_registry.append(("sib__ext_corr_vs_err", sib_agg["sibling_margin_ext"]["corr_vs_err_max_p"]))

    q_vals = apply_bh_fdr([p for _, p in fdr_registry])
    bh_fdr_table = {name: {"max_p_across_3seeds": p, "bh_fdr_q": q} for (name, p), q in zip(fdr_registry, q_vals)}

    summary = {
        "seeds": seeds,
        "pillar_5_1_localization": {"test": agg_nested_loc("test"), "ext": agg_nested_loc("ext")},
        "pillar_5_2_burial_controls": burial_agg,
        "pillar_5_3_causal": {"deletion_aopc": aopc_agg, "insertion_sufficiency": suff_agg, "tests": causal_tests_agg, "gatv2_edge_attention": gat_agg},
        "pillar_5_4_hierarchy_prototypes": {
            "ec1_vs_ec4cond_shift": shift_agg,
            "dual_prototype": proto_agg,
            "sibling_margin": sib_agg,
            "supcon_geometry": supcon_agg,
        },
        "pillar_5_5_cross_seed_reproducibility": repro_pairs,
        "bh_fdr_summary": bh_fdr_table,
    }
    (out_dir / "summary_3seed.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render clean human-readable Markdown report
    def fmt(ms: dict[str, float], d: int = 4) -> str:
        return f"{ms['mean']:.{d}f} ± {ms['std']:.{d}f}"

    lines = ["# CaTree (7.18M) 5-Pillar Interpretability 3-Seed Results (Seed 41/42/43)\n"]
    lines.append("## 5.1 Zero-Shot Catalytic & Binding Pocket Localization (Test)\n")
    lines.append("| Attribution / Model | Target | AUROC | ER@5% | ER@10% | NormAUPRC | Hit@10 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    tloc = summary["pillar_5_1_localization"]["test"]
    for v in ("catree_ig_h4", "catree_ig_x", "catree_attn", "no_3d_gnn_ig_h4", "no_geom_burial_ig_h4", "rand_ig_h4"):
        if v not in tloc:
            continue
        for t in ("active", "binding", "union", "shell_6a", "shell_8a"):
            if t not in tloc[v]:
                continue
            e = tloc[v][t]
            lines.append(f"| `{v}` | {t} | {fmt(e['auroc'])} | {fmt(e['er5'],2)}× | {fmt(e['er10'],2)}× | {fmt(e['norm_auprc'],2)}× | {fmt(e['hit10'],4)} |")

    lines.append("\n## 5.2 Within-Protein Burial-Matched Non-Catalytic Core Control (Test)\n")
    lines.append("| View & Target | True PctRank | Burial-Ctrl PctRank | Fold Ratio | Buried-Core AUROC | Cliff's δ | BH-FDR q |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for bk, bv in burial_agg.items():
        q = bh_fdr_table[f"burial__{bk}"]["bh_fdr_q"]
        lines.append(
            f"| `{bk}` | {fmt(bv['true_pct_rank'])} | {fmt(bv['ctrl_pct_rank'])} | "
            f"{fmt(bv['fold_ratio_raw'],2)}× | {fmt(bv['buried_core_only_auroc'])} | "
            f"{fmt(bv['cliffs_delta'],3)} | {q:.2e} |"
        )

    lines.append("\n## 5.3 Causal Faithfulness, Catalytic Knock-Out & 3D Non-Covalent Edge Counterfactuals\n")
    lines.append(f"- **Deletion AOPC (k=1–20%)**: IG = `{fmt(aopc_agg['ig_h4']['aopc'])}` vs. Attn = `{fmt(aopc_agg['attn']['aopc'])}` vs. Burial-Core = `{fmt(aopc_agg['burial_only']['aopc'])}` vs. Random = `{fmt(aopc_agg['random']['aopc'])}` vs. Bottom-k% = `{fmt(aopc_agg['bottom_ig']['aopc'])}`")
    for fk in ("ko_active_vs_burial_prob", "ko_shell6a_vs_burial_prob", "edge_del_pocket_vs_bg_prob", "edge_shuf_pocket_vs_bg_prob"):
        if fk in causal_tests_agg:
            fv = causal_tests_agg[fk]
            q = bh_fdr_table[f"causal__{fk}"]["bh_fdr_q"]
            lines.append(f"- **{fk}**: True/Pocket ΔP = `{fmt(fv['mean_a'])}` vs. Matched Ctrl ΔP = `{fmt(fv['mean_b'])}` (`r_rb={fmt(fv['r_rb'],3)}`, `q={q:.2e}`)")
    lines.append(f"- **Delete ALL 3D non-covalent edges (1D peptide chain only)**: Mean ΔP(EC4) = `{fmt(causal_tests_agg['edge_del_all_nc_drop_prob'])}`")

    lines.append("\n## 5.4 EC Hierarchy Shift, Dual-Prototype Specialization, Sibling Margin & SupCon Geometry\n")
    for sk, sv in shift_agg.items():
        q = bh_fdr_table[f"shift__{sk}"]["bh_fdr_q"]
        lines.append(f"- **{sk}**: `{fmt(sv['mean_a'])}` vs. `{fmt(sv['mean_b'])}` (`r_rb={fmt(sv['r_rb'],3)}`, `q={q:.2e}`)")
    lines.append(f"- **Dual-Prototype**: MultiEC div = `{fmt(proto_agg['multi_proto_div_mean'])}` vs. SingleEC div = `{fmt(proto_agg['single_proto_div_mean'])}` | PSI = `{fmt(proto_agg['multi_psi_mean'])}` | Distinct-Assignment Rate = `{fmt(proto_agg['multi_distinct_assignment_rate'])}` | Spatial CosDist = `{fmt(proto_agg['multi_spatial_cos_dist_mean'])}`")
    lines.append(f"- **Sibling Margin Error Detection AUROC**: Test = `{fmt(sib_agg['sibling_margin_test']['error_detection_auroc_sibling_margin'])}` (Corr `{fmt(sib_agg['sibling_margin_test']['margin_correct_mean'],2)}` vs Err `{fmt(sib_agg['sibling_margin_test']['margin_error_mean'],2)}`) | Ext = `{fmt(sib_agg['sibling_margin_ext']['error_detection_auroc_sibling_margin'])}`")
    lines.append("\n## 5.5 Cross-Seed Reproducibility (Shared 438 ext2025 + ext2026)\n")
    for view, rv in repro_pairs.items():
        lines.append(f"- **`{view}`**: Mean Spearman ρ = `{rv['overall_spearman_rho_mean']:.4f}` | Mean Top-10% Jaccard = `{rv['overall_top10_jaccard_mean']:.4f}`")

    (out_dir / "summary_3seed_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="CaTree 5-Pillar Interpretability Suite")
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--outputs-root", "--c26-root", dest="c26_root", type=Path, default=Path("outputs/catree"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/catree/interpretability"))
    parser.add_argument("--ig-steps", type=int, default=20)
    parser.add_argument("--skip-input-ig", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | Seeds: {args.seeds} | Out: {args.out_dir}", flush=True)

    seed_results = []
    for s in args.seeds:
        per_seed_json = args.out_dir / f"per_seed/seed{s}_results.json"
        if per_seed_json.exists() and (args.out_dir / f"per_seed/seed{s}_ext_attr_maps.json").exists():
            print(f"[SEED {s}] Found existing completed result; loading {per_seed_json}", flush=True)
            seed_results.append(json.loads(per_seed_json.read_text(encoding="utf-8")))
        else:
            res = run_seed(
                seed=s,
                out_dir=args.out_dir,
                device=device,
                repo_root=REPO_ROOT,
                c26_root=args.c26_root,
                ig_steps=args.ig_steps,
                run_input_ig=(not args.skip_input_ig),
            )
            seed_results.append(res)

    if len(seed_results) >= 2:
        aggregate_3seeds(seed_results, args.out_dir)
        print(f"\n[ALL DONE] 3-seed aggregated results written to {args.out_dir / 'summary_3seed_tables.md'}", flush=True)


if __name__ == "__main__":
    main()
