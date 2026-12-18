from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from catree.dataloader.dataset import ThinGraphDataset
from catree.dataloader.ec_labels import LEVELS, build_label_maps, build_parent_child_maps
from catree.models import CaTree
from catree.models.hierarchical_model import _exact_conditional_hierarchy_logits
from catree.training.losses import (
    AsymmetricLoss,
    FocalBCELoss,
    HierarchicalECLoss,
    single_label_auxiliary_loss,
)
from catree.training.metrics import (
    micro_prf1_metrics,
    optimize_micro_f1_threshold,
)
from catree.training.train import _compute_micro_validation_metrics


def _synthetic_batch(num_graphs: int = 4, input_dim: int = 64):
    ec_list = ["1.1.1.1", "1.1.1.2", "2.1.1.1", "3.2.1.4;1.1.1.1"]
    label_maps = build_label_maps(ec_list)
    parent_child_maps = build_parent_child_maps(label_maps)
    num_classes = {lv: len(label_maps[lv]) for lv in LEVELS}

    graphs = []
    for i in range(num_graphs):
        n = 12 + i * 3
        src = torch.arange(n - 1, dtype=torch.long)
        dst = src + 1
        edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
        edge_attr = torch.stack(
            [
                torch.full((edge_index.size(1),), 3.8, dtype=torch.float32),
                torch.ones(edge_index.size(1), dtype=torch.float32),
            ],
            dim=1,
        )
        d = Data(
            x=torch.randn(n, input_dim, dtype=torch.float16),
            edge_index=edge_index,
            edge_attr=edge_attr,
        )
        for lv in LEVELS:
            y = torch.zeros(num_classes[lv], dtype=torch.uint8)
            y[i % num_classes[lv]] = 1
            setattr(d, f"y_{lv}", y)
            setattr(d, f"y_{lv}_mask", torch.ones(num_classes[lv], dtype=torch.bool))
        graphs.append(d)

    batch = next(iter(DataLoader(graphs, batch_size=num_graphs)))
    return batch, label_maps, parent_child_maps, num_classes


def test_exact_log_space_conditional_hierarchy():
    torch.manual_seed(0)
    raw_logits = torch.randn(8, 10, requires_grad=True)
    parent_logits = torch.randn(8, 4)
    parent_index = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, -1, 0], dtype=torch.long)
    safe_idx = parent_index.clamp_min(0)
    valid_mask = parent_index >= 0

    out = _exact_conditional_hierarchy_logits(
        raw_logits,
        parent_logits,
        safe_idx,
        valid_mask,
        mode="hard_product",
    )
    # Verify exact probability match against sigmoid(z) * sigmoid(z_parent)
    p = torch.sigmoid(raw_logits)
    p_parent = torch.sigmoid(parent_logits)[:, safe_idx]
    expected_p = torch.where(valid_mask.unsqueeze(0), p * p_parent, p)
    assert torch.allclose(torch.sigmoid(out), expected_p, atol=1e-6)

    # Verify extreme negative logits do NOT suffer gradient death (unlike clamp(1e-6))
    extreme_z = torch.full((4, 10), -30.0, requires_grad=True)
    extreme_out = _exact_conditional_hierarchy_logits(
        extreme_z,
        torch.full((4, 4), -20.0),
        safe_idx,
        valid_mask,
        mode="hard_product",
    )
    assert torch.isfinite(extreme_out).all()
    extreme_out.sum().backward()
    assert torch.isfinite(extreme_z.grad).all()
    assert (extreme_z.grad.abs() > 0.5).all()


def test_catree_all_parameters_receive_gradients_ddp_safe():
    batch, label_maps, parent_child_maps, num_classes = _synthetic_batch()
    model = CaTree(
        input_dim=64,
        hidden_dim=64,
        num_classes=num_classes,
        num_layers=2,
        heads=4,
        pool_heads=4,
        edge_hidden_dim=32,
        parent_child_maps=parent_child_maps,
    )
    criterion = HierarchicalECLoss(
        primary_loss="asymmetric",
        hierarchy_weight=0.01,
        conditional_hierarchy_weight=0.02,
        single_label_auxiliary_weight=0.1,
        single_label_auxiliary_levels=["ec4"],
        parent_child_maps=parent_child_maps,
        num_classes=num_classes,
    )
    outputs = model(batch)
    loss = criterion(outputs, batch)
    assert torch.isfinite(loss)
    loss.backward()

    unused = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"Unused parameters would break DDP(find_unused_parameters=False): {unused}"
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"


def test_losses_branchless_edge_cases():
    logits = torch.randn(4, 6, requires_grad=True)
    targets = torch.zeros(4, 6)
    empty_sample_mask = torch.zeros(4, dtype=torch.bool)
    empty_target_mask = torch.zeros(4, 6, dtype=torch.bool)

    for loss_fn in (FocalBCELoss(gamma=2.0), AsymmetricLoss(gamma_pos=0.0, gamma_neg=2.0, clip=0.05)):
        val = loss_fn(logits, targets, sample_mask=empty_sample_mask, target_mask=empty_target_mask)
        assert torch.isfinite(val) and float(val.item()) == 0.0

    # single_label_auxiliary_loss with zero eligible samples must remain finite zero
    aux = single_label_auxiliary_loss(logits, targets)
    assert torch.isfinite(aux) and float(aux.item()) == 0.0


def test_micro_prf1_and_fast_threshold_optimizer():
    rng = np.random.default_rng(123)
    y_true = (rng.random((200, 50)) < 0.03).astype(np.uint8)
    y_prob = np.clip(rng.beta(0.4, 5.0, size=(200, 50)) + 0.35 * y_true, 0.0, 1.0)

    thr, fast_metrics = optimize_micro_f1_threshold(
        y_true, y_prob, steps=91, min_threshold=0.05, max_threshold=0.95
    )
    # Compare against exact brute-force grid scan
    grid = np.linspace(0.05, 0.95, 91)
    best_bf_f1 = -1.0
    best_bf_thr = 0.05
    for t in grid:
        m = micro_prf1_metrics(y_true, y_prob, threshold=float(t))
        if m["f1_micro"] > best_bf_f1:
            best_bf_f1 = m["f1_micro"]
            best_bf_thr = float(t)

    assert abs(thr - best_bf_thr) < 1e-12
    assert abs(fast_metrics["f1_micro"] - best_bf_f1) < 1e-12

    # Verify full micro validation suite across EC1-EC4
    payload = {
        "val_loss": 0.12,
        "probs": {lv: y_prob for lv in LEVELS},
        "targets": {lv: y_true for lv in LEVELS},
    }
    metrics, thresholds = _compute_micro_validation_metrics(
        payload,
        {},
        None,
        {
            "threshold": 0.5,
            "threshold_mode": "global_micro_f1",
            "core_threshold_mode": "global_micro_f1",
            "threshold_steps": 91,
            "threshold_min": 0.05,
            "threshold_max": 0.95,
            "core_threshold_cv_folds": 3,
            "threshold_calibration_seed": 42,
            "hierarchy_postprocess": "none",
        },
    )
    assert metrics["metrics_status"] == "micro"
    for lv in LEVELS:
        assert 0.0 <= metrics[f"val_{lv}_precision_micro"] <= 1.0
        assert 0.0 <= metrics[f"val_{lv}_recall_micro"] <= 1.0
        assert 0.0 <= metrics[f"val_{lv}_f1_micro"] <= 1.0
        assert isinstance(thresholds[lv], float)
    assert "val_mean_f1_micro" in metrics
    assert "val_overall_f1_micro" in metrics


def test_thin_graph_dataset_heterogeneous_schema(tmp_path: Path):
    label_maps = build_label_maps(["1.1.1.1", "2.1.1.1"])
    g1 = Data(
        x=torch.randn(10, 16, dtype=torch.float16),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[3.8, 1.0], [3.8, 1.0]], dtype=torch.float32),
        node_confidence_schema_version=1,
        annotation_x=torch.zeros(10, 12),
    )
    g2 = Data(
        x=torch.randn(8, 16, dtype=torch.float16),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[3.8, 1.0], [3.8, 1.0]], dtype=torch.float32),
    )
    p1 = tmp_path / "g1.pt"
    p2 = tmp_path / "g2.pt"
    torch.save(g1, p1)
    torch.save(g2, p2)

    ds = ThinGraphDataset(
        [p1, p2],
        ec_values_by_path={str(p1): "1.1.1.1", str(p2): "2.1.1.1"},
        ignored_ec_values_by_path={str(p1): "2.1.1.1", str(p2): ""},
        label_maps=label_maps,
    )
    batch = next(iter(DataLoader(ds, batch_size=2)))
    assert batch.x.dtype == torch.float16
    assert batch.y_ec4.dtype == torch.uint8
    assert batch.y_ec4_mask.dtype == torch.bool
    assert not hasattr(batch, "node_confidence_schema_version")
    assert not hasattr(batch, "annotation_x")
    # g1 has 2.1.1.1 ignored -> mask False at that index
    idx_2111 = label_maps["ec4"]["2.1.1.1"]
    assert not bool(batch.y_ec4_mask.view(2, -1)[0, idx_2111])
    assert bool(batch.y_ec4_mask.view(2, -1)[1, idx_2111])


def test_catree_handles_isolated_nodes_without_self_loops():
    _, _, parent_child_maps, num_classes = _synthetic_batch()
    d = Data(
        x=torch.randn(3, 64, dtype=torch.float16),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),  # node 2 is isolated
        edge_attr=torch.tensor([[3.8, 1.0], [3.8, 1.0]], dtype=torch.float32),
    )
    d.batch = torch.zeros(3, dtype=torch.long)
    model = CaTree(
        input_dim=64,
        hidden_dim=64,
        num_classes=num_classes,
        num_layers=2,
        heads=4,
        pool_heads=4,
        edge_hidden_dim=32,
        add_self_loops=False,
        parent_child_maps=parent_child_maps,
    )
    out = model(d)
    for lv in LEVELS:
        assert torch.isfinite(out[lv]).all()
