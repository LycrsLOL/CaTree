from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from catree.config import load_config
from catree.dataloader.ec_labels import LEVELS, build_label_maps, build_parent_child_maps, encode_ec_values
from catree.models import CaTree, TreeConditionalReactionHead, TreeLabelEmbeddingEncoder
from catree.models.hierarchical_model import _exact_conditional_hierarchy_logits
from catree.training.losses import (
    HierarchicalECLoss,
    conditional_hierarchy_loss,
    within_parent_sibling_loss,
)
from catree.training.metrics import (
    apply_top_down_threshold_decode,
    decode_ec_tree_beam,
    hierarchy_violation_rate,
    parent_child_consistency_rate,
)
from catree.training.train import (
    _compute_micro_validation_metrics,
    _format_epoch_metrics,
    _make_loss,
    _make_model,
    _metric_config,
    _thresholds_from_payload,
)


def _rich_tree_batch(input_dim: int = 48):
    """Build a synthetic EC tree with multi-branch, multi-sibling, and single-child parents."""
    ec_catalog = [
        "1.1.1.1",
        "1.1.1.2",
        "1.1.2.1",
        "1.2.1.1",
        "1.2.1.2",
        "2.1.1.1",
        "2.1.1.2",
        "2.3.3.4",
        "3.1.1.1",  # single-child chain under EC1=3
    ]
    sample_ecs = [
        "1.1.1.1;1.2.1.1",   # same-parent multi-label at EC2 under EC1=1
        "1.1.1.1;2.3.3.4",   # cross-branch multi-functional enzyme (EC1={1,2})
        "2.1.1.1;2.1.1.2",   # same-parent multi-label at EC4 under EC3=2.1.1
        "3.1.1.1",           # single-child branch
    ]
    label_maps = build_label_maps(ec_catalog)
    parent_child_maps = build_parent_child_maps(label_maps)
    num_classes = {lv: len(label_maps[lv]) for lv in LEVELS}

    graphs = []
    torch.manual_seed(7)
    for i, ec_str in enumerate(sample_ecs):
        n = 10 + i * 2
        src = torch.arange(n - 1, dtype=torch.long)
        dst = src + 1
        edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
        edge_attr = torch.stack(
            [
                torch.full((edge_index.size(1),), 4.2, dtype=torch.float32),
                torch.ones(edge_index.size(1), dtype=torch.float32),
            ],
            dim=1,
        )
        encoded = encode_ec_values(ec_str, label_maps)
        d = Data(
            x=torch.randn(n, input_dim, dtype=torch.float16),
            edge_index=edge_index,
            edge_attr=edge_attr,
        )
        for lv in LEVELS:
            setattr(d, f"y_{lv}", torch.as_tensor(encoded[lv], dtype=torch.uint8).clone())
            setattr(d, f"y_{lv}_mask", torch.ones(num_classes[lv], dtype=torch.bool))
        graphs.append(d)

    batch = next(iter(DataLoader(graphs, batch_size=len(graphs))))
    return batch, label_maps, parent_child_maps, num_classes


def test_tree_label_embedding_encoder_propagation_and_ddp_grads():
    _, label_maps, parent_child_maps, num_classes = _rich_tree_batch()
    encoder = TreeLabelEmbeddingEncoder(
        num_classes=num_classes,
        label_embed_dim=64,
        parent_child_maps=parent_child_maps,
    )
    emb_a, biases = encoder()
    for lv in LEVELS:
        assert emb_a[lv].shape == (num_classes[lv], 64)
        assert biases[lv].shape == (num_classes[lv],)

    # Perturbing EC1="1" must change EC4 children under "1.*" and NOT affect "2.*" children
    ec1_1 = label_maps["ec1"]["1"]
    ec4_under_1 = label_maps["ec4"]["1.1.1.1"]
    ec4_under_2 = label_maps["ec4"]["2.1.1.1"]
    with torch.no_grad():
        orig_ec4_1 = emb_a["ec4"][ec4_under_1].clone()
        orig_ec4_2 = emb_a["ec4"][ec4_under_2].clone()
        # Use a non-constant perturbation since LayerNorm is invariant to uniform shifts
        encoder.node_delta["ec1"][ec1_1] += torch.linspace(-2.0, 2.0, 64)
    emb_b, _ = encoder()
    assert not torch.allclose(emb_b["ec4"][ec4_under_1], orig_ec4_1)
    assert torch.allclose(emb_b["ec4"][ec4_under_2], orig_ec4_2, atol=1e-6)

    # All parameters receive gradients (DDP find_unused_parameters=False safe)
    loss = sum(e.pow(2).mean() for e in emb_b.values()) + sum(b.pow(2).mean() for b in biases.values())
    loss.backward()
    unused = [name for name, p in encoder.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"Unused encoder params: {unused}"


def test_exact_conditional_hierarchy_power_product_and_extremes():
    torch.manual_seed(0)
    z = torch.tensor([[-25.0, -5.0, 0.0, 5.0, 25.0, 0.2]], dtype=torch.float32, requires_grad=True)
    z_p = torch.tensor([[-20.0, -2.0, 0.0, 6.0, 25.0, 10.0]], dtype=torch.float32, requires_grad=True)
    safe_idx = torch.arange(6, dtype=torch.long)
    valid_mask = torch.ones(6, dtype=torch.bool)

    # Hard product strictly satisfies P_joint <= P_parent
    hard_logits = _exact_conditional_hierarchy_logits(
        z, z_p, safe_idx, valid_mask, mode="hard_product"
    )
    assert torch.isfinite(hard_logits).all()
    assert (torch.sigmoid(hard_logits) <= torch.sigmoid(z_p) + 1e-6).all()

    # Power product with gamma=1.0 matches hard_product
    pow1_logits = _exact_conditional_hierarchy_logits(
        z, z_p, safe_idx, valid_mask, mode="power_product", hierarchy_power=1.0
    )
    assert torch.allclose(pow1_logits, hard_logits, atol=1e-4)

    # Power product matches float64 reference across moderate and extreme logits
    for gamma_val in (0.15, 0.5, 0.85):
        gamma = torch.tensor(gamma_val, dtype=torch.float32, requires_grad=True)
        out = _exact_conditional_hierarchy_logits(
            z, z_p, safe_idx, valid_mask, mode="power_product", hierarchy_power=gamma
        )
        assert torch.isfinite(out).all()
        # Verify against float64 exact formula in non-saturated range
        z64 = z.detach().double()
        zp64 = z_p.detach().double()
        p64 = torch.sigmoid(z64) * (torch.sigmoid(zp64) ** gamma_val)
        expected64 = torch.log(p64) - torch.log1p(-p64)
        # Middle indices [-5, 0, 5, 0.2] vs [-2, 0, 6, 10]
        assert torch.allclose(out[0, 1:4].double(), expected64[0, 1:4], atol=1e-4)
        assert torch.allclose(out[0, 5].double(), expected64[0, 5], atol=1e-4)
        out.sum().backward()
        assert torch.isfinite(gamma.grad).all()
        assert torch.isfinite(z.grad).all()
        assert torch.isfinite(z_p.grad).all()
        z.grad.zero_()
        z_p.grad.zero_()


def test_tree_conditional_head_forward_backward_grad_scale_and_bf16():
    batch, _, parent_child_maps, num_classes = _rich_tree_batch(input_dim=48)

    for mode, learnable_power in (("hard_product", False), ("power_product", True)):
        model = CaTree(
            input_dim=48,
            hidden_dim=64,
            num_classes=num_classes,
            num_layers=2,
            heads=4,
            pool_heads=4,
            edge_hidden_dim=32,
            label_embed_dim=64,
            num_query_prototypes=4,
            query_proto_temp=8.0,
            parent_grad_scale=0.2,
            conditional_hierarchy_mode=mode,
            conditional_hierarchy_power=0.7,
            learnable_hierarchy_power=learnable_power,
            parent_child_maps=parent_child_maps,
        )
        assert isinstance(model.hierarchical_reaction_conditioning, TreeConditionalReactionHead)
        criterion = HierarchicalECLoss(
            primary_loss="asymmetric",
            conditional_hierarchy_weight=0.5,
            conditional_loss_type="asymmetric",
            conditional_use_level_weights=True,
            within_parent_sibling_weight=0.3,
            hierarchy_weight=0.0,
            parent_child_maps=parent_child_maps,
            num_classes=num_classes,
        )
        outputs = model(batch)
        assert "conditional_logits" in outputs
        assert set(outputs["conditional_logits"].keys()) == {"ec2", "ec3", "ec4"}

        if mode == "hard_product":
            for p_lv, c_lv, edge_key in (
                ("ec1", "ec2", "ec1_to_ec2"),
                ("ec2", "ec3", "ec2_to_ec3"),
                ("ec3", "ec4", "ec3_to_ec4"),
            ):
                p_prob = torch.sigmoid(outputs[p_lv])
                c_prob = torch.sigmoid(outputs[c_lv])
                for p_i, c_i in parent_child_maps[edge_key]:
                    assert (c_prob[:, c_i] <= p_prob[:, p_i] + 1e-6).all()

        loss = criterion(outputs, batch)
        assert torch.isfinite(loss)
        loss.backward()
        unused = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not unused, f"Unused parameters in {mode}: {unused}"
        for name, p in model.named_parameters():
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"

    # Verify parent_grad_scale scales child->parent gradient proportionally
    torch.manual_seed(42)
    protein_repr = torch.randn(4, 64)
    head_base = TreeConditionalReactionHead(
        hidden_dim=64,
        num_classes=num_classes,
        label_embed_dim=32,
        num_query_prototypes=2,
        use_hierarchical_reaction_conditioning=False,
        parent_grad_scale=1.0,
        conditional_hierarchy_mode="hard_product",
        parent_child_maps=parent_child_maps,
    )
    grads_by_scale = {}
    for scale in (0.0, 0.2, 1.0):
        head = TreeConditionalReactionHead(
            hidden_dim=64,
            num_classes=num_classes,
            dropout=0.0,
            label_embed_dim=32,
            num_query_prototypes=2,
            use_hierarchical_reaction_conditioning=False,
            parent_grad_scale=scale,
            conditional_hierarchy_mode="hard_product",
            parent_child_maps=parent_child_maps,
        )
        head.load_state_dict(head_base.state_dict())
        head.eval()
        out = head(protein_repr)
        out["ec1"].retain_grad()
        # Only supervise EC2 joint logits -> gradient into out["ec1"] comes solely from parent coupling
        out["ec2"].sum().backward()
        grads_by_scale[scale] = (
            torch.zeros_like(out["ec1"]) if out["ec1"].grad is None else out["ec1"].grad.clone()
        )
    assert torch.allclose(grads_by_scale[0.0], torch.zeros_like(grads_by_scale[1.0]), atol=1e-7)
    assert torch.allclose(grads_by_scale[0.2], 0.2 * grads_by_scale[1.0], atol=1e-5)

    # CUDA BF16 AMP verification when GPU is present
    if torch.cuda.is_available():
        device = torch.device("cuda")
        model_cuda = CaTree(
            input_dim=48,
            hidden_dim=64,
            num_classes=num_classes,
            num_layers=2,
            heads=4,
            pool_heads=4,
            edge_hidden_dim=32,
            label_embed_dim=64,
            num_query_prototypes=4,
            query_proto_temp=8.0,
            parent_grad_scale=0.2,
            conditional_hierarchy_mode="hard_product",
            parent_child_maps=parent_child_maps,
        ).to(device)
        crit_cuda = HierarchicalECLoss(
            primary_loss="asymmetric",
            conditional_hierarchy_weight=0.5,
            conditional_loss_type="asymmetric",
            conditional_use_level_weights=True,
            within_parent_sibling_weight=0.3,
            parent_child_maps=parent_child_maps,
            num_classes=num_classes,
        ).to(device)
        batch_cuda = batch.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out_cuda = model_cuda(batch_cuda)
            loss_cuda = crit_cuda(out_cuda, batch_cuda)
        assert torch.isfinite(loss_cuda)
        loss_cuda.backward()
        unused_cuda = [
            name for name, p in model_cuda.named_parameters() if p.requires_grad and p.grad is None
        ]
        assert not unused_cuda, f"Unused CUDA BF16 params: {unused_cuda}"
        for name, p in model_cuda.named_parameters():
            assert torch.isfinite(p.grad).all(), f"Non-finite CUDA BF16 grad in {name}"


def test_tree_conditional_state_dict_roundtrip():
    _, _, parent_child_maps, num_classes = _rich_tree_batch(input_dim=48)
    model = CaTree(
        input_dim=48,
        hidden_dim=64,
        num_classes=num_classes,
        num_layers=2,
        heads=4,
        pool_heads=4,
        edge_hidden_dim=32,
        use_tree_label_propagation=False,
        conditional_hierarchy_mode="hard_product",
        parent_child_maps=parent_child_maps,
    )
    keys = set(model.state_dict().keys())
    assert any("hierarchical_reaction_conditioning.query_projs.ec4" in k for k in keys)
    reloaded = CaTree(
        input_dim=48,
        hidden_dim=64,
        num_classes=num_classes,
        num_layers=2,
        heads=4,
        pool_heads=4,
        edge_hidden_dim=32,
        use_tree_label_propagation=False,
        conditional_hierarchy_mode="hard_product",
        parent_child_maps=parent_child_maps,
    )
    reloaded.load_state_dict(model.state_dict(), strict=True)


def test_conditional_loss_and_zlpr_numerical_stability():
    batch, label_maps, parent_child_maps, num_classes = _rich_tree_batch(input_dim=48)
    bsz = 4
    torch.manual_seed(11)
    cond_logits = {
        lv: torch.randn(bsz, num_classes[lv], requires_grad=True) for lv in ("ec2", "ec3", "ec4")
    }
    outputs = {
        "ec1": torch.randn(bsz, num_classes["ec1"], requires_grad=True),
        **{lv: cond_logits[lv] for lv in ("ec2", "ec3", "ec4")},
        "conditional_logits": cond_logits,
    }

    # 1. Verify Teacher-Forcing parent mask on conditional_hierarchy_loss:
    # Sample 0 only has EC1="1", so EC2 children under EC1="2" must have ZERO gradient.
    loss_asl = conditional_hierarchy_loss(
        outputs,
        batch,
        parent_child_maps,
        loss_type="asymmetric",
        ec_level_weights={"ec1": 0.5, "ec2": 0.8, "ec3": 1.0, "ec4": 1.3},
        use_level_weights=True,
    )
    assert torch.isfinite(loss_asl)
    loss_asl.backward()
    ec2_under_2 = label_maps["ec2"]["2.1"]
    assert float(cond_logits["ec2"].grad[0, ec2_under_2].abs().item()) == 0.0
    for lv in ("ec2", "ec3", "ec4"):
        cond_logits[lv].grad.zero_()

    # 2. Verify exact ZLPR value against analytical reference and single-child exclusion
    zlpr_val = within_parent_sibling_loss(
        outputs,
        batch,
        parent_child_maps,
        use_level_weights=False,
    )
    assert torch.isfinite(zlpr_val)
    zlpr_val.backward()
    # Sample 3 has EC="3.1.1.1" whose EC1="3" has only 1 child ("3.1") -> excluded!
    ec2_under_3 = label_maps["ec2"]["3.1"]
    assert float(cond_logits["ec2"].grad[3, ec2_under_3].abs().item()) == 0.0
    # Sample 0 has EC1="1" with two positive siblings ("1.1", "1.2") -> receives non-zero gradient
    ec2_11 = label_maps["ec2"]["1.1"]
    ec2_12 = label_maps["ec2"]["1.2"]
    assert float(cond_logits["ec2"].grad[0, ec2_11].abs().item()) > 0.0
    assert float(cond_logits["ec2"].grad[0, ec2_12].abs().item()) > 0.0

    # 3. Extreme logits (±80) and all-zero targets -> ZERO NaN in forward OR backward
    extreme_cond = {
        lv: torch.where(
            torch.arange(num_classes[lv]).unsqueeze(0) % 2 == 0,
            torch.full((bsz, num_classes[lv]), 80.0),
            torch.full((bsz, num_classes[lv]), -80.0),
        ).requires_grad_(True)
        for lv in ("ec2", "ec3", "ec4")
    }
    extreme_outputs = {
        "ec1": torch.zeros(bsz, num_classes["ec1"], requires_grad=True),
        **extreme_cond,
        "conditional_logits": extreme_cond,
    }
    zlpr_extreme = within_parent_sibling_loss(extreme_outputs, batch, parent_child_maps)
    assert torch.isfinite(zlpr_extreme)
    zlpr_extreme.backward()
    for lv in ("ec2", "ec3", "ec4"):
        assert torch.isfinite(extreme_cond[lv].grad).all()
        extreme_cond[lv].grad.zero_()

    # All-empty targets batch
    empty_batch = batch.clone()
    for lv in LEVELS:
        setattr(empty_batch, f"y_{lv}", torch.zeros_like(getattr(empty_batch, f"y_{lv}")))
    zlpr_empty = within_parent_sibling_loss(extreme_outputs, empty_batch, parent_child_maps)
    assert torch.isfinite(zlpr_empty) and float(zlpr_empty.item()) == 0.0
    zlpr_empty.backward()
    for lv in ("ec2", "ec3", "ec4"):
        assert torch.isfinite(extreme_cond[lv].grad).all()
        assert torch.allclose(extreme_cond[lv].grad, torch.zeros_like(extreme_cond[lv].grad))

    # 4. Backward compatibility: within_parent_sibling_weight=0 + conditional_loss_type="focal_bce"
    crit_legacy = HierarchicalECLoss(
        primary_loss="focal_bce",
        conditional_hierarchy_weight=0.05,
        conditional_loss_type="focal_bce",
        conditional_use_level_weights=False,
        within_parent_sibling_weight=0.0,
        parent_child_maps=parent_child_maps,
        num_classes=num_classes,
    )
    loss_legacy = crit_legacy(outputs, batch)
    assert torch.isfinite(loss_legacy)


def test_top_down_threshold_decode_beam_search_and_micro_cv():
    _, label_maps, parent_child_maps, num_classes = _rich_tree_batch()
    # Construct 3 samples:
    # Sample 0: multi-branch + multi-sibling valid activation (EC1={1,2}, EC2={1.1,1.2,2.3})
    # Sample 1: intentional violation (EC1="1" below thr, EC2="1.1" above thr) -> must be gated off!
    # Sample 2: all-below threshold -> tests fallback_top1_ec1
    n_samples = 3
    probs = {lv: np.full((n_samples, num_classes[lv]), 0.05, dtype=np.float64) for lv in LEVELS}
    # Sample 0
    probs["ec1"][0, label_maps["ec1"]["1"]] = 0.90
    probs["ec1"][0, label_maps["ec1"]["2"]] = 0.85
    probs["ec2"][0, label_maps["ec2"]["1.1"]] = 0.80
    probs["ec2"][0, label_maps["ec2"]["1.2"]] = 0.75
    probs["ec2"][0, label_maps["ec2"]["2.3"]] = 0.70
    probs["ec3"][0, label_maps["ec3"]["1.1.1"]] = 0.65
    probs["ec3"][0, label_maps["ec3"]["2.3.3"]] = 0.60
    probs["ec4"][0, label_maps["ec4"]["1.1.1.1"]] = 0.55
    probs["ec4"][0, label_maps["ec4"]["2.3.3.4"]] = 0.50
    # Sample 1: violation attempt (EC1=1 is 0.20 < 0.50, but EC2=1.1 is 0.90 >= 0.45)
    probs["ec1"][1, label_maps["ec1"]["1"]] = 0.20
    probs["ec2"][1, label_maps["ec2"]["1.1"]] = 0.90
    probs["ec3"][1, label_maps["ec3"]["1.1.1"]] = 0.90
    probs["ec4"][1, label_maps["ec4"]["1.1.1.1"]] = 0.90
    # Sample 2: weak EC1=3
    probs["ec1"][2, label_maps["ec1"]["3"]] = 0.30
    probs["ec2"][2, label_maps["ec2"]["3.1"]] = 0.48

    thresholds = {"ec1": 0.5, "ec2": 0.45, "ec3": 0.40, "ec4": 0.35}
    raw_viol = hierarchy_violation_rate(probs, parent_child_maps, threshold=thresholds)
    assert raw_viol > 0.0

    decoded = apply_top_down_threshold_decode(probs, thresholds, parent_child_maps, fallback_top1_ec1=False)
    assert hierarchy_violation_rate(probs, parent_child_maps, predictions=decoded) == 0.0
    assert parent_child_consistency_rate(probs, parent_child_maps, predictions=decoded) == 1.0
    # Sample 0 multi-branch & multi-sibling preserved
    assert decoded["ec1"][0, label_maps["ec1"]["1"]] == 1
    assert decoded["ec1"][0, label_maps["ec1"]["2"]] == 1
    assert decoded["ec2"][0, label_maps["ec2"]["1.1"]] == 1
    assert decoded["ec2"][0, label_maps["ec2"]["1.2"]] == 1
    assert decoded["ec2"][0, label_maps["ec2"]["2.3"]] == 1
    assert decoded["ec4"][0, label_maps["ec4"]["1.1.1.1"]] == 1
    assert decoded["ec4"][0, label_maps["ec4"]["2.3.3.4"]] == 1
    # Sample 1 violation blocked at EC2-EC4
    assert decoded["ec2"][1, label_maps["ec2"]["1.1"]] == 0
    assert decoded["ec4"][1, label_maps["ec4"]["1.1.1.1"]] == 0
    # Sample 2 all zero when fallback_top1_ec1=False, activated when True
    assert decoded["ec1"][2].sum() == 0
    decoded_fb = apply_top_down_threshold_decode(probs, thresholds, parent_child_maps, fallback_top1_ec1=True)
    assert decoded_fb["ec1"][2, label_maps["ec1"]["3"]] == 1
    assert decoded_fb["ec2"][2, label_maps["ec2"]["3.1"]] == 1

    # Beam search returns valid complete EC1-EC4 paths sorted by joint_prob
    beam_paths = decode_ec_tree_beam(
        probs, label_maps, parent_child_maps, thresholds=thresholds, beam_size=5, top_k=3
    )
    assert len(beam_paths) == n_samples
    top_s0 = beam_paths[0]
    assert len(top_s0) >= 2
    assert top_s0[0]["ec4"] == "1.1.1.1"
    assert top_s0[1]["ec4"] == "2.3.3.4"
    assert top_s0[0]["joint_prob"] >= top_s0[1]["joint_prob"]
    assert math.isclose(top_s0[0]["joint_prob"], 0.55, rel_tol=1e-6)
    assert top_s0[0]["passed_all_thresholds"] is True

    # End-to-end _compute_micro_validation_metrics with top_down_threshold + 3-fold CV
    rng = np.random.default_rng(7)
    n_val = 60
    ec_choices = ["1.1.1.1", "1.1.1.2", "1.2.1.1", "2.1.1.1", "2.3.3.4", "1.1.1.1;2.3.3.4"]
    targets = {lv: np.zeros((n_val, num_classes[lv]), dtype=np.uint8) for lv in LEVELS}
    val_probs = {lv: rng.uniform(0.01, 0.25, size=(n_val, num_classes[lv])) for lv in LEVELS}
    for i in range(n_val):
        enc = encode_ec_values(ec_choices[i % len(ec_choices)], label_maps)
        for lv in LEVELS:
            t_arr = np.asarray(enc[lv], dtype=np.uint8)
            targets[lv][i] = t_arr
            val_probs[lv][i] = np.clip(val_probs[lv][i] + 0.65 * t_arr, 0.0, 1.0)
    payload = {"val_loss": 0.2, "probs": val_probs, "targets": targets}
    mcfg = {
        "threshold": 0.5,
        "threshold_mode": "global_micro_f1",
        "core_threshold_mode": "global_micro_f1",
        "threshold_steps": 41,
        "threshold_min": 0.1,
        "threshold_max": 0.9,
        "core_threshold_cv_folds": 3,
        "threshold_calibration_seed": 42,
        "hierarchy_postprocess": "top_down_threshold",
    }
    metrics, calibrated_thr = _compute_micro_validation_metrics(payload, parent_child_maps, None, mcfg)
    assert metrics["val_hierarchy_violation_rate"] == 0.0
    assert metrics["val_hierarchy_consistency"] == 1.0
    assert metrics["val_ec4_f1_micro"] > 0.8
    assert metrics["val_threshold_cv_folds"] == 3.0
    formatted = _format_epoch_metrics({**metrics, "epoch": 1, "train_loss": 0.3}, monitor_metric="val_ec4_f1_micro", source="val")
    assert "HIERARCHY |" in formatted

    # _thresholds_from_payload must NOT force thr_ec4 >= thr_ec1 in top_down_threshold mode
    val_probs_low_ec4 = dict(val_probs)
    val_probs_low_ec4["ec4"] = val_probs["ec4"] * 0.4
    thr_map, _ = _thresholds_from_payload(
        {"val_loss": 0.2, "probs": val_probs_low_ec4, "targets": targets},
        parent_child_maps,
        mcfg,
    )
    assert float(thr_map["ec4"]) < float(thr_map["ec1"])


def test_catree_config_and_checkpoint_roundtrip(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    catree_cfg = load_config(repo_root / "configs" / "catree.yaml", profile="seed42")
    no_tc_cfg = load_config(repo_root / "configs" / "ablations" / "a07_no_tree_coupling.yaml", profile="seed42")

    assert "outputs/catree/full/seed42" in catree_cfg["storage"]["checkpoint_dir"]
    assert "outputs/catree/ablations/a07_no_tree_coupling/seed42" in no_tc_cfg["storage"]["checkpoint_dir"]

    # Verify finalized CaTree (7.18M) hyperparameters
    assert catree_cfg["model"]["label_embed_dim"] == 256
    assert catree_cfg["model"]["num_query_prototypes"] == 2
    assert catree_cfg["model"]["query_proto_temp"] == 8.0
    assert catree_cfg["model"]["parent_grad_scale"] == 0.2
    assert catree_cfg["model"]["conditional_hierarchy_mode"] == "hard_product"
    assert catree_cfg["model"]["use_conditional_hierarchy"] is True
    assert catree_cfg["model"]["use_tree_label_propagation"] is False
    assert no_tc_cfg["model"]["use_conditional_hierarchy"] is False
    assert catree_cfg["loss"]["primary_loss"] == "focal_bce"
    assert float(catree_cfg["loss"]["focal_gamma"]) == 0.0
    assert catree_cfg["loss"]["conditional_loss_type"] == "focal_bce"
    assert catree_cfg["loss"]["conditional_use_level_weights"] is True
    assert catree_cfg["loss"]["conditional_hierarchy_weight"] == 0.5
    assert catree_cfg["loss"]["within_parent_sibling_weight"] == 0.4
    assert catree_cfg["loss"]["hierarchy_consistency_weight"] == 0.0
    assert _metric_config(catree_cfg)["hierarchy_postprocess"] == "top_down_threshold"

    # Verify _make_model + _make_loss + evaluate.py checkpoint reconstruction round-trip
    batch, label_maps, parent_child_maps, num_classes = _rich_tree_batch(input_dim=48)
    small_cfg = {
        **catree_cfg,
        "model": {**catree_cfg["model"], "input_dim": 48, "hidden_dim": 64, "num_layers": 2, "heads": 4, "pool_heads": 4},
    }
    model = _make_model(small_cfg, label_maps, parent_child_maps)
    criterion = _make_loss(small_cfg, parent_child_maps, num_classes=num_classes)
    assert isinstance(model.hierarchical_reaction_conditioning, TreeConditionalReactionHead)
    assert criterion.within_parent_sibling_weight == 0.4
    assert criterion.conditional_loss_type == "focal_bce"
    assert criterion.conditional_use_level_weights is True

    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": small_cfg,
            "label_maps": label_maps,
            "parent_child_maps": parent_child_maps,
        },
        ckpt_path,
    )
    loaded_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    eval_model_cfg = {**catree_cfg, "model": loaded_ckpt["config"]["model"], "graph": loaded_ckpt["config"]["graph"]}
    rebuilt = _make_model(eval_model_cfg, label_maps, parent_child_maps)
    rebuilt.load_state_dict(loaded_ckpt["model_state_dict"], strict=True)
    rebuilt.eval()
    model.eval()
    with torch.no_grad():
        out_orig = model(batch)
        out_rebuilt = rebuilt(batch)
    for lv in LEVELS:
        assert torch.allclose(out_orig[lv], out_rebuilt[lv], atol=1e-6)
