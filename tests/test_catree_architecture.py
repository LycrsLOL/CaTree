from __future__ import annotations

import copy
import csv
from pathlib import Path

import torch
import yaml
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from catree.config import load_config
from catree.dataloader.dataset import ThinGraphDataset
from catree.dataloader.ec_labels import LEVELS, build_label_maps, build_parent_child_maps, encode_ec_values
from catree.models.edge_encoder import RBFEdgeEncoder, encode_sequence_separation
from catree.models.hierarchical_model import (
    CaTree,
    TreeConditionalReactionHead,
    _compute_node_contact_features,
)
from catree.models.pooling import MultiHeadAttentionPool
from catree.training.evaluate import _resolve_eval_metric_config, run_evaluate_all
from catree.training.losses import (
    attention_entropy_loss,
    hierarchical_supcon_loss,
    within_parent_sibling_loss,
)
from catree.training.metrics import (
    apply_top_down_threshold_decode,
    decode_ec_tree_beam,
    hierarchy_violation_rate,
    optimize_joint_top_down_thresholds,
)
from catree.training.train import (
    ModelEMA,
    _build_optimizer_param_groups,
    _cluster_sample_weights,
    _make_loss,
    _make_model,
    run_train,
)


def _synthetic_v2_batch(input_dim: int = 32, *, with_outliers: bool = True):
    ec_catalog = [
        "1.1.1.1",
        "1.1.1.2",
        "1.2.1.1",
        "2.1.1.1",
        "2.1.1.2",
        "3.1.1.1",
    ]
    sample_ecs = ["1.1.1.1;1.2.1.1", "1.1.1.2", "2.1.1.1;2.1.1.2", "3.1.1.1"]
    label_maps = build_label_maps(ec_catalog)
    parent_child_maps = build_parent_child_maps(label_maps)
    num_classes = {lv: len(label_maps[lv]) for lv in LEVELS}

    torch.manual_seed(42)
    graphs = []
    for i, ec_str in enumerate(sample_ecs):
        n = 24 + i * 4
        # Sequential backbone edges + long-range tertiary contact edges
        src_seq = torch.arange(n - 1, dtype=torch.long)
        dst_seq = src_seq + 1
        src_lr = torch.tensor([0, 2, 4, n - 1, n - 3, n - 5], dtype=torch.long)
        dst_lr = torch.tensor([n - 1, n - 3, n - 5, 0, 2, 4], dtype=torch.long)
        src = torch.cat([src_seq, dst_seq, src_lr])
        dst = torch.cat([dst_seq, src_seq, dst_lr])
        edge_index = torch.stack([src, dst], dim=0)
        n_seq_e = 2 * (n - 1)
        n_lr_e = src_lr.numel()
        dists = torch.cat([torch.full((n_seq_e,), 3.8), torch.full((n_lr_e,), 5.2)])
        is_seq = torch.cat([torch.ones(n_seq_e), torch.zeros(n_lr_e)])
        edge_attr = torch.stack([dists, is_seq], dim=1).float()

        x = torch.randn(n, input_dim, dtype=torch.float32)
        if with_outliers:
            # Simulate raw ESM-3 extreme outlier channels (±7000)
            x[:, 0] = 7000.0 if (i % 2 == 0) else -7000.0
        x = x.to(dtype=torch.float16)

        encoded = encode_ec_values(ec_str, label_maps)
        d = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        for lv in LEVELS:
            setattr(d, f"y_{lv}", torch.as_tensor(encoded[lv], dtype=torch.uint8).clone())
            setattr(d, f"y_{lv}_mask", torch.ones(num_classes[lv], dtype=torch.bool))
        graphs.append(d)

    batch = next(iter(DataLoader(graphs, batch_size=len(graphs))))
    return batch, label_maps, parent_child_maps, num_classes


def test_catree_config_and_all_ablations_ddp_grad_safety():
    repo_root = Path(__file__).resolve().parents[1]
    batch, label_maps, parent_child_maps, num_classes = _synthetic_v2_batch(input_dim=32, with_outliers=True)

    train_cfg = load_config(repo_root / "configs" / "catree.yaml", profile="seed42")
    assert train_cfg["model"]["use_input_prenorm"] is True
    assert train_cfg["model"]["use_edge_seq_sep"] is True
    assert train_cfg["model"]["use_node_contact_degree"] is True
    assert train_cfg["model"]["residual_mean_fusion"] is True
    assert train_cfg["model"]["use_level_specific_readout"] is False
    assert train_cfg["model"]["use_hierarchical_reaction_conditioning"] is False
    assert train_cfg["model"]["conditional_hierarchy_mode"] == "hard_product"
    assert train_cfg["model"]["learnable_hierarchy_power"] is False
    assert train_cfg["model"]["use_tree_label_propagation"] is False
    assert train_cfg["model"]["pre_norm"] is False
    assert train_cfg["model"]["use_ffn"] is False
    assert train_cfg["model"]["drop_path_rate"] > 0.0
    assert train_cfg["model"]["edge_drop_rate"] > 0.0
    assert train_cfg["train"]["ema"]["enabled"] is True
    assert train_cfg["train"]["decoupled_weight_decay"] is True
    assert train_cfg["train"]["data_augmentation"]["node_feature_mask"]["enabled"] is True
    assert train_cfg["train"]["data_augmentation"]["node_feature_mask"]["scope"] == "all"
    assert train_cfg["model"]["use_contrastive_head"] is True
    assert train_cfg["loss"]["asl_gamma_neg"] == 1.5
    assert train_cfg["loss"]["asl_clip"] == 0.02
    assert train_cfg["loss"]["within_parent_sibling_margin"] == 0.5
    assert train_cfg["loss"]["contrastive_weight"] == 0.1
    assert train_cfg["metrics"]["threshold_max"] == 0.995
    assert train_cfg["metrics"]["joint_threshold_optimization"] is True
    assert train_cfg["metrics"]["hierarchy_fallback_margin_ratio"] == 2.0
    assert train_cfg["train"]["cluster_sampler"]["enabled"] is True

    config_paths = [repo_root / "configs" / "catree.yaml"] + sorted(
        (repo_root / "configs" / "ablations").glob("a0*.yaml")
    )
    for cfg_path in config_paths:
        cfg = load_config(cfg_path, profile="seed42")
        cfg = copy.deepcopy(cfg)
        cfg["model"]["input_dim"] = 32
        cfg["model"]["hidden_dim"] = 32
        cfg["model"]["num_layers"] = 2
        cfg["model"]["heads"] = 4
        cfg["model"]["pool_heads"] = 4
        cfg["model"]["edge_hidden_dim"] = 16
        cfg["model"]["label_embed_dim"] = 16

        model = _make_model(cfg, label_maps, parent_child_maps)
        criterion = _make_loss(cfg, parent_child_maps, num_classes=num_classes)
        model.train()
        outputs = model(batch)
        loss = criterion(outputs, batch)
        assert torch.isfinite(loss), f"Non-finite loss for {cfg_path.name}"
        loss.backward()

        unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not unused, f"Unused parameters in {cfg_path.name} would break DDP: {unused}"
        for name, p in model.named_parameters():
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {cfg_path.name}:{name}"


def test_edge_seq_sep_batch_invariance_and_node_contact_degree():
    # Graph 1: 6 nodes; Graph 2: 20 nodes with long-range edge 0 <-> 18
    g1 = Data(
        x=torch.randn(6, 8),
        edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long),
        edge_attr=torch.tensor([[3.8, 1.0], [3.8, 1.0], [3.8, 1.0], [3.8, 1.0]], dtype=torch.float32),
    )
    g2 = Data(
        x=torch.randn(20, 8),
        edge_index=torch.tensor([[0, 1, 0, 18], [1, 0, 18, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[3.8, 1.0], [3.8, 1.0], [5.0, 0.0], [5.0, 0.0]], dtype=torch.float32),
    )
    batch = next(iter(DataLoader([g1, g2], batch_size=2)))
    sep_g2_alone = encode_sequence_separation(g2.edge_index, dtype=torch.float32)
    sep_batch = encode_sequence_separation(batch.edge_index, dtype=torch.float32)
    assert torch.allclose(sep_batch[4:], sep_g2_alone, atol=1e-6)

    enc = RBFEdgeEncoder(num_kernels=8, cutoff=10.0, extra_dim=1, hidden_dim=16, use_seq_sep=True)
    e_g2_alone = enc(g2.edge_attr, edge_index=g2.edge_index)
    e_batch = enc(batch.edge_attr, edge_index=batch.edge_index)
    assert torch.allclose(e_batch[4:], e_g2_alone, atol=1e-6)

    # Node contact features: node 0 in g2 has deg=2, close_nonlocal=1 (dist=5.0, |0-18|=18>2), longrange=1 (|0-18|=18>=12)
    # Isolated node 10 has all-zero finite features
    nc = _compute_node_contact_features(20, g2.edge_index, g2.edge_attr, dtype=torch.float32, device=torch.device("cpu"))
    assert torch.isfinite(nc).all()
    assert nc[0, 0] > 0 and nc[0, 1] > 0 and nc[0, 2] > 0 and nc[0, 3] > 0
    assert torch.allclose(nc[10], torch.zeros(4))
    # Empty edge safety
    nc_empty = _compute_node_contact_features(
        5, torch.empty((2, 0), dtype=torch.long), torch.empty((0, 2)), dtype=torch.float32, device=torch.device("cpu")
    )
    assert nc_empty.shape == (5, 4) and torch.allclose(nc_empty, torch.zeros(5, 4))


def test_pooling_residual_mean_fusion_and_fixed_level_delta():
    torch.manual_seed(0)
    x = torch.randn(20, 32)
    batch = torch.cat([torch.zeros(10, dtype=torch.long), torch.ones(10, dtype=torch.long)])

    # With attn_gate_init=0.0, residual_mean_fusion reduces exactly to out_norm(mean_pool(norm(x)))
    pool = MultiHeadAttentionPool(
        hidden_dim=32,
        num_heads=4,
        dropout=0.0,
        include_mean_pool=True,
        use_level_specific_readout=True,
        residual_mean_fusion=True,
        attn_gate_init=0.0,
        level_delta_pre_norm=True,
    )
    pool.eval()
    shared, level_reprs, weights = pool(x, batch)
    assert level_reprs is not None
    # Zero-init Pre-Norm level_delta starts at exact identity
    for lv, rep in level_reprs.items():
        assert torch.allclose(rep, shared, atol=1e-6), f"Level {lv} did not start at exact identity"

    # Tiny non-constant weight perturbation in Pre-Norm level_delta stays tiny
    # (unlike Post-LayerNorm which instantly amplifies tiny weights to unit variance!)
    with torch.no_grad():
        pool.level_delta["ec4"][1].weight.copy_(torch.randn_like(pool.level_delta["ec4"][1].weight) * 1e-4)
    shared2, level_reprs2, _ = pool(x, batch)
    delta_norm = (level_reprs2["ec4"] - shared2).norm(dim=-1).mean().item()
    assert 0.0 < delta_norm < 0.05, f"Pre-Norm level_delta should grow smoothly, got delta_norm={delta_norm}"

    # Attention entropy loss stays bounded in [0, 1] and finite
    ent_loss = attention_entropy_loss({"attention": weights, "ec1": shared}, Data(batch=batch, num_graphs=2))
    assert torch.isfinite(ent_loss) and 0.0 <= float(ent_loss.item()) <= 1.0


def test_sparse_parent_context_resists_asl_negative_noise():
    torch.manual_seed(0)
    n_parents = 179
    dim = 32
    # Construct orthogonal positive parent (idx 0) vs identical negative direction (idx 1..178)
    parent_emb = torch.zeros(n_parents, dim)
    parent_emb[0, 0] = 1.0
    parent_emb[1:, 1] = 1.0

    # Simulate ASL-clipped logits: true positive p=0.982 (logit=+4.0), 178 negatives p=0.047 (logit=-3.0)
    logits = torch.full((1, n_parents), -3.0)
    logits[0, 0] = 4.0

    # Old unsharpened average
    p_old = torch.sigmoid(logits)
    old_ctx = (p_old @ parent_emb) / p_old.sum(dim=-1, keepdim=True)
    old_pos_share = float(old_ctx[0, 0].item())

    # New Top-K=8 power=2.0 sparse parent context
    top_vals, top_idx = torch.topk(logits, k=8, dim=-1)
    top_w = torch.sigmoid(top_vals).pow(2.0)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    new_ctx = (top_w.unsqueeze(-1) * parent_emb[top_idx]).sum(dim=1)
    new_pos_share = float(new_ctx[0, 0].item())

    assert old_pos_share < 0.15, f"Expected old context to be drowned by ASL negatives, got {old_pos_share}"
    assert new_pos_share > 0.95, f"Expected sparse Top-K^2 context to preserve positive parent, got {new_pos_share}"


def test_all_scope_node_mask_and_decoupled_wd_and_ema_resume_eval(tmp_path: Path):
    graph_dir = tmp_path / "graphs"
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    graph_dir.mkdir()
    data_dir.mkdir()

    specs = [
        ("P1", "1.1.1.1", "train"),
        ("P2", "1.1.1.2", "train"),
        ("P3", "2.1.1.1", "train"),
        ("P4", "1.1.1.1;2.1.1.1", "train"),
        ("P5", "1.1.1.1", "val"),
        ("P6", "1.1.1.2", "val"),
        ("P7", "2.1.1.1", "val"),
        ("P8", "1.1.1.1", "test"),
        ("P9", "1.1.1.2", "test"),
        ("P10", "2.1.1.1", "test"),
    ]
    torch.manual_seed(11)
    for uid, _, _ in specs:
        n = 24
        src = torch.arange(n - 1, dtype=torch.long)
        dst = src + 1
        ei = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
        ea = torch.stack([torch.full((ei.size(1),), 3.8), torch.ones(ei.size(1))], dim=1).float()
        x = torch.randn(n, 16, dtype=torch.float16)
        torch.save(Data(x=x, edge_index=ei, edge_attr=ea), graph_dir / f"{uid}.pt")

    csv_path = data_dir / "Seed42.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "uniprot_id", "PDB ID", "EC", "Sequence", "Homology Cluster ID"])
        w.writeheader()
        for i, (uid, ec, sp) in enumerate(specs):
            w.writerow({"split": sp, "uniprot_id": uid, "PDB ID": "", "EC": ec, "Sequence": "A" * 24, "Homology Cluster ID": f"H{i}"})

    # Verify all-scope node feature masking without class_supports
    ds = ThinGraphDataset(
        [graph_dir / "P1.pt"],
        node_feature_mask_config={"enabled": True, "scope": "all", "apply_probability": 1.0, "mask_ratio": 0.25, "fill_value": "zero", "min_nodes": 10},
        node_feature_mask_support=None,
    )
    masked_sample = ds[0]
    assert int(masked_sample.augmentation_applied.item()) == 1
    assert int(masked_sample.augmentation_masked_nodes.item()) == 6

    cfg = {
        "mode": "train",
        "storage": {
            "save_dir": str(tmp_path),
            "project_artifact_dir": str(out_dir),
            "manifest_dir": str(out_dir / "manifests"),
            "graph_dir": str(graph_dir),
            "checkpoint_dir": str(out_dir / "checkpoints"),
            "label_map_dir": str(out_dir / "label_maps"),
            "split_dir": str(out_dir / "splits"),
            "metrics_dir": str(out_dir / "metrics"),
            "reproducibility_dir": str(out_dir / "repro"),
        },
        "runtime_outputs": {"log_dir": str(out_dir / "logs")},
        "datasets": {
            "train": {"csv": str(csv_path), "graph_dir": str(graph_dir), "output_subdir": "train", "role": "train"},
        },
        "graph": {"cutoff": 10.0},
        "model": {
            "type": "catree",
            "input_dim": 16,
            "hidden_dim": 32,
            "num_layers": 2,
            "heads": 4,
            "pool_heads": 4,
            "dropout": 0.1,
            "input_dropout": 0.0,
            "use_input_prenorm": True,
            "use_edge_seq_sep": True,
            "use_node_contact_degree": True,
            "drop_path_rate": 0.1,
            "edge_drop_rate": 0.1,
            "residual_mean_fusion": True,
            "use_level_specific_readout": False,
            "num_query_prototypes": 2,
            "use_hierarchical_reaction_conditioning": False,
            "conditional_hierarchy_mode": "power_product",
            "conditional_hierarchy_power": 0.5,
            "learnable_hierarchy_power": True,
            "use_contrastive_head": True,
            "contrastive_dim": 16,
        },
        "loss": {
            "primary_loss": "asymmetric",
            "asl_gamma_neg": 1.5,
            "asl_clip": 0.02,
            "ignore_empty_label_levels": ["ec2", "ec3", "ec4"],
            "conditional_hierarchy_weight": 0.5,
            "within_parent_sibling_weight": 0.4,
            "within_parent_sibling_margin": 0.5,
            "attention_entropy_weight": 0.005,
            "contrastive_weight": 0.1,
        },
        "metrics": {
            "profile": "micro",
            "threshold_mode": "global_micro_f1",
            "threshold_steps": 11,
            "threshold_min": 0.02,
            "threshold_max": 0.995,
            "hierarchy_postprocess": "top_down_threshold",
            "hierarchy_fallback_margin_ratio": 2.0,
            "hierarchy_fallback_min_prob": 0.15,
            "joint_threshold_optimization": True,
            "joint_threshold_ec4_weight": 0.5,
            "joint_threshold_rounds": 2,
            "progress": False,
            "full_interval": 0,
            "full_first_epoch": False,
            "full_after_training_best": True,
        },
        "train": {
            "split_strategy": "csv_column",
            "split_column": "split",
            "homology_cluster_column": "homology_cluster",
            "cluster_sampler": {"enabled": True, "power": 0.5, "min_weight": 0.25, "max_weight": 4.0, "replacement": True},
            "batch_size": 2,
            "eval_batch_size": 3,
            "epochs": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.03,
            "decoupled_weight_decay": True,
            "ema": {"enabled": True, "decay": 0.99, "warmup_steps": 5, "eval_with_ema": True},
            "data_augmentation": {
                "node_feature_mask": {
                    "enabled": True,
                    "scope": "all",
                    "apply_probability": 1.0,
                    "mask_ratio": 0.1,
                    "fill_value": "zero",
                    "min_nodes": 10,
                }
            },
            "seed": 42,
            "num_workers": 0,
            "device": "cpu",
            "amp": False,
            "distributed": False,
            "dynamic_label_encoding": True,
            "monitor_metric": "val_ec4_f1_micro",
            "monitor_mode": "max",
            "archive_metric_history_on_fresh_start": False,
        },
        "run": {"name": "v2_smoke"},
    }

    # Train 2 epochs with EMA
    res = run_train(copy.deepcopy(cfg), device_override="cpu", distributed=False)
    best_ckpt = Path(res["best_checkpoint"])
    last_ckpt = Path(res["last_checkpoint"])
    assert best_ckpt.exists() and last_ckpt.exists()

    best_payload = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    last_payload = torch.load(last_ckpt, map_location="cpu", weights_only=False)
    assert best_payload["weights_source"] == "ema"
    assert "raw_model_state_dict" in best_payload
    assert last_payload["weights_source"] == "raw"
    assert last_payload["ema_state_dict"]["num_updates"] == 4  # 2 epochs * 2 batches

    # Verify decoupled param groups split decay vs no_decay cleanly
    label_maps = best_payload["label_maps"]
    pcm = best_payload["parent_child_maps"]
    m = _make_model(cfg, label_maps, pcm)
    groups = _build_optimizer_param_groups(m, weight_decay=0.03, decoupled=True)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.03 and groups[1]["weight_decay"] == 0.0

    # Resume for epoch 3 and verify EMA counter advances cleanly
    res3 = run_train(
        copy.deepcopy(cfg),
        epochs_override=3,
        device_override="cpu",
        distributed=False,
        resume_checkpoint=str(last_ckpt),
    )
    last_payload3 = torch.load(res3["last_checkpoint"], map_location="cpu", weights_only=False)
    assert last_payload3["epoch"] == 3
    assert last_payload3["ema_state_dict"]["num_updates"] == 6

    # Verify evaluation script seamlessly loads CaTree EMA best.pt
    train_yaml = tmp_path / "train.yaml"
    train_yaml.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    eval_yaml = tmp_path / "eval.yaml"
    eval_yaml.write_text(
        yaml.safe_dump(
            {
                "extends": str(train_yaml),
                "mode": "evaluate",
                "default_profile": "test",
                "evaluate": {"checkpoint": str(best_ckpt), "device": "cpu", "allow_overwrite": True},
                "profiles": {
                    "test": {"evaluate": {"dataset": "test", "expected_num_graphs": 3, "output_filename": "evaluation_test_best.json"}},
                },
            }
        ),
        encoding="utf-8",
    )
    eval_out = run_evaluate_all(eval_yaml, ["test"])
    assert eval_out["test"]["num_graphs"] == 3
    assert eval_out["test"]["micro_summary"]["hierarchy"]["violation_rate"] == 0.0


def test_margin_fallback_joint_thresholds_and_geo_beam():
    import numpy as np

    ec_catalog = ["1.1.1.1", "1.1.1.2", "2.1.1.1", "2.1.1.2"]
    label_maps = build_label_maps(ec_catalog)
    pcm = build_parent_child_maps(label_maps)

    # Row 0: confident OOD enzyme below strict thresholds (0.75 vs 0.05 at EC1; clear margin >= 2.0 at every level)
    # Row 1: ambiguous low-confidence noise (0.18 vs 0.16 -> ratio 1.125 < 2.0 -> must stay abstained!)
    probs = {
        "ec1": np.array([[0.75, 0.05], [0.18, 0.16]], dtype=np.float64),
        "ec2": np.array([[0.65, 0.04], [0.17, 0.16]], dtype=np.float64),
        "ec3": np.array([[0.55, 0.03], [0.16, 0.15]], dtype=np.float64),
        "ec4": np.array([[0.25, 0.04, 0.02, 0.01], [0.16, 0.15, 0.14, 0.13]], dtype=np.float64),
    }
    strict_thr = {"ec1": 0.90, "ec2": 0.85, "ec3": 0.75, "ec4": 0.35}

    decoded_plain = apply_top_down_threshold_decode(probs, strict_thr, pcm)
    assert decoded_plain["ec4"].sum() == 0

    decoded_margin = apply_top_down_threshold_decode(
        probs, strict_thr, pcm, fallback_margin_ratio=2.0, fallback_min_prob=0.15
    )
    assert decoded_margin["ec1"][0, 0] == 1 and decoded_margin["ec4"][0, 0] == 1
    assert decoded_margin["ec1"][1].sum() == 0 and decoded_margin["ec4"][1].sum() == 0
    assert hierarchy_violation_rate(probs, pcm, predictions=decoded_margin) == 0.0

    # Joint coordinate ascent threshold optimization
    targets = {
        "ec1": np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.uint8),
        "ec2": np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.uint8),
        "ec3": np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.uint8),
        "ec4": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.uint8),
    }
    probs4 = {
        "ec1": np.array([[0.80, 0.05], [0.05, 0.78], [0.76, 0.08], [0.04, 0.82]], dtype=np.float64),
        "ec2": np.array([[0.75, 0.05], [0.05, 0.72], [0.70, 0.08], [0.04, 0.77]], dtype=np.float64),
        "ec3": np.array([[0.70, 0.05], [0.05, 0.68], [0.66, 0.07], [0.04, 0.72]], dtype=np.float64),
        "ec4": np.array([[0.65, 0.05, 0.02, 0.01], [0.02, 0.01, 0.62, 0.05], [0.05, 0.60, 0.02, 0.01], [0.01, 0.02, 0.05, 0.68]], dtype=np.float64),
    }
    joint_thr = optimize_joint_top_down_thresholds(
        targets, probs4, pcm, steps=51, min_threshold=0.05, max_threshold=0.95, fallback_margin_ratio=2.0, fallback_min_prob=0.15
    )
    dec_joint = apply_top_down_threshold_decode(probs4, joint_thr, pcm, fallback_margin_ratio=2.0, fallback_min_prob=0.15)
    assert hierarchy_violation_rate(probs4, pcm, predictions=dec_joint) == 0.0
    assert (dec_joint["ec4"] == targets["ec4"]).all()

    # Geo-mean beam search returns valid sorted complete EC1-EC4 paths
    beam_geo = decode_ec_tree_beam(probs, label_maps, pcm, beam_size=3, top_k=2, scoring_mode="geo_mean")
    assert len(beam_geo) == 2 and beam_geo[0][0]["ec4"] == "1.1.1.1"
    assert 0.0 < float(beam_geo[0][0]["joint_prob"]) <= 1.0


def test_margin_zlpr_supcon_ddp_and_cluster_weights(tmp_path: Path):
    batch, label_maps, pcm, num_classes = _synthetic_v2_batch(input_dim=32, with_outliers=False)
    model = CaTree(
        input_dim=32,
        hidden_dim=32,
        num_classes=num_classes,
        num_layers=2,
        heads=4,
        pool_heads=4,
        edge_hidden_dim=16,
        label_embed_dim=16,
        use_contrastive_head=True,
        contrastive_dim=16,
        parent_child_maps=pcm,
    )
    out = model(batch)
    # Margin-ZLPR strictly exceeds zero-margin ZLPR when logits are finite
    loss_m0 = within_parent_sibling_loss(out, batch, pcm, margin=0.0)
    loss_m5 = within_parent_sibling_loss(out, batch, pcm, margin=0.5)
    assert torch.isfinite(loss_m0) and torch.isfinite(loss_m5)
    assert float(loss_m5.item()) > float(loss_m0.item())

    # Hierarchical SupCon with ZERO positive pairs in batch still keeps contrastive_proj DDP-safe
    zero_y = copy.deepcopy(batch)
    zero_y.y_ec3 = torch.zeros_like(zero_y.y_ec3)
    zero_y.y_ec4 = torch.zeros_like(zero_y.y_ec4)
    sc_zero = hierarchical_supcon_loss(out, zero_y, temperature=0.1)
    assert torch.isfinite(sc_zero) and float(sc_zero.item()) == 0.0
    sc_zero.backward()
    for name, p in model.contrastive_proj.named_parameters():
        assert p.grad is not None, f"contrastive_proj.{name} missing grad on zero-pair batch"
        assert torch.isfinite(p.grad).all()

    # Cluster-balanced sampler weights give singleton clusters higher weight than big clusters
    graph_dir = tmp_path / "g"
    graph_dir.mkdir()
    csv_path = tmp_path / "clusters.csv"
    rows = [(f"BIG_{i}", "CL_BIG") for i in range(8)] + [("S1", "CL_S1"), ("S2", "CL_S2")]
    paths = []
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "uniprot_id", "PDB ID", "EC", "Sequence", "Homology Cluster ID"])
        w.writeheader()
        for uid, cid in rows:
            p = graph_dir / f"{uid}.pt"
            p.write_bytes(b"")
            paths.append(str(p))
            w.writerow({"split": "train", "uniprot_id": uid, "PDB ID": "", "EC": "1.1.1.1", "Sequence": "AAA", "Homology Cluster ID": cid})
    cfg = {
        "datasets": {"train": {"csv": str(csv_path), "graph_dir": str(graph_dir)}},
        "storage": {"graph_dir": str(graph_dir)},
        "train": {
            "homology_cluster_column": "homology_cluster",
            "cluster_sampler": {"enabled": True, "power": 0.5, "min_weight": 0.25, "max_weight": 4.0},
        },
    }
    w_vec = _cluster_sample_weights(paths, cfg, cfg["train"])
    assert w_vec is not None and w_vec.numel() == 10
    # Singleton weight should be sqrt(8) ~= 2.828x the big cluster weight
    ratio = float(w_vec[8].item() / w_vec[0].item())
    assert abs(ratio - (8.0 ** 0.5)) < 1e-4, f"Expected sqrt(8) weight ratio, got {ratio}"


def test_wall_time_handoff_resume_and_v2_eval_ablation_overrides(tmp_path: Path):
    import os
    from catree.cli import TIME_LIMIT_EXIT_CODE

    repo_root = Path(__file__).resolve().parents[1]
    # Verify eval-only v2+ ablation configs strictly override checkpoint decoding flags
    ckpt_payload = {
        "config": {
            "metrics": {
                "hierarchy_postprocess": "top_down_threshold",
                "hierarchy_fallback_margin_ratio": 2.0,
                "joint_threshold_optimization": True,
            }
        }
    }
    cfg_no_margin = load_config(repo_root / "configs" / "eval" / "eval_no_fallback.yaml", profile="test")
    mc1 = _resolve_eval_metric_config(cfg_no_margin, ckpt_payload)
    assert mc1["hierarchy_postprocess"] == "top_down_threshold"
    assert float(mc1["hierarchy_fallback_margin_ratio"]) == 0.0
    assert bool(mc1["joint_threshold_optimization"]) is True

    cfg_indep = load_config(repo_root / "configs" / "eval" / "eval_indep_threshold.yaml", profile="test")
    mc2 = _resolve_eval_metric_config(cfg_indep, ckpt_payload)
    assert mc2["hierarchy_postprocess"] == "top_down_threshold"
    assert float(mc2["hierarchy_fallback_margin_ratio"]) == 2.0
    assert bool(mc2["joint_threshold_optimization"]) is False

    cfg_no_td = load_config(repo_root / "configs" / "eval" / "eval_flat_no_topdown.yaml", profile="test")
    mc3 = _resolve_eval_metric_config(cfg_no_td, ckpt_payload)
    assert mc3["hierarchy_postprocess"] == "none"

    # End-to-end soft wall-time handoff (4h A100 rotation) -> pause at epoch 1 -> resume to epoch 3
    graph_dir = tmp_path / "graphs"
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    graph_dir.mkdir()
    data_dir.mkdir()

    specs = [
        ("P1", "1.1.1.1", "train"),
        ("P2", "1.1.1.2", "train"),
        ("P3", "2.1.1.1", "train"),
        ("P4", "1.1.1.1", "val"),
        ("P5", "2.1.1.1", "val"),
        ("P6", "1.1.1.1", "test"),
    ]
    torch.manual_seed(7)
    for uid, _, _ in specs:
        n = 16
        src = torch.arange(n - 1, dtype=torch.long)
        dst = src + 1
        ei = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
        ea = torch.stack([torch.full((ei.size(1),), 3.8), torch.ones(ei.size(1))], dim=1).float()
        x = torch.randn(n, 16, dtype=torch.float16)
        torch.save(Data(x=x, edge_index=ei, edge_attr=ea), graph_dir / f"{uid}.pt")

    csv_path = data_dir / "Seed42.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "uniprot_id", "PDB ID", "EC", "Sequence", "Homology Cluster ID"])
        w.writeheader()
        for i, (uid, ec, sp) in enumerate(specs):
            w.writerow({"split": sp, "uniprot_id": uid, "PDB ID": "", "EC": ec, "Sequence": "A" * 16, "Homology Cluster ID": f"H{i}"})

    cfg = {
        "mode": "train",
        "storage": {
            "save_dir": str(tmp_path),
            "project_artifact_dir": str(out_dir),
            "manifest_dir": str(out_dir / "manifests"),
            "graph_dir": str(graph_dir),
            "checkpoint_dir": str(out_dir / "checkpoints"),
            "label_map_dir": str(out_dir / "label_maps"),
            "split_dir": str(out_dir / "splits"),
            "metrics_dir": str(out_dir / "metrics"),
            "reproducibility_dir": str(out_dir / "repro"),
        },
        "runtime_outputs": {"log_dir": str(out_dir / "logs")},
        "datasets": {"train": {"csv": str(csv_path), "graph_dir": str(graph_dir), "output_subdir": "train", "role": "train"}},
        "graph": {"cutoff": 10.0},
        "model": {
            "type": "catree",
            "input_dim": 16,
            "hidden_dim": 16,
            "num_layers": 1,
            "heads": 2,
            "pool_heads": 2,
            "edge_hidden_dim": 8,
            "label_embed_dim": 8,
            "use_input_prenorm": True,
            "use_edge_seq_sep": True,
            "use_node_contact_degree": True,
            "use_contrastive_head": True,
            "contrastive_dim": 8,
        },
        "loss": {"primary_loss": "asymmetric", "contrastive_weight": 0.1},
        "metrics": {"profile": "micro", "threshold_steps": 5, "full_after_training_best": True},
        "train": {
            "split_strategy": "csv_column",
            "split_column": "split",
            "batch_size": 2,
            "eval_batch_size": 2,
            "epochs": 3,
            "learning_rate": 1e-3,
            "ema": {"enabled": True, "decay": 0.99, "warmup_steps": 2, "eval_with_ema": True},
            "seed": 42,
            "num_workers": 0,
            "device": "cpu",
            "amp": False,
            "distributed": False,
            "dynamic_label_encoding": True,
            "archive_metric_history_on_fresh_start": False,
        },
        "run": {"name": "wall_handoff_smoke"},
    }

    assert TIME_LIMIT_EXIT_CODE == 75
    prev_env = os.environ.get("CATREE_MAX_WALL_SECONDS")
    try:
        # Force soft wall-time exit right after Epoch 1
        os.environ["CATREE_MAX_WALL_SECONDS"] = "0.0001"
        res_pause = run_train(copy.deepcopy(cfg), device_override="cpu", distributed=False)
        assert res_pause["status"] == "time_limit_reached"
        assert res_pause["last_completed_epoch"] == 1
        assert res_pause["best_full_metrics_computed"] is False
        assert Path(res_pause["last_checkpoint"]).exists()

        # Resume on a "fresh card" with plenty of budget and finish epochs 2..3
        os.environ["CATREE_MAX_WALL_SECONDS"] = "3600"
        res_done = run_train(
            copy.deepcopy(cfg),
            device_override="cpu",
            distributed=False,
            resume_checkpoint="last",
        )
        assert res_done["status"] == "completed"
        assert res_done["last_completed_epoch"] == 3
        assert res_done["best_full_metrics_computed"] is True
    finally:
        if prev_env is None:
            os.environ.pop("CATREE_MAX_WALL_SECONDS", None)
        else:
            os.environ["CATREE_MAX_WALL_SECONDS"] = prev_env


def test_gnn_gradient_checkpointing_equivalence() -> None:
    """Verify CATREE_GRAD_CHECKPOINTING=all/prefix3/even matches uncheckpointed forward & grads."""
    import os

    repo_root = Path(__file__).resolve().parents[1]
    batch, label_maps, parent_child_maps, num_classes = _synthetic_v2_batch(input_dim=32, with_outliers=True)
    base_cfg = copy.deepcopy(load_config(repo_root / "configs" / "catree.yaml", profile="seed42"))
    base_cfg["model"]["input_dim"] = 32
    base_cfg["model"]["hidden_dim"] = 32
    base_cfg["model"]["num_layers"] = 4
    base_cfg["model"]["heads"] = 4
    base_cfg["model"]["pool_heads"] = 4
    base_cfg["model"]["edge_hidden_dim"] = 16
    base_cfg["model"]["label_embed_dim"] = 16

    def _build() -> tuple[CaTree, object]:
        torch.manual_seed(777)
        m = _make_model(base_cfg, label_maps, parent_child_maps)
        crit = _make_loss(base_cfg, parent_child_maps, num_classes=num_classes)
        return m, crit

    prev = os.environ.get("CATREE_GRAD_CHECKPOINTING")
    try:
        os.environ["CATREE_GRAD_CHECKPOINTING"] = "0"
        m_ref, crit_ref = _build()
        m_ref.train()
        torch.manual_seed(999)
        out_ref = m_ref(batch)
        loss_ref = crit_ref(out_ref, batch)
        loss_ref.backward()

        for mode in ("all", "prefix3", "even"):
            os.environ["CATREE_GRAD_CHECKPOINTING"] = mode
            m_ck, crit_ck = _build()
            m_ck.train()
            torch.manual_seed(999)
            out_ck = m_ck(batch)
            loss_ck = crit_ck(out_ck, batch)
            loss_ck.backward()

            assert torch.allclose(loss_ref, loss_ck, atol=1e-5, rtol=1e-4), (
                f"Loss mismatch for mode={mode}: {loss_ref.item()} vs {loss_ck.item()}"
            )
            for lvl in LEVELS:
                assert torch.allclose(out_ref[lvl], out_ck[lvl], atol=1e-5, rtol=1e-4), (
                    f"Forward mismatch for mode={mode}, level={lvl}"
                )
            assert torch.allclose(out_ref["contrastive_embed"], out_ck["contrastive_embed"], atol=1e-5, rtol=1e-4)
            for (name, p_ref), (_, p_ck) in zip(m_ref.named_parameters(), m_ck.named_parameters()):
                assert (p_ref.grad is None) == (p_ck.grad is None), f"Grad presence mismatch on {name}"
                if p_ref.grad is not None:
                    assert torch.allclose(p_ref.grad, p_ck.grad, atol=1e-4, rtol=1e-3), (
                        f"Grad mismatch for mode={mode} on {name}: max_diff={(p_ref.grad - p_ck.grad).abs().max().item()}"
                    )

        # Eval mode works cleanly even with env enabled
        os.environ["CATREE_GRAD_CHECKPOINTING"] = "all"
        m_ref.eval()
        with torch.no_grad():
            out_eval = m_ref(batch)
            assert torch.isfinite(out_eval["ec4"]).all()
    finally:
        if prev is None:
            os.environ.pop("CATREE_GRAD_CHECKPOINTING", None)
        else:
            os.environ["CATREE_GRAD_CHECKPOINTING"] = prev


