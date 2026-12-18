from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from baseline.clean_contact.config import assert_outside_home, load_config, validate_storage_paths
from baseline.clean_contact.decoding import (
    calibrate_global_micro_f1_thresholds,
    clean_maximum_separation,
    decode_clean_max_separation,
    decode_with_calibrated_thresholds,
)
from baseline.clean_contact.metrics import compute_catree_micro_metrics, summarize_seed_evaluations
from baseline.clean_contact.model import (
    FeatureStandardizer,
    LayerNormNet1,
    build_clean_contact_model,
    compute_ec_centers,
    compute_hard_negatives,
    sample_clean_triplets,
)
from catree.dataloader.ec_labels import LEVELS, build_label_maps, build_parent_child_maps


def test_storage_policy_rejects_home_paths():
    with pytest.raises(ValueError, match="Storage policy violation"):
        assert_outside_home("/home/user/weights.pt", "storage.checkpoint_dir")
    assert_outside_home("outputs/baselines/clean_contact_esm3", "storage.checkpoint_dir")


def test_all_seed_configs_load_and_pass_storage_policy():
    cfg_dir = _REPO_ROOT / "baseline" / "clean_contact" / "configs"
    for variant, expected_enc, expected_norm in [
        ("esm3", "esm3", "train_zscore"),
        ("esm2", "esm2", "none"),
    ]:
        for seed_num in (41, 42, 43):
            cfg = load_config(cfg_dir / f"train_{variant}_seed{seed_num}.yaml")
            validate_storage_paths(cfg)
            assert cfg["features"]["seq_encoder"] == expected_enc
            assert cfg["model"]["feature_norm"] == expected_norm
            assert int(cfg["train"]["seed"]) == seed_num
            assert int(cfg["train"]["epochs"]) == 100
            assert int(cfg["train"]["early_stopping_patience"]) == 20
            assert cfg["train"]["monitor_metric"] == "val_ec4_f1_micro"
            assert cfg["datasets"]["train"]["csv"].endswith(f"Seed{seed_num}.csv")
            assert "clean_contact" in cfg["storage"]["checkpoint_dir"]


def test_feature_standardizer_train_only_zscore_and_roundtrip():
    rng = np.random.default_rng(7)
    x_tr = rng.normal(0.0, 1.0, size=(64, 16)).astype(np.float32)
    # Simulate ESM-3 huge outlier channel and a zero-variance ResNet-50 channel
    x_tr[:, 0] = -7200.0 + rng.normal(0.0, 1100.0, size=64)
    x_tr[:, 10] = 0.0
    x_val = rng.normal(0.0, 1.0, size=(16, 16)).astype(np.float32)
    x_val[:, 0] = -7200.0 + rng.normal(0.0, 1100.0, size=16)
    x_val[:, 10] = 0.0

    stdzr = FeatureStandardizer(mode="train_zscore", seq_dim=8, struct_dim=8).fit(x_tr)
    z_tr = stdzr.transform(x_tr)
    assert np.isfinite(z_tr).all()
    assert abs(float(z_tr[:, 0].mean())) < 1e-4
    assert abs(float(z_tr[:, 0].std()) - 1.0) < 1e-3
    assert np.allclose(z_tr[:, 10], 0.0)

    restored = FeatureStandardizer.from_state_dict(stdzr.state_dict())
    assert np.allclose(stdzr.transform(x_val), restored.transform(x_val), atol=1e-6)


def test_layernormnet1_forward_and_gradients():
    for fusion in ("addition", "concat"):
        model = build_clean_contact_model(
            {"fusion_mode": fusion, "hidden_dim": 64, "out_dim": 32, "dropout": 0.1},
            seq_dim=24,
            struct_dim=40,
        )
        x = torch.randn(10, 64, requires_grad=True)
        out = model(x)
        assert out.shape == (10, 32)
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
    assert isinstance(
        build_clean_contact_model({"fusion_mode": "addition"}, seq_dim=1536, struct_dim=2048),
        LayerNormNet1,
    )


def test_multiec_false_negative_exclusion_in_triplet_sampling():
    torch.manual_seed(0)
    # 4 classes, 12 proteins; protein 0 carries BOTH class 0 and class 1
    n_proteins = 12
    n_classes = 4
    protein_has_ec = torch.zeros((n_proteins, n_classes), dtype=torch.bool)
    members = [
        [0, 1, 2],       # class 0 (protein 0 shared with class 1)
        [0, 3, 4, 5],    # class 1
        [6, 7, 8],       # class 2
        [9, 10, 11],     # class 3
    ]
    for c, rows in enumerate(members):
        for r in rows:
            protein_has_ec[r, c] = True

    member_tensors = [torch.tensor(m, dtype=torch.long) for m in members]
    member_counts = torch.tensor([len(m) for m in members], dtype=torch.long)
    member_offsets = torch.tensor([0, 3, 7, 10], dtype=torch.long)
    member_flat = torch.cat(member_tensors, dim=0)

    # Make class 1 the strongest hard negative for class 0 so conflict is forced repeatedly
    centers = torch.tensor(
        [[0.0, 0.0], [0.05, 0.0], [5.0, 0.0], [10.0, 0.0]], dtype=torch.float32
    )
    hn_idx, hn_probs = compute_hard_negatives(centers, top_k=3)
    ecs = torch.arange(n_classes, dtype=torch.long).repeat(200)
    anc, pos, neg = sample_clean_triplets(
        ecs,
        member_counts,
        member_offsets,
        member_flat,
        hn_idx,
        hn_probs,
        protein_has_ec=protein_has_ec,
    )
    # Reconstruct anchor classes for every sampled pair and verify zero false negatives:
    # Since sample_clean_triplets permutes jointly, verify anc and neg never share the same
    # exclusively-owned class when anc only has one class, and specifically test unpermuted logic:
    assert anc.shape == pos.shape == neg.shape == (800,)
    # Test direct non-conflict invariant for class 0 specifically (all queries = class 0)
    ecs0 = torch.zeros(500, dtype=torch.long)
    _, _, neg0 = sample_clean_triplets(
        ecs0,
        member_counts,
        member_offsets,
        member_flat,
        hn_idx,
        hn_probs,
        protein_has_ec=protein_has_ec,
    )
    assert not bool(protein_has_ec[neg0, 0].any()), "False negative sampled for multi-EC protein!"


def test_max_separation_decoding_zero_hierarchy_violation_and_catree_metrics(tmp_path: Path):
    ec_list = ["1.1.1.1", "1.1.1.2", "1.2.1.1", "2.7.1.1", "2.7.1.2", "3.2.1.6"]
    label_maps = build_label_maps(ec_list)
    parent_child_maps = build_parent_child_maps(label_maps)
    ec4_map = label_maps["ec4"]
    ec_order = [ec for ec, _ in sorted(ec4_map.items(), key=lambda kv: kv[1])]

    # Exact upstream CLEAN maximum_separation checks:
    # 1) Two close EC4s (0.1, 0.15) separated from far ones (2.0+) -> index 1
    assert clean_maximum_separation(np.array([0.10, 0.15, 2.0, 2.5, 3.0, 3.5])) == 1
    # 2) One close EC4 (0.1) separated from far ones (1.8+) -> index 0
    assert clean_maximum_separation(np.array([0.10, 1.8, 2.0, 2.5, 3.0, 3.5])) == 0
    # 3) First large gap wins over a bigger late tail gap (prevents 5-FP over-prediction!)
    assert clean_maximum_separation(
        np.array([0.10, 0.90, 0.95, 1.00, 1.05, 1.10, 2.50, 2.60, 2.70, 2.80])
    ) == 0
    # 4) Cap >= 5 returns 0 (exact upstream CLEAN rule)
    assert clean_maximum_separation(
        np.array([0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 4.0, 4.1, 4.2, 4.3])
    ) == 0
    # 5) Degenerate all-equal distances never raise IndexError
    assert clean_maximum_separation(np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])) == 0

    dists = np.array(
        [
            [0.10, 0.12, 2.5, 3.0, 3.2, 4.0],  # multi-EC: 1.1.1.1 & 1.1.1.2
            [3.0, 3.1, 2.8, 0.05, 2.5, 4.0],   # single-EC: 2.7.1.1
            [4.0, 4.2, 3.9, 3.5, 3.6, 0.08],   # single-EC: 3.2.1.6
        ],
        dtype=np.float32,
    )
    preds_ms, scores = decode_clean_max_separation(dists, ec_order, ec4_map, label_maps, top_k=6)
    targets = {
        "ec4": np.array(
            [
                [1, 1, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=np.uint8,
        ),
        "ec3": np.array(
            [
                [1, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.uint8,
        ),
        "ec2": np.array(
            [
                [1, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.uint8,
        ),
        "ec1": np.array(
            [
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
            ],
            dtype=np.uint8,
        ),
    }
    metrics_ms, micro_ms = compute_catree_micro_metrics(
        targets, scores, preds_ms, parent_child_maps, metric_prefix="test"
    )
    assert metrics_ms["test_ec4_f1_micro"] == pytest.approx(1.0)
    assert metrics_ms["test_mean_f1_micro"] == pytest.approx(1.0)
    assert metrics_ms["test_hierarchy_violation_rate"] == pytest.approx(0.0)
    assert metrics_ms["test_hierarchy_consistency"] == pytest.approx(1.0)

    # Also verify calibrated global_micro_f1 threshold & top-down decoding
    thrs = calibrate_global_micro_f1_thresholds(targets, scores)
    preds_td = decode_with_calibrated_thresholds(scores, thrs, parent_child_maps, top_down=True)
    metrics_td, _ = compute_catree_micro_metrics(
        targets, scores, preds_td, parent_child_maps, metric_prefix="test", thresholds=thrs
    )
    assert metrics_td["test_ec4_f1_micro"] == pytest.approx(1.0)
    assert metrics_td["test_hierarchy_violation_rate"] == pytest.approx(0.0)

    # Verify CaTree's summarize_seed_evaluations natively ingests our evaluation JSON schema
    for s in ("seed41", "seed42", "seed43"):
        mdir = tmp_path / s / "metrics"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "evaluation_test_best.json").write_text(
            json.dumps({"micro_summary": micro_ms}), encoding="utf-8"
        )
    agg = summarize_seed_evaluations(tmp_path, seeds=["seed41", "seed42", "seed43"], benchmarks=["test"])
    assert agg["benchmarks"]["test"]["aggregate"]["ec4"]["micro_f1"]["mean"] == pytest.approx(1.0)
    assert (tmp_path / "seed_summary.md").is_file()


def test_synthetic_end_to_end_train_eval_and_summarize(tmp_path: Path):
    """Verify full train -> best.pt -> evaluate -> summarize-seeds pipeline on synthetic data."""
    from torch_geometric.data import Data

    from baseline.clean_contact.evaluate import run_evaluate, summarize_clean_contact_seeds
    from baseline.clean_contact.train import run_train

    rng = np.random.default_rng(123)
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    ec_classes = ["1.1.1.1", "1.1.1.2", "2.7.1.1", "3.2.1.6"]

    # Build tiny synthetic dataset: 24 train (6 per EC), 8 val, 8 test, 4 ext2025
    csv_rows = ["Split,ID,PDB ID,EC,Sequence Length,Sequence,Homology Cluster ID,Year,Active Sites,Binding Sites"]
    ext_rows = ["ID,PDB ID,EC,Sequence Length,Sequence,Homology Cluster ID,Year,Active Sites,Binding Sites"]

    def _make_graph(uid: str, cls_idx: int, length: int = 32) -> None:
        # Distinctive ESM-3-like embeddings (including huge outlier channel!) + 8A contact edges
        base = np.zeros(16, dtype=np.float32)
        base[cls_idx * 4 : (cls_idx + 1) * 4] = 50.0
        base[0] -= 7000.0  # Simulate ESM-3 giant outlier channel
        x = torch.from_numpy((base[None, :] + rng.normal(0.0, 2.0, size=(length, 16))).astype(np.float16))
        src = list(range(length - 1)) + list(range(1, length))
        dst = list(range(1, length)) + list(range(length - 1))
        dists = [3.8] * len(src)
        if cls_idx % 2 == 0:
            src += [0, length - 1]
            dst += [length - 1, 0]
            dists += [6.0, 6.0]
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor([[d, 1.0] for d in dists], dtype=torch.float32)
        g = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        g.node_count = length
        torch.save(g, graph_dir / f"{uid}.pt")

    idx_counter = 0
    for split, per_cls in [("train", 6), ("val", 2), ("test", 2)]:
        for c_i, ec in enumerate(ec_classes):
            for _ in range(per_cls):
                uid = f"SYN_{split}_{idx_counter:03d}"
                idx_counter += 1
                _make_graph(uid, c_i)
                ec_str = f"{ec};{ec_classes[(c_i + 1) % 4]}" if (split == "train" and idx_counter % 7 == 0) else ec
                csv_rows.append(f"{split},{uid},,{ec_str},32,{'A'*32},HCL_{idx_counter},2020,,")

    for c_i, ec in enumerate(ec_classes):
        uid = f"SYN_EXT_{c_i:03d}"
        _make_graph(uid, c_i)
        ext_rows.append(f"{uid},,{ec},32,{'A'*32},HCL_EXT_{c_i},2025,,")

    train_csv = tmp_path / "Seed41.csv"
    ext_csv = tmp_path / "ext2025.csv"
    train_csv.write_text("\n".join(csv_rows) + "\n", encoding="utf-8")
    ext_csv.write_text("\n".join(ext_rows) + "\n", encoding="utf-8")

    # Save dummy ResNet-50 weights in tmp_path so no network download happens
    import torchvision

    rn_path = tmp_path / "pretrained" / "resnet50_dummy.pth"
    rn_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torchvision.models.resnet50(weights=None).state_dict(), rn_path)

    out_root = tmp_path / "outputs" / "clean_contact_esm3"
    seed_root = out_root / "seed41"
    cfg = {
        "storage": {
            "save_dir": str(tmp_path),
            "cache_dir": str(tmp_path / "cache"),
            "pretrained_dir": str(tmp_path / "pretrained"),
            "graph_dir": str(graph_dir),
            "project_artifact_dir": str(seed_root),
            "checkpoint_dir": str(seed_root / "checkpoints"),
            "metrics_dir": str(seed_root / "metrics"),
            "predictions_dir": str(seed_root / "predictions"),
            "manifest_dir": str(seed_root / "manifests"),
            "reproducibility_dir": str(seed_root / "reproducibility"),
        },
        "runtime_outputs": {"log_dir": str(seed_root / "logs")},
        "datasets": {
            "train": {"csv": str(train_csv), "graph_dir": str(graph_dir), "role": "train"},
            "ext2025": {"csv": str(ext_csv), "graph_dir": str(graph_dir), "role": "external_test"},
        },
        "features": {
            "seq_encoder": "esm3",
            "esm3_dim": 16,
            "esm2_model_dir": str(tmp_path / "pretrained" / "unused_esm2"),
            "resnet50_weights_path": str(rn_path),
            "torch_home_dir": str(tmp_path / "pretrained" / "torch_home"),
            "contact_cutoff_angstrom": 8.0,
            "max_native_len": 128,
            "contact_imagenet_norm": False,
            "num_workers": 0,
        },
        "model": {
            "fusion_mode": "addition",
            "hidden_dim": 32,
            "out_dim": 16,
            "dropout": 0.1,
            "feature_norm": "train_zscore",
            "init_normalize_modalities": True,
        },
        "train": {
            "split_column": "split",
            "epochs": 3,
            "triplet_steps_per_epoch": 5,
            "adaptive_rate_steps": 5,
            "reset_optimizer_on_refresh": True,
            "optimizer": "adam",
            "learning_rate": 1e-3,
            "triplet_margin": 1.0,
            "hard_neg_k": 3,
            "triplets_per_ec": 2,
            "gradient_clip_norm": 1.0,
            "exclude_multiec_false_negatives": True,
            "monitor_metric": "val_ec4_f1_micro",
            "early_stopping_patience": 5,
            "seed": 41,
            "device": "cpu",
            "distributed": False,
        },
        "metrics": {
            "maxsep_top_k": 4,
            "threshold_steps": 19,
            "threshold_min": 0.05,
            "threshold_max": 0.95,
            "core_threshold_cv_folds": 2,
            "threshold_calibration_seed": 41,
        },
        "run": {"name": "synthetic_smoke"},
    }

    # Note: tmp_path on macOS/Linux may be under /tmp (never /home)
    tr_res = run_train(cfg, device_override="cpu", distributed_override=False)
    assert tr_res["status"] == "completed"
    assert (seed_root / "checkpoints" / "best.pt").is_file()
    assert (seed_root / "metrics" / "history.jsonl").is_file()

    # Evaluate on test (count=8, bypass expected_count=2800 by monkeypatching helper)
    import baseline.clean_contact.evaluate as ev_mod

    orig_exp = ev_mod._expected_count_for_dataset
    ev_mod._expected_count_for_dataset = lambda _name: None
    try:
        ev_res = run_evaluate(cfg, benchmarks=("test", "ext2025"), device_override="cpu")
    finally:
        ev_mod._expected_count_for_dataset = orig_exp

    assert (seed_root / "metrics" / "evaluation_test_best.json").is_file()
    assert (seed_root / "metrics_calibrated" / "evaluation_test_best.json").is_file()
    assert (seed_root / "predictions" / "predictions_test.npz").is_file()
    assert ev_res["test"]["micro_summary"]["hierarchy"]["violation_rate"] == pytest.approx(0.0)

    agg = summarize_clean_contact_seeds(out_root, seeds=("seed41",), benchmarks=("test", "ext2025"))
    assert Path(agg["native"]["output_json"]).is_file()
    assert Path(agg["calibrated"]["output_json"]).is_file()

