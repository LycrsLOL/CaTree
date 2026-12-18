from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch
import yaml
from torch_geometric.data import Data

from catree.config import list_config_profiles, load_config
from catree.dataloader.label_repair import (
    dataset_graph_dir,
    graph_path_for_row,
    normalize_csv_row,
    normalize_pdb_id,
    read_csv_rows,
)
from catree.training.evaluate import run_evaluate, run_evaluate_all, summarize_seed_evaluations
from catree.training.train import load_or_create_splits, run_train


def _make_dummy_graph(path: Path, input_dim: int = 16, num_nodes: int = 8) -> None:
    x = torch.randn(num_nodes, input_dim, dtype=torch.float16)
    src = torch.arange(num_nodes - 1, dtype=torch.long)
    dst = src + 1
    edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
    edge_attr = torch.ones((edge_index.size(1), 2), dtype=torch.float32)
    # Include intentionally wrong legacy y_ec4 size (2000) to verify dynamic_label_encoding overrides it
    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y_ec1=torch.zeros(7, dtype=torch.float32),
        y_ec2=torch.zeros(71, dtype=torch.float32),
        y_ec3=torch.zeros(235, dtype=torch.float32),
        y_ec4=torch.zeros(2000, dtype=torch.float32),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)


def test_normalize_pdb_id_and_csv_schema_variants():
    assert normalize_pdb_id("3E+74") == "3e74"
    assert normalize_pdb_id("5E+26") == "5e26"
    assert normalize_pdb_id("1E+25") == "1e25"
    assert normalize_pdb_id("AON\xa08.00") == "8AON"
    assert normalize_pdb_id("BAM\xa01.00") == "1BAM"
    assert normalize_pdb_id("1H1L;1QGU;1QH1;1QH8") == "1H1L;1QGU;1QH1;1QH8"
    assert normalize_pdb_id("4psc") == "4psc"
    assert normalize_pdb_id("") is None

    # Seed41 schema: Split, ID, PDB ID, EC, Sequence, Homology Cluster ID
    r41 = normalize_csv_row(
        {
            "Split": "Train",
            "ID": "A8K4C2",
            "PDB ID": "AON\xa08.00",
            "EC": "3.2.1.6",
            "Sequence": "MKVLA",
            "Homology Cluster ID": "HCL_001",
        }
    )
    assert r41["split"] == "train"
    assert r41["uniprot_id"] == "A8K4C2"
    assert r41["pdb_id"] == "8AON"
    assert r41["ec_numbers"] == "3.2.1.6"
    assert r41["sequence"] == "MKVLA"
    assert r41["homology_cluster"] == "HCL_001"

    # Seed42 schema: split, uniprot_id, PDB ID, EC
    r42 = normalize_csv_row(
        {
            "split": "val",
            "uniprot_id": "P77671",
            "PDB ID": "3E+74",
            "EC": "1.1.1.1;1.1.1.2",
            "Sequence": "MKVLA",
            "Homology Cluster ID": "HCL_002",
        }
    )
    assert r42["split"] == "val"
    assert r42["uniprot_id"] == "P77671"
    assert r42["pdb_id"] == "3e74"
    assert r42["ec_numbers"] == "1.1.1.1;1.1.1.2"

    # ext2026 schema: no split, underscore RefSeq ID, multi-PDB semicolon ID
    r_ext = normalize_csv_row(
        {
            "ID": "O50330",
            "PDB ID": "7O41;7O43;7OIU;8RTB;8RTD",
            "EC": "2.7.1.-",
            "Sequence": "MKVLA",
            "Homology Cluster ID": "HCL_999",
        }
    )
    assert "split" not in r_ext
    assert r_ext["uniprot_id"] == "O50330"
    assert r_ext["pdb_id"] == "7O41;7O43;7OIU;8RTB;8RTD"
    assert r_ext["ec_numbers"] == "2.7.1.-"


def test_repo_3seed_and_external_configs():
    repo_root = Path(__file__).resolve().parents[1]
    assert list_config_profiles(repo_root / "configs" / "catree.yaml") == ["seed41", "seed42", "seed43"]

    for num in (41, 42, 43):
        seed_name = f"seed{num}"
        train_cfg = load_config(repo_root / "configs" / "catree.yaml", profile=seed_name)
        prof_cfg = load_config(repo_root / "configs" / "catree.yaml", profile=seed_name)
        assert train_cfg["train"]["seed"] == num
        assert prof_cfg["train"]["seed"] == num
        assert train_cfg["datasets"]["train"]["csv"].endswith(f"data/Seed{num}.csv")
        assert train_cfg["datasets"]["ext2025"]["csv"].endswith("data/ext2025.csv")
        assert train_cfg["datasets"]["ext2026"]["csv"].endswith("data/ext2026.csv")
        assert train_cfg["train"]["split_strategy"] == "csv_column"
        assert train_cfg["train"]["dynamic_label_encoding"] is True
        assert seed_name in train_cfg["storage"]["checkpoint_dir"]
        assert seed_name in train_cfg["storage"]["split_dir"]
        assert seed_name in train_cfg["storage"]["label_map_dir"]

        eval_path = repo_root / "configs" / "eval" / "eval_primary_scaled_fallback.yaml"
        assert list_config_profiles(eval_path) == ["test", "ext2025", "ext2026"]
        e_test = load_config(eval_path, profile="test")
        e_2025 = load_config(eval_path, profile="ext2025")
        e_2026 = load_config(eval_path, profile="ext2026")
        assert e_test["evaluate"]["dataset"] == "test" and e_test["evaluate"]["expected_num_graphs"] == 2800
        assert e_2025["evaluate"]["dataset"] == "ext2025" and e_2025["evaluate"]["expected_num_graphs"] == 143
        assert e_2026["evaluate"]["dataset"] == "ext2026" and e_2026["evaluate"]["expected_num_graphs"] == 295
        assert e_test["datasets"]["train"]["csv"].endswith("data/Seed42.csv")


def test_end_to_end_3seed_train_eval_ext_and_summary(tmp_path: Path):
    graph_dir = tmp_path / "shared_graphs"
    data_dir = tmp_path / "data"
    out_root = tmp_path / "outputs" / "full"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Create graphs for 12 training proteins + 3 ext2025 + 3 ext2026 (including special IDs/PDBs)
    protein_specs = [
        ("P_TR1", "", "1.1.1.1", "HCL_1"),
        ("P_TR2", "3E+74", "1.1.1.2", "HCL_2"),
        ("P_TR3", "AON\xa08.00", "2.1.1.1", "HCL_3"),
        ("NP_001311373.1", "", "2.1.1.2", "HCL_4"),
        ("P_TR5", "1H1L;1QGU;1QH1;1QH8", "1.1.1.1;2.1.1.1", "HCL_5"),
        ("P_TR6", "", "1.1.1.2", "HCL_6"),
        ("P_VA1", "", "1.1.1.1", "HCL_7"),
        ("P_VA2", "", "1.1.1.2", "HCL_8"),
        ("P_VA3", "", "2.1.1.1;2.1.1.2", "HCL_9"),
        ("P_TE1", "", "1.1.1.1", "HCL_10"),
        ("P_TE2", "", "1.1.1.2", "HCL_11"),
        ("P_TE3", "", "2.1.1.1;2.1.1.2", "HCL_12"),
    ]
    for uid, raw_pdb, _, _ in protein_specs:
        pdb = normalize_pdb_id(raw_pdb)
        fname = f"{uid}_{pdb}.pt" if pdb else f"{uid}.pt"
        _make_dummy_graph(graph_dir / fname, input_dim=16)

    ext2025_specs = [
        ("E25_1", "", "1.1.1.1", "HCL_201"),
        ("E25_2", "", "2.1.1.-", "HCL_202"),       # partial EC4
        ("WP_250590226.1", "", "1.1.1.99", "HCL_203"),  # unseen EC4
    ]
    for uid, raw_pdb, _, _ in ext2025_specs:
        pdb = normalize_pdb_id(raw_pdb)
        fname = f"{uid}_{pdb}.pt" if pdb else f"{uid}.pt"
        _make_dummy_graph(graph_dir / fname, input_dim=16)

    ext2026_specs = [
        ("WP_462570469.1", "", "1.1.1.2", "HCL_301"),
        ("O50330", "7O41;7O43;7OIU;8RTB;8RTD", "2.1.1.1", "HCL_302"),
        ("E26_3", "", "2.1.99.99", "HCL_303"),     # unseen EC3 & EC4
    ]
    for uid, raw_pdb, _, _ in ext2026_specs:
        pdb = normalize_pdb_id(raw_pdb)
        fname = f"{uid}_{pdb}.pt" if pdb else f"{uid}.pt"
        _make_dummy_graph(graph_dir / fname, input_dim=16)

    # Write ext2025.csv and ext2026.csv
    for fname, specs in (("ext2025.csv", ext2025_specs), ("ext2026.csv", ext2026_specs)):
        with (data_dir / fname).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["ID", "PDB ID", "EC", "Sequence", "Homology Cluster ID"])
            w.writeheader()
            for uid, pdb, ec, hcl in specs:
                w.writerow({"ID": uid, "PDB ID": pdb, "EC": ec, "Sequence": "MKVLAIGST", "Homology Cluster ID": hcl})

    # Write Seed41 (Split/ID), Seed42 (split/uniprot_id), Seed43 (split/ID)
    seed_schemas = {
        41: ("Split", "ID"),
        42: ("split", "uniprot_id"),
        43: ("split", "ID"),
    }
    eval_cfg_paths: dict[int, Path] = {}
    ckpt_paths: dict[int, Path] = {}

    for seed_num, (split_col, id_col) in seed_schemas.items():
        seed_name = f"seed{seed_num}"
        csv_path = data_dir / f"Seed{seed_num}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=[split_col, id_col, "PDB ID", "EC", "Sequence", "Homology Cluster ID"])
            w.writeheader()
            for idx, (uid, pdb, ec, hcl) in enumerate(protein_specs):
                sp = "train" if idx < 6 else ("val" if idx < 9 else "test")
                w.writerow({split_col: sp, id_col: uid, "PDB ID": pdb, "EC": ec, "Sequence": "MKVLAIGST", "Homology Cluster ID": hcl})

        seed_out = out_root / seed_name
        train_cfg = {
            "mode": "train",
            "storage": {
                "save_dir": str(tmp_path / "catree_data"),
                "project_artifact_dir": str(seed_out),
                "manifest_dir": str(seed_out / "manifests"),
                "graph_dir": str(graph_dir),
                "checkpoint_dir": str(seed_out / "checkpoints"),
                "label_map_dir": str(tmp_path / "label_maps" / seed_name),
                "split_dir": str(tmp_path / "splits" / seed_name),
                "metrics_dir": str(seed_out / "metrics"),
                "reproducibility_dir": str(seed_out / "reproducibility"),
            },
            "runtime_outputs": {"log_dir": str(seed_out / "logs")},
            "datasets": {
                "train": {"csv": str(csv_path), "graph_dir": str(graph_dir), "output_subdir": "train", "role": "train"},
                "ext2025": {"csv": str(data_dir / "ext2025.csv"), "graph_dir": str(graph_dir), "role": "external_test"},
                "ext2026": {"csv": str(data_dir / "ext2026.csv"), "graph_dir": str(graph_dir), "role": "external_test"},
            },
            "graph": {"cutoff": 10.0},
            "model": {
                "type": "catree",
                "input_dim": 16,
                "hidden_dim": 32,
                "num_layers": 2,
                "heads": 4,
                "pool_heads": 4,
                "dropout": 0.0,
                "input_dropout": 0.0,
            },
            "loss": {
                "primary_loss": "asymmetric",
                "ignore_empty_label_levels": ["ec2", "ec3", "ec4"],
                "hierarchy_consistency_weight": 0.01,
                "conditional_hierarchy_weight": 0.02,
            },
            "metrics": {
                "profile": "micro",
                "threshold_mode": "global_micro_f1",
                "core_threshold_mode": "global_micro_f1",
                "threshold_steps": 11,
                "core_threshold_cv_folds": 2,
                "threshold_calibration_seed": seed_num,
                "progress": False,
                "full_interval": 0,
                "full_first_epoch": False,
                "full_after_training_best": False,
            },
            "train": {
                "split_strategy": "csv_column",
                "split_column": "split",
                "homology_cluster_column": "homology_cluster",
                "pdb_graph_selection": {"enabled": False},
                "batch_size": 3,
                "eval_batch_size": 3,
                "epochs": 1,
                "learning_rate": 1e-3,
                "seed": seed_num,
                "num_workers": 0,
                "device": "cpu",
                "amp": False,
                "distributed": False,
                "dynamic_label_encoding": True,
                "monitor_metric": "val_ec4_f1_micro",
                "monitor_mode": "max",
                "archive_metric_history_on_fresh_start": False,
            },
            "run": {"name": f"full_{seed_name}"},
        }

        splits = load_or_create_splits(train_cfg)
        assert len(splits["train"]) == 6
        assert len(splits["val"]) == 3
        assert len(splits["test"]) == 3
        assert dataset_graph_dir(train_cfg, "train") == graph_dir

        train_summary = run_train(train_cfg, epochs_override=1, device_override="cpu", distributed=False)
        best_ckpt = Path(train_summary["best_checkpoint"])
        assert best_ckpt.exists()
        ckpt_paths[seed_num] = best_ckpt

        # Write eval YAML and evaluate test + ext2025 + ext2026 in one pass
        train_yaml = tmp_path / f"train_{seed_name}.yaml"
        train_yaml.write_text(yaml.safe_dump(train_cfg), encoding="utf-8")
        eval_yaml = tmp_path / f"evaluate_{seed_name}.yaml"
        eval_yaml.write_text(
            yaml.safe_dump(
                {
                    "extends": str(train_yaml),
                    "mode": "evaluate",
                    "default_profile": "test",
                    "evaluate": {"checkpoint": str(best_ckpt), "device": "cpu", "allow_overwrite": True},
                    "profiles": {
                        "test": {"evaluate": {"dataset": "test", "expected_num_graphs": 3, "output_filename": "evaluation_test_best.json"}},
                        "ext2025": {"evaluate": {"dataset": "ext2025", "expected_num_graphs": 3, "output_filename": "evaluation_ext2025.json"}},
                        "ext2026": {"evaluate": {"dataset": "ext2026", "expected_num_graphs": 3, "output_filename": "evaluation_ext2026.json"}},
                    },
                }
            ),
            encoding="utf-8",
        )
        eval_cfg_paths[seed_num] = eval_yaml

        eval_results = run_evaluate_all(eval_yaml, ["test", "ext2025", "ext2026"])
        assert set(eval_results.keys()) == {"test", "ext2025", "ext2026"}
        assert eval_results["test"]["num_graphs"] == 3
        assert eval_results["ext2025"]["num_graphs"] == 3
        assert eval_results["ext2026"]["num_graphs"] == 3
        # ext2025: 1 in-vocab EC4, 1 partial EC4, 1 OOV EC4
        cov25 = eval_results["ext2025"]["label_coverage"]["ec4"]
        assert cov25["in_vocab_rows"] == 1
        assert cov25["oov_only_rows"] == 1
        assert cov25["partial_or_unannotated_rows"] == 1
        # ext2026: 2 in-vocab EC3/EC4, 1 OOV EC3/EC4
        cov26 = eval_results["ext2026"]["label_coverage"]["ec3"]
        assert cov26["in_vocab_rows"] == 2
        assert cov26["oov_only_rows"] == 1

    # Cross-seed safety guard: evaluating seed41 checkpoint with seed42 config must raise ValueError
    with pytest.raises(ValueError, match="does not match evaluation config"):
        run_evaluate(load_config(eval_cfg_paths[42], profile="test"), checkpoint=str(ckpt_paths[41]))

    # Summarize all 3 seeds across test, ext2025, ext2026
    summary = summarize_seed_evaluations(
        out_root,
        seeds=["seed41", "seed42", "seed43"],
        benchmarks=["test", "ext2025", "ext2026"],
    )
    assert Path(summary["output_json"]).exists()
    assert Path(summary["output_md"]).exists()
    loaded = json.loads(Path(summary["output_json"]).read_text(encoding="utf-8"))
    for bench in ("test", "ext2025", "ext2026"):
        assert loaded["benchmarks"][bench]["found_seeds"] == ["seed41", "seed42", "seed43"]
        assert loaded["benchmarks"][bench]["missing_seeds"] == []
        assert loaded["benchmarks"][bench]["aggregate"]["ec4"]["micro_f1"]["n"] == 3
    md_text = Path(summary["output_md"]).read_text(encoding="utf-8")
    assert "## Benchmark: `ext2025`" in md_text
    assert "## Benchmark: `ext2026`" in md_text
