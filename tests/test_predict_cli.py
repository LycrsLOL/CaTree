"""Unit tests for CaTree's end-to-end raw-input `predict` CLI and inference pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from catree.cli import main as cli_main
from catree.dataloader.ec_labels import build_parent_child_maps
from catree.inference import build_inference_graph, parse_fasta, run_predict
from catree.models import CaTree


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mini_checkpoint(tmp_path: Path, seed: int = 42) -> tuple[Path, Path]:
    label_maps = {
        "ec1": {"2": 0, "3": 1},
        "ec2": {"2.7": 0, "3.4": 1},
        "ec3": {"2.7.11": 0, "3.4.21": 1},
        "ec4": {"2.7.11.1": 0, "2.7.11.22": 1, "3.4.21.4": 2},
    }
    parent_child_maps = build_parent_child_maps(label_maps)
    cfg = {
        "graph": {"cutoff": 10.0},
        "model": {
            "type": "catree",
            "input_dim": 1536,
            "hidden_dim": 32,
            "num_layers": 2,
            "heads": 4,
            "dropout": 0.0,
            "input_dropout": 0.0,
            "use_input_prenorm": True,
            "use_gnn": True,
            "use_edge_encoder": True,
            "edge_rbf_dim": 16,
            "edge_hidden_dim": 16,
            "use_edge_cosine_cutoff": True,
            "use_edge_inv_distance": True,
            "use_edge_seq_sep": True,
            "use_node_contact_degree": True,
            "pre_norm": False,
            "use_ffn": False,
            "layer_scale_init": None,
            "add_self_loops": False,
            "use_residue_microenvironment_encoding": False,
            "pooling_type": "multi_head",
            "pool_heads": 4,
            "include_mean_pool": True,
            "use_level_specific_readout": False,
            "residual_mean_fusion": True,
            "use_global_esm_residual": True,
            "use_contrastive_head": False,
            "label_embed_dim": 16,
            "num_query_prototypes": 2,
            "use_tree_label_propagation": False,
            "use_hierarchical_reaction_conditioning": False,
            "use_conditional_hierarchy": True,
            "conditional_hierarchy_mode": "hard_product",
        },
        "metrics": {
            "hierarchy_fallback_top1_ec1": False,
            "hierarchy_fallback_margin_ratio": 2.0,
            "hierarchy_fallback_min_prob": 0.15,
            "hierarchy_fallback_min_prob_ratio": 0.55,
        },
    }
    torch.manual_seed(seed)
    model = CaTree(
        input_dim=1536,
        hidden_dim=32,
        num_classes={k: len(v) for k, v in label_maps.items()},
        num_layers=2,
        heads=4,
        dropout=0.0,
        input_dropout=0.0,
        use_input_prenorm=True,
        use_edge_encoder=True,
        edge_hidden_dim=16,
        use_edge_seq_sep=True,
        use_node_contact_degree=True,
        pre_norm=False,
        use_ffn=False,
        layer_scale_init=None,
        use_residue_microenvironment_encoding=False,
        pool_heads=4,
        use_level_specific_readout=False,
        residual_mean_fusion=True,
        use_global_esm_residual=True,
        label_embed_dim=16,
        num_query_prototypes=2,
        use_tree_label_propagation=False,
        use_hierarchical_reaction_conditioning=False,
        use_conditional_hierarchy=True,
        conditional_hierarchy_mode="hard_product",
        parent_child_maps=parent_child_maps,
    )
    ckpt = tmp_path / f"catree_seed{seed}.pt"
    torch.save(
        {
            "config": cfg,
            "label_maps": label_maps,
            "parent_child_maps": parent_child_maps,
            "model_state_dict": model.state_dict(),
        },
        ckpt,
    )
    thr = tmp_path / f"thresholds_seed{seed}.json"
    thr.write_text(
        json.dumps({"thresholds": {"ec1": 0.3, "ec2": 0.3, "ec3": 0.3, "ec4": 0.3}}),
        encoding="utf-8",
    )
    return ckpt, thr


def test_parse_fasta_and_graph_construction() -> None:
    fasta = REPO_ROOT / "examples" / "sample_enzyme.fasta"
    pdb = REPO_ROOT / "examples" / "sample_enzyme.pdb"
    records = parse_fasta(fasta)
    assert len(records) == 1
    pid, seq = records[0]
    assert pid == "DEMO_ENZ_01"
    assert len(seq) == 32

    emb = torch.randn(32, 1536, dtype=torch.float32)
    graph, meta = build_inference_graph(seq, pdb, embeddings=emb, cutoff=10.0, protein_id=pid)
    assert graph.x.shape == (32, 1536)
    assert graph.edge_index.shape[0] == 2 and graph.edge_index.shape[1] > 62
    assert graph.edge_attr.shape == (graph.edge_index.shape[1], 2)
    assert meta["structure_coverage"] == 1.0


def test_predict_cli_single_and_ensemble(tmp_path: Path) -> None:
    fasta = REPO_ROOT / "examples" / "sample_enzyme.fasta"
    pdb = REPO_ROOT / "examples" / "sample_enzyme.pdb"
    ckpt1, thr1 = _make_mini_checkpoint(tmp_path, seed=41)
    ckpt2, thr2 = _make_mini_checkpoint(tmp_path, seed=42)
    emb_path = tmp_path / "emb.pt"
    torch.save(torch.randn(32, 1536, dtype=torch.float16), emb_path)

    out_json = tmp_path / "pred.json"
    out_tsv = tmp_path / "pred.tsv"
    cli_main(
        [
            "predict",
            "--fasta",
            str(fasta),
            "--pdb",
            str(pdb),
            "--checkpoint",
            str(ckpt1),
            str(ckpt2),
            "--thresholds",
            str(thr1),
            str(thr2),
            "--embeddings-pt",
            str(emb_path),
            "--device",
            "cpu",
            "--output",
            str(out_json),
            "--output-tsv",
            str(out_tsv),
        ]
    )
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["num_proteins"] == 1
    assert payload["hierarchy_violation_rate"] == 0.0
    rec = payload["predictions"][0]
    assert rec["protein_id"] == "DEMO_ENZ_01"
    assert len(rec["top_ec4_candidates"]) == 3
    assert out_tsv.is_file() and "DEMO_ENZ_01" in out_tsv.read_text(encoding="utf-8")


def test_run_predict_with_custom_embedding_hook(tmp_path: Path) -> None:
    ckpt, thr = _make_mini_checkpoint(tmp_path, seed=43)
    res = run_predict(
        checkpoints=[ckpt],
        thresholds_paths=[thr],
        fasta=REPO_ROOT / "examples" / "sample_enzyme.fasta",
        pdb=REPO_ROOT / "examples" / "sample_enzyme.pdb",
        device="cpu",
        embedding_fn=lambda seq: torch.zeros((len(seq), 1536), dtype=torch.float32),
    )
    assert res["hierarchy_violation_rate"] == 0.0
    assert res["num_proteins"] == 1
