#!/usr/bin/env python3
"""Minimal runnable end-to-end CaTree prediction demo (`FASTA + PDB -> EC1-EC4`).

Two usage modes:
  1. Zero-download offline smoke test (default): builds a tiny CaTree checkpoint with random
     weights and synthetic 1,536D embeddings and runs the exact `python -m catree.cli predict`
     pipeline on `examples/sample_enzyme.fasta` + `examples/sample_enzyme.pdb` in < 2 seconds.
  2. Real inference with pretrained Seed 41-43 Zenodo checkpoints + frozen `esm3-sm-open-v1`:
       python examples/run_predict_demo.py \
         --checkpoint path/to/catree_seed42.pt \
         --thresholds path/to/thresholds_seed42.json \
         --fasta my_enzyme.fasta --pdb my_enzyme.pdb --device cuda
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from catree.dataloader.ec_labels import build_parent_child_maps
from catree.models import CaTree


def _build_offline_demo_artifacts(work_dir: Path) -> tuple[Path, Path, Path]:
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
            "hidden_dim": 64,
            "num_layers": 2,
            "heads": 4,
            "dropout": 0.0,
            "input_dropout": 0.0,
            "use_input_prenorm": True,
            "use_gnn": True,
            "use_edge_encoder": True,
            "edge_rbf_dim": 16,
            "edge_hidden_dim": 32,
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
            "label_embed_dim": 32,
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
    torch.manual_seed(42)
    model = CaTree(
        input_dim=1536,
        hidden_dim=64,
        num_classes={k: len(v) for k, v in label_maps.items()},
        num_layers=2,
        heads=4,
        dropout=0.0,
        input_dropout=0.0,
        use_input_prenorm=True,
        use_edge_encoder=True,
        edge_hidden_dim=32,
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
        label_embed_dim=32,
        num_query_prototypes=2,
        use_tree_label_propagation=False,
        use_hierarchical_reaction_conditioning=False,
        use_conditional_hierarchy=True,
        conditional_hierarchy_mode="hard_product",
        parent_child_maps=parent_child_maps,
    )
    ckpt_path = work_dir / "demo_catree.pt"
    torch.save(
        {
            "config": cfg,
            "label_maps": label_maps,
            "parent_child_maps": parent_child_maps,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    thr_path = work_dir / "demo_thresholds.json"
    thr_path.write_text(
        json.dumps(
            {
                "thresholds": {"ec1": 0.35, "ec2": 0.35, "ec3": 0.35, "ec4": 0.35},
                "decoding": {
                    "hierarchy_fallback_margin_ratio": 2.0,
                    "hierarchy_fallback_min_prob": 0.15,
                    "hierarchy_fallback_min_prob_ratio": 0.55,
                },
            },
            indent=2,
        )
    )
    emb_path = work_dir / "demo_esm3_emb.pt"
    torch.save(torch.randn(32, 1536, dtype=torch.float16), emb_path)
    return ckpt_path, thr_path, emb_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CaTree end-to-end FASTA + PDB prediction demo.")
    parser.add_argument("--fasta", default=str(REPO_ROOT / "examples" / "sample_enzyme.fasta"))
    parser.add_argument("--pdb", default=str(REPO_ROOT / "examples" / "sample_enzyme.pdb"))
    parser.add_argument("--checkpoint", nargs="+", help="Pretrained CaTree checkpoint(s) (omit for offline smoke demo).")
    parser.add_argument("--thresholds", nargs="+", help="Optional calibrated threshold JSON file(s).")
    parser.add_argument("--esm3-weights", help="Optional local path to esm3_sm_open_v1.pth.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.checkpoint:
        cmd = [
            sys.executable,
            "-m",
            "catree.cli",
            "predict",
            "--fasta",
            args.fasta,
            "--pdb",
            args.pdb,
            "--checkpoint",
            *args.checkpoint,
            "--device",
            args.device,
        ]
        if args.thresholds:
            cmd.extend(["--thresholds", *args.thresholds])
        if args.esm3_weights:
            cmd.extend(["--esm3-weights", args.esm3_weights])
        return subprocess.run(cmd, check=False).returncode

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        ckpt_path, thr_path, emb_path = _build_offline_demo_artifacts(work)
        out_json = work / "demo_predictions.json"
        out_tsv = work / "demo_predictions.tsv"
        cmd = [
            sys.executable,
            "-m",
            "catree.cli",
            "predict",
            "--fasta",
            args.fasta,
            "--pdb",
            args.pdb,
            "--checkpoint",
            str(ckpt_path),
            "--thresholds",
            str(thr_path),
            "--embeddings-pt",
            str(emb_path),
            "--device",
            "cpu",
            "--output",
            str(out_json),
            "--output-tsv",
            str(out_tsv),
        ]
        print("Running offline CaTree CLI demo:", " ".join(cmd))
        res = subprocess.run(cmd, check=True)
        print("\n--- Structured JSON Output ---")
        print(out_json.read_text(encoding="utf-8"))
        return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
