from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from catree.config import dataset_resource_dirs
from catree.dataloader.graph_builder import build_edges_from_coords
from catree.dataloader.prepare_graphs import prepare_graphs_without_completion
from catree.dataloader.structure_selector import (
    find_predicted_structure,
    select_structure_without_completion,
)

AA1_TO_3 = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}


def _write_mmcif(
    path: Path,
    seq: str,
    *,
    resseq_list: list[int] | None = None,
    use_mse: bool = False,
    x_offset: float = 0.0,
) -> Path:
    lines = [
        "data_TEST",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
    ]
    for i, aa in enumerate(seq):
        resseq = resseq_list[i] if resseq_list is not None else i + 1
        resname = "MSE" if (use_mse and aa == "M") else AA1_TO_3[aa]
        grp = "HETATM" if resname == "MSE" else "ATOM"
        x = x_offset + 3.8 * i
        lines.append(f"{grp} {i+1} CA . {resname} A {resseq} {x:.3f} 0.000 0.000")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_strict_complete_experimental_selected(tmp_path: Path):
    seq = "MKVLAIGST"
    crystal = _write_mmcif(tmp_path / "exp.cif", seq, use_mse=True, x_offset=10.0)
    predicted = _write_mmcif(tmp_path / "pred.cif", seq, x_offset=100.0)

    sel = select_structure_without_completion(seq, crystal_path=crystal, predicted_path=predicted)
    assert sel is not None
    assert sel.structure_source == "experimental"
    assert sel.selection_reason == "complete_experimental"
    assert sel.structure_path == crystal
    assert sel.aligned_residues == len(seq)
    assert sel.missing_residues == 0
    assert sel.internal_gaps == 0
    assert np.isclose(sel.coords[0, 0], 10.0)


def test_complete_experimental_with_expression_tag_selected(tmp_path: Path):
    seq = "MKVLAIGST"
    tagged_seq = "HHHHHH" + seq + "GG"
    crystal = _write_mmcif(tmp_path / "exp_tagged.cif", tagged_seq, x_offset=0.0)
    predicted = _write_mmcif(tmp_path / "pred.cif", seq, x_offset=200.0)

    sel = select_structure_without_completion(seq, crystal_path=crystal, predicted_path=predicted)
    assert sel is not None
    assert sel.structure_source == "experimental"
    assert sel.alignment_mode == "exact_full_substring"
    assert sel.aligned_residues == len(seq)
    assert sel.missing_residues == 0
    # First matched residue starts at index 6 -> x = 6 * 3.8 = 22.8
    assert np.isclose(sel.coords[0, 0], 6 * 3.8)


def test_incomplete_experimental_missing_one_residue_falls_back_to_predicted(tmp_path: Path):
    seq = "MKVLAIGST"
    # Missing just 1 N-terminal residue -> MUST strictly fall back to predicted!
    crystal = _write_mmcif(tmp_path / "exp_trim.cif", seq[1:], x_offset=10.0)
    predicted = _write_mmcif(tmp_path / "pred.cif", seq, x_offset=100.0)

    sel = select_structure_without_completion(seq, crystal_path=crystal, predicted_path=predicted)
    assert sel is not None
    assert sel.structure_source == "predicted"
    assert sel.selection_reason == "incomplete_experimental_fallback_to_predicted"
    assert sel.structure_path == predicted
    assert sel.experimental_missing_residues == 1
    assert np.isclose(sel.coords[0, 0], 100.0)


def test_incomplete_experimental_internal_gap_falls_back_to_predicted(tmp_path: Path):
    seq = "MKVLAIGST"
    # Missing middle residue 'A'
    crystal = _write_mmcif(tmp_path / "exp_gap.cif", "MKVLIGST", resseq_list=[1, 2, 3, 4, 6, 7, 8, 9])
    predicted = _write_mmcif(tmp_path / "pred.cif", seq, x_offset=50.0)

    sel = select_structure_without_completion(seq, crystal_path=crystal, predicted_path=predicted)
    assert sel is not None
    assert sel.structure_source == "predicted"
    assert sel.selection_reason == "incomplete_experimental_fallback_to_predicted"
    assert sel.experimental_missing_residues == 1
    assert sel.experimental_internal_gaps == 1


def test_no_experimental_structure_uses_predicted(tmp_path: Path):
    seq = "MKVLAIGST"
    predicted = _write_mmcif(tmp_path / "pred.cif", seq, x_offset=50.0)

    sel = select_structure_without_completion(seq, crystal_path=None, predicted_path=predicted)
    assert sel is not None
    assert sel.structure_source == "predicted"
    assert sel.selection_reason == "no_experimental_structure"
    assert sel.structure_path == predicted


def test_verified_alphafold_only_rejects_grafted_hybrids(tmp_path: Path):
    legacy_dir = tmp_path / "legacy_complete"
    legacy_dir.mkdir()

    # Grafted structure must be strictly rejected
    grafted = _write_mmcif(legacy_dir / "P11111.cif", "MKVLA")
    Path(f"{grafted}.json").write_text(json.dumps({"mode": "crystal_with_alphafold_grafts"}), encoding="utf-8")
    assert find_predicted_structure(None, "P11111", verified_alphafold_only_dir=legacy_dir) is None

    # Pure alphafold_only structure is accepted as predicted
    pure_af = _write_mmcif(legacy_dir / "P22222.cif", "MKVLA")
    Path(f"{pure_af}.json").write_text(json.dumps({"mode": "alphafold_only"}), encoding="utf-8")
    assert find_predicted_structure(None, "P22222", verified_alphafold_only_dir=legacy_dir) == pure_af


def test_no_complete_dir_in_config_and_prepare_graphs_pipeline(tmp_path: Path):
    cfg = {
        "storage": {
            "save_dir": str(tmp_path / "data"),
            "project_artifact_dir": str(tmp_path / "out"),
            "manifest_dir": str(tmp_path / "out/manifests"),
            "graph_dir": str(tmp_path / "data/train/graph"),
            "checkpoint_dir": str(tmp_path / "out/checkpoints"),
            "label_map_dir": str(tmp_path / "data/label_maps"),
            "split_dir": str(tmp_path / "data/splits"),
            "metrics_dir": str(tmp_path / "out/metrics"),
            "reproducibility_dir": str(tmp_path / "out/repro"),
            "graph_embedding_dtype": "float16",
        },
        "datasets": {
            "train": {
                "csv": str(tmp_path / "train.csv"),
                "output_subdir": "train",
                "role": "train",
            }
        },
        "graph": {"cutoff": 10.0},
        "structure": {
            "completion_enabled": False,
            "policy": "complete_experimental_else_predicted",
            "min_experimental_coverage": 1.0,
            "max_missing_residues": 0,
            "max_internal_gaps": 0,
        },
    }
    res_dirs = dataset_resource_dirs(cfg, "train")
    assert "complete" not in res_dirs
    assert set(res_dirs.keys()) == {"crystal", "predicted", "embedding"}

    # Enabling structure completion must raise ValueError
    bad_cfg = {**cfg, "structure": {**cfg["structure"], "completion_enabled": True}}
    with pytest.raises(ValueError, match="structure completion has been removed"):
        prepare_graphs_without_completion(bad_cfg, dataset="train", dry_run=True)

    # Prepare synthetic files: P1 (complete crystal), P2 (incomplete crystal -> predicted), P3 (no crystal -> predicted)
    for sub in ("crystal", "predicted", "embedding"):
        (tmp_path / "data/train" / sub).mkdir(parents=True, exist_ok=True)
    seq = "MKVLAIGST"
    _write_mmcif(tmp_path / "data/train/crystal/P1_1abc.cif", seq, x_offset=0.0)
    _write_mmcif(tmp_path / "data/train/predicted/P1.cif", seq, x_offset=50.0)
    _write_mmcif(tmp_path / "data/train/crystal/P2_2def.cif", seq[1:], x_offset=0.0)
    _write_mmcif(tmp_path / "data/train/predicted/P2.cif", seq, x_offset=50.0)
    _write_mmcif(tmp_path / "data/train/predicted/P3.cif", seq, x_offset=50.0)
    for uid in ("P1", "P2", "P3"):
        torch.save(torch.randn(len(seq), 16, dtype=torch.float16), tmp_path / f"data/train/embedding/{uid}.pt")

    with (tmp_path / "train.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["uniprot_id", "pdb_id", "ec_numbers", "sequence"])
        w.writeheader()
        w.writerow({"uniprot_id": "P1", "pdb_id": "1abc", "ec_numbers": "1.1.1.1", "sequence": seq})
        w.writerow({"uniprot_id": "P2", "pdb_id": "2def", "ec_numbers": "2.1.1.1", "sequence": seq})
        w.writerow({"uniprot_id": "P3", "pdb_id": "", "ec_numbers": "3.1.1.1", "sequence": seq})

    # Dry-run writes 0 graphs
    dry = prepare_graphs_without_completion(cfg, dataset="train", workers=1, dry_run=True)
    assert dry["counts"]["complete_experimental"] == 1
    assert dry["counts"]["incomplete_experimental_fallback_to_predicted"] == 1
    assert dry["counts"]["no_experimental_structure"] == 1
    assert not list((tmp_path / "data/train/graph").glob("*.pt"))

    # Actual build in tmp_path writes 3 clean graphs with structure_completion_used=False
    built = prepare_graphs_without_completion(cfg, dataset="train", workers=1, dry_run=False)
    assert built["counts"]["complete_experimental"] == 1
    assert built["counts"]["incomplete_experimental_fallback_to_predicted"] == 1
    assert built["counts"]["no_experimental_structure"] == 1

    g1 = torch.load(tmp_path / "data/train/graph/P1_1abc.pt", map_location="cpu", weights_only=False)
    g2 = torch.load(tmp_path / "data/train/graph/P2_2def.pt", map_location="cpu", weights_only=False)
    g3 = torch.load(tmp_path / "data/train/graph/P3.pt", map_location="cpu", weights_only=False)
    assert g1.structure_source == "experimental" and g1.structure_completion_used is False
    assert g2.structure_source == "predicted" and g2.selection_reason == "incomplete_experimental_fallback_to_predicted"
    assert g3.structure_source == "predicted" and g3.selection_reason == "no_experimental_structure"


def test_vectorized_edge_builder_exactness():
    coords = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float32)
    ei, ea = build_edges_from_coords(coords, cutoff=5.0, sequence_positions=[1, 2, 3, 4])
    # Adjacent edges (0,1), (1,2), (2,3) MUST all exist even though dist(2,3)=12.4 > 5.0
    pairs = set(zip(ei[0].tolist(), ei[1].tolist()))
    assert {(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)} == pairs
    assert ea.shape == (6, 2)
    assert torch.all(ea[:, 1] == 1.0)
