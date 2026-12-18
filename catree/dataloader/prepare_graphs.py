from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch

from ..config import dataset_resource_dirs, ensure_dirs
from ..utils import write_json
from .ec_labels import encode_ec_values
from .embedding import expected_embedding_paths, load_embedding
from .graph_builder import build_edges_from_coords, save_thin_graph
from .label_repair import build_current_label_maps, graph_path_for_row, read_csv_rows, save_label_maps
from .structure_selector import (
    SelectedStructure,
    find_experimental_structure,
    find_predicted_structure,
    normalize_sequence,
    select_structure_without_completion,
)


def _norm(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in {"", "nan", "none", "null"} else text


def _graph_embedding_dtype(config: dict) -> torch.dtype:
    raw = str((config.get("storage", {}) or {}).get("graph_embedding_dtype", "float16")).strip().lower()
    if raw in {"float16", "fp16", "half"}:
        return torch.float16
    if raw in {"bfloat16", "bf16"}:
        return torch.bfloat16
    return torch.float32


def _extract_node_features(
    selected: SelectedStructure,
    *,
    uniprot_id: str,
    pdb_id: str | None,
    embedding_dir: Path | None,
    reference_graph_dir: Path | None,
    dtype: torch.dtype,
) -> tuple[torch.Tensor | None, str | None]:
    """Load per-residue embeddings aligned to selected.sequence_positions (1-based)."""
    seq_len = selected.sequence_length
    pos_0based = [p - 1 for p in selected.sequence_positions]

    # 1) External per-residue embedding file (.pt)
    if embedding_dir is not None and embedding_dir.exists():
        for emb_path in expected_embedding_paths(embedding_dir, uniprot_id, pdb_id):
            if not emb_path.is_file():
                continue
            emb = load_embedding(emb_path, dtype=dtype)
            rows = int(emb.size(0))
            if rows == seq_len:
                idx = torch.tensor(pos_0based, dtype=torch.long)
                return emb.index_select(0, idx), str(emb_path)
            if rows == seq_len + 2:
                # Account for BOS/EOS special tokens
                idx = torch.tensor([p + 1 for p in pos_0based], dtype=torch.long)
                return emb.index_select(0, idx), str(emb_path)

    # 2) Reuse full-length per-residue embedding already stored inside a reference .pt graph
    if reference_graph_dir is not None and reference_graph_dir.exists():
        candidates = []
        if pdb_id:
            candidates.append(reference_graph_dir / f"{uniprot_id}_{pdb_id}.pt")
            candidates.append(reference_graph_dir / f"{uniprot_id}_{pdb_id.lower()}.pt")
        candidates.append(reference_graph_dir / f"{uniprot_id}.pt")
        for ref_path in candidates:
            if not ref_path.is_file():
                continue
            try:
                ref_data = torch.load(ref_path, map_location="cpu", weights_only=False)
                ref_x = getattr(ref_data, "x", None)
                if ref_x is None or ref_x.dim() != 2:
                    continue
                ref_pos = getattr(ref_data, "sequence_positions", None)
                if int(ref_x.size(0)) == seq_len and ref_pos is None:
                    idx = torch.tensor(pos_0based, dtype=torch.long)
                    return ref_x.index_select(0, idx).to(dtype=dtype), str(ref_path)
                if ref_pos is not None:
                    ref_pos_list = ref_pos.tolist() if torch.is_tensor(ref_pos) else list(ref_pos)
                    pos_map = {int(pos): row_i for row_i, pos in enumerate(ref_pos_list)}
                    if all(p in pos_map for p in selected.sequence_positions):
                        idx = torch.tensor([pos_map[p] for p in selected.sequence_positions], dtype=torch.long)
                        return ref_x.index_select(0, idx).to(dtype=dtype), str(ref_path)
                    # Handle 0-based sequence_positions in legacy graphs
                    if all((p - 1) in pos_map for p in selected.sequence_positions):
                        idx = torch.tensor([pos_map[p - 1] for p in selected.sequence_positions], dtype=torch.long)
                        return ref_x.index_select(0, idx).to(dtype=dtype), str(ref_path)
            except Exception as exc:
                logging.debug("Reference graph embedding lookup failed for %s: %s", ref_path, exc)

    return None, None


def _process_single_row(task: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, str] = task["row"]
    out_path = Path(task["out_path"])
    overwrite = bool(task["overwrite"])
    dry_run = bool(task["dry_run"])

    if out_path.exists() and not overwrite and not dry_run:
        return {"status": "skipped_existing", "graph_path": str(out_path)}

    uniprot_id = _norm(row.get("uniprot_id")) or ""
    pdb_id = _norm(row.get("pdb_id"))
    sequence = normalize_sequence(row.get("sequence", ""))
    if not uniprot_id or not sequence:
        return {"status": "invalid_row", "uniprot_id": uniprot_id}

    crystal_dir = Path(task["crystal_dir"]) if task.get("crystal_dir") else None
    predicted_dir = Path(task["predicted_dir"]) if task.get("predicted_dir") else None
    verified_af_dir = Path(task["verified_alphafold_only_dir"]) if task.get("verified_alphafold_only_dir") else None
    embedding_dir = Path(task["embedding_dir"]) if task.get("embedding_dir") else None
    ref_graph_dir = Path(task["reference_graph_dir"]) if task.get("reference_graph_dir") else None

    crystal_path = find_experimental_structure(crystal_dir, uniprot_id, pdb_id)
    predicted_path = find_predicted_structure(
        predicted_dir,
        uniprot_id,
        verified_alphafold_only_dir=verified_af_dir,
    )
    selected = select_structure_without_completion(
        sequence,
        crystal_path=crystal_path,
        predicted_path=predicted_path,
        min_experimental_coverage=float(task["min_experimental_coverage"]),
        max_experimental_missing_residues=int(task["max_experimental_missing_residues"]),
        max_experimental_internal_gaps=int(task["max_experimental_internal_gaps"]),
        min_predicted_coverage=float(task["min_predicted_coverage"]),
    )
    if selected is None:
        return {
            "status": "missing_structure",
            "uniprot_id": uniprot_id,
            "pdb_id": pdb_id or "",
            "crystal_checked": str(crystal_path) if crystal_path else "",
            "predicted_checked": str(predicted_path) if predicted_path else "",
        }

    if dry_run:
        return {
            "status": selected.selection_reason,
            "structure_source": selected.structure_source,
            "structure_path": str(selected.structure_path),
            "uniprot_id": uniprot_id,
            "pdb_id": pdb_id or "",
            "aligned_residues": selected.aligned_residues,
            "missing_residues": selected.missing_residues,
        }

    dtype = task["dtype"]
    node_features, emb_source = _extract_node_features(
        selected,
        uniprot_id=uniprot_id,
        pdb_id=pdb_id,
        embedding_dir=embedding_dir,
        reference_graph_dir=ref_graph_dir,
        dtype=dtype,
    )
    if node_features is None:
        return {
            "status": "missing_embedding",
            "structure_source": selected.structure_source,
            "selection_reason": selected.selection_reason,
            "uniprot_id": uniprot_id,
        }

    edge_index, edge_attr = build_edges_from_coords(
        selected.coords,
        cutoff=float(task["cutoff"]),
        sequence_positions=selected.sequence_positions,
    )
    labels = encode_ec_values(row.get("ec_numbers_supervised") or row.get("ec_numbers"), task["label_maps"])
    metadata = {
        "uniprot_id": uniprot_id,
        "pdb_id": pdb_id or "",
        "structure_source": selected.structure_source,
        "selection_reason": selected.selection_reason,
        "sequence_length": selected.sequence_length,
        "aligned_residues": selected.aligned_residues,
        "missing_residues": selected.missing_residues,
        "internal_gaps": selected.internal_gaps,
        "alignment_mode": selected.alignment_mode,
        "sequence_positions": torch.tensor(selected.sequence_positions, dtype=torch.long),
        "structure_completion_used": False,
    }
    save_thin_graph(
        out_path=out_path,
        embedding_path=emb_source,
        structure_path=selected.structure_path,
        edge_index=edge_index,
        edge_attr=edge_attr,
        labels=labels,
        node_features=node_features,
        metadata=metadata,
        overwrite=overwrite,
    )
    return {
        "status": selected.selection_reason,
        "structure_source": selected.structure_source,
        "graph_path": str(out_path),
    }


def prepare_graphs_without_completion(
    config: dict,
    *,
    dataset: str = "train",
    limit: int | None = None,
    workers: int = 8,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build protein residue graphs strictly without structure completion.

    Policy:
      - If a strictly complete experimental structure exists (default: 100% sequence coverage,
        0 missing residues, 0 internal gaps), generate the graph from the experimental structure.
      - Otherwise, generate the graph directly from the predicted structure.
      - Structure completion / grafting is disabled and never invoked.
    """
    ensure_dirs(config)
    structure_cfg = config.get("structure", {}) or {}
    if bool(structure_cfg.get("completion_enabled", False)):
        raise ValueError(
            "structure.completion_enabled must be false; structure completion has been removed from CaTree."
        )

    dataset_cfg = (config.get("datasets", {}) or {})[dataset]
    csv_path = Path(dataset_cfg["csv"])
    rows = read_csv_rows(csv_path)
    if limit is not None:
        rows = rows[: int(limit)]

    label_dir = Path(config["storage"]["label_map_dir"])
    label_path = label_dir / "ec_label_maps.json"
    if label_path.exists():
        import json

        label_maps = json.loads(label_path.read_text(encoding="utf-8"))
    else:
        label_maps, parent_child_maps = build_current_label_maps(config)
        if not dry_run:
            save_label_maps(config, label_maps, parent_child_maps)

    resource_dirs = dataset_resource_dirs(config, dataset)
    crystal_dir = structure_cfg.get("crystal_dir") or str(resource_dirs["crystal"])
    predicted_dir = structure_cfg.get("predicted_dir") or str(resource_dirs["predicted"])
    verified_af_dir = structure_cfg.get("verified_alphafold_only_dir")
    embedding_dir = structure_cfg.get("embedding_dir") or str(resource_dirs["embedding"])
    reference_graph_dir = structure_cfg.get("reference_graph_dir")

    cutoff = float((config.get("graph", {}) or {}).get("cutoff", 10.0))
    dtype = _graph_embedding_dtype(config)
    min_exp_cov = float(structure_cfg.get("min_experimental_coverage", 1.0))
    max_exp_missing = int(structure_cfg.get("max_missing_residues", 0))
    max_exp_gaps = int(structure_cfg.get("max_internal_gaps", 0))
    min_pred_cov = float(structure_cfg.get("min_predicted_coverage", 0.8))

    tasks: list[dict[str, Any]] = []
    seen_out: set[str] = set()
    for row in rows:
        out_path = graph_path_for_row(config, dataset, row)
        if out_path is None:
            continue
        out_str = str(out_path)
        if out_str in seen_out:
            continue
        seen_out.add(out_str)
        tasks.append(
            {
                "row": row,
                "out_path": out_str,
                "overwrite": overwrite,
                "dry_run": dry_run,
                "crystal_dir": crystal_dir,
                "predicted_dir": predicted_dir,
                "verified_alphafold_only_dir": verified_af_dir,
                "embedding_dir": embedding_dir,
                "reference_graph_dir": reference_graph_dir,
                "cutoff": cutoff,
                "dtype": dtype,
                "label_maps": label_maps,
                "min_experimental_coverage": min_exp_cov,
                "max_experimental_missing_residues": max_exp_missing,
                "max_experimental_internal_gaps": max_exp_gaps,
                "min_predicted_coverage": min_pred_cov,
            }
        )

    counts: dict[str, int] = {
        "total_tasks": len(tasks),
        "complete_experimental": 0,
        "incomplete_experimental_fallback_to_predicted": 0,
        "no_experimental_structure": 0,
        "skipped_existing": 0,
        "missing_structure": 0,
        "missing_embedding": 0,
        "invalid_row": 0,
        "failed": 0,
    }

    max_workers = max(int(workers), 1)
    if max_workers == 1 or len(tasks) <= 16:
        for task in tasks:
            try:
                res = _process_single_row(task)
                status = str(res.get("status", "failed"))
                counts[status] = counts.get(status, 0) + 1
            except Exception as exc:
                counts["failed"] += 1
                logging.warning("Graph build failed for %s: %s", task["out_path"], exc)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_process_single_row, task): task["out_path"] for task in tasks}
            for future in as_completed(futures):
                try:
                    res = future.result()
                    status = str(res.get("status", "failed"))
                    counts[status] = counts.get(status, 0) + 1
                except Exception as exc:
                    counts["failed"] += 1
                    logging.warning("Graph build failed for %s: %s", futures[future], exc)

    summary = {
        "dataset": dataset,
        "dry_run": dry_run,
        "structure_policy": "complete_experimental_else_predicted",
        "structure_completion_enabled": False,
        "strict_criteria": {
            "min_experimental_coverage": min_exp_cov,
            "max_missing_residues": max_exp_missing,
            "max_internal_gaps": max_exp_gaps,
            "min_predicted_coverage": min_pred_cov,
        },
        "counts": counts,
    }
    if not dry_run:
        manifest_dir = Path(config["storage"]["manifest_dir"])
        write_json(manifest_dir / f"graph_build_summary_{dataset}.json", summary)
    logging.info("Graph build summary (%s, dry_run=%s): %s", dataset, dry_run, counts)
    return summary
