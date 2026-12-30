#!/usr/bin/env python3
"""Build all clean, thin CaTree .pt graphs for Seed41/Seed42/Seed43/ext2025/ext2026.

Policy (`complete_experimental_else_predicted`, zero structure completion):
  - If a protein has a 100% complete experimental structure (0 missing residues, 0 internal gaps),
    build the residue contact graph directly from that experimental structure and align the
    full-length per-residue ESM-3 embeddings from the reference graph.
  - Otherwise, export the clean pure-predicted graph directly from the no-structure-completion
    reference graph directory, stripping unused legacy fields and storing edge_index as int32.

Outputs:
  - <out_dir>/<uid>[_<pdb>].pt   (unique graphs covering all 5 CSVs)
  - <manifest_dir>/graphs_build_summary.json
  - <manifest_dir>/graphs_seed42_and_ext.txt   (28,306 filenames)
  - <manifest_dir>/graphs_all_3seeds_and_ext.txt (all 3-seed + external filenames)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from catree.dataloader.graph_builder import build_edges_from_coords
from catree.dataloader.label_repair import read_csv_rows
from catree.dataloader.structure_selector import (
    find_experimental_structure,
    normalize_sequence,
    select_structure_without_completion,
)


def _extract_aligned_x(ref_data: Any, sequence_positions: list[int], seq_len: int) -> torch.Tensor | None:
    ref_x = getattr(ref_data, "x", None)
    if ref_x is None or ref_x.dim() != 2:
        return None
    pos_0based = [p - 1 for p in sequence_positions]
    ref_pos = getattr(ref_data, "sequence_positions", None)
    if int(ref_x.size(0)) == seq_len and ref_pos is None:
        idx = torch.tensor(pos_0based, dtype=torch.long)
        return ref_x.index_select(0, idx).to(dtype=torch.float16).contiguous()
    if ref_pos is not None:
        ref_pos_list = ref_pos.tolist() if torch.is_tensor(ref_pos) else list(ref_pos)
        pos_map = {int(pos): row_i for row_i, pos in enumerate(ref_pos_list)}
        if all(p in pos_map for p in sequence_positions):
            idx = torch.tensor([pos_map[p] for p in sequence_positions], dtype=torch.long)
            return ref_x.index_select(0, idx).to(dtype=torch.float16).contiguous()
        if all((p - 1) in pos_map for p in sequence_positions):
            idx = torch.tensor([pos_map[p - 1] for p in sequence_positions], dtype=torch.long)
            return ref_x.index_select(0, idx).to(dtype=torch.float16).contiguous()
    if int(ref_x.size(0)) == seq_len:
        idx = torch.tensor(pos_0based, dtype=torch.long)
        return ref_x.index_select(0, idx).to(dtype=torch.float16).contiguous()
    return None


def _process_one(task: dict[str, Any]) -> dict[str, Any]:
    uid: str = task["uid"]
    pdb_id: str = task["pdb_id"]
    sequence: str = task["sequence"]
    src_path = Path(task["src_path"])
    out_path = Path(task["out_path"])
    crystal_dir = Path(task["crystal_dir"]) if task.get("crystal_dir") else None
    cutoff = float(task["cutoff"])
    overwrite = bool(task["overwrite"])

    if out_path.exists() and not overwrite:
        return {"status": "skipped_existing", "bytes": out_path.stat().st_size}

    ref_data = torch.load(src_path, map_location="cpu", weights_only=False)
    ref_x = getattr(ref_data, "x", None)
    if ref_x is None or ref_x.dim() != 2 or int(ref_x.size(0)) == 0 or int(ref_x.size(1)) != 1536:
        return {"status": "failed", "reason": f"invalid_ref_x:{src_path}"}

    structure_source = "predicted"
    selection_reason = "reference_predicted"
    x_out: torch.Tensor | None = None
    edge_index: torch.Tensor | None = None
    edge_attr: torch.Tensor | None = None

    # Check if strictly 100% complete experimental structure exists (no structure completion)
    if pdb_id and crystal_dir is not None and crystal_dir.exists():
        crystal_path = find_experimental_structure(crystal_dir, uid, pdb_id)
        if crystal_path is not None:
            norm_seq = normalize_sequence(sequence)
            if norm_seq:
                selected = select_structure_without_completion(
                    norm_seq,
                    crystal_path=crystal_path,
                    predicted_path=None,
                    min_experimental_coverage=1.0,
                    max_experimental_missing_residues=0,
                    max_experimental_internal_gaps=0,
                )
                if selected is not None and selected.structure_source == "experimental":
                    aligned_x = _extract_aligned_x(ref_data, selected.sequence_positions, selected.sequence_length)
                    if aligned_x is not None and int(aligned_x.size(0)) == len(selected.sequence_positions):
                        ei, ea = build_edges_from_coords(
                            selected.coords,
                            cutoff=cutoff,
                            sequence_positions=selected.sequence_positions,
                        )
                        x_out = aligned_x
                        edge_index = ei.to(dtype=torch.int32).contiguous()
                        edge_attr = ea.to(dtype=torch.float32).contiguous()
                        structure_source = "experimental"
                        selection_reason = "complete_experimental"

    if x_out is None:
        x_out = ref_x.to(dtype=torch.float16).contiguous()
        edge_index = ref_data.edge_index.to(dtype=torch.int32).contiguous()
        edge_attr = ref_data.edge_attr.to(dtype=torch.float32).contiguous()

    # Integrity checks
    num_nodes = int(x_out.size(0))
    if not bool(torch.isfinite(x_out).all()):
        return {"status": "failed", "reason": f"nonfinite_x:{src_path}"}
    if edge_index.dim() != 2 or int(edge_index.size(0)) != 2:
        return {"status": "failed", "reason": f"bad_edge_index:{src_path}"}
    if int(edge_index.size(1)) != int(edge_attr.size(0)):
        return {"status": "failed", "reason": f"edge_len_mismatch:{src_path}"}
    if int(edge_index.size(1)) > 0:
        if int(edge_index.min().item()) < 0 or int(edge_index.max().item()) >= num_nodes:
            return {"status": "failed", "reason": f"edge_oob:{src_path}"}
        if not bool(torch.isfinite(edge_attr).all()):
            return {"status": "failed", "reason": f"nonfinite_edge_attr:{src_path}"}

    thin = Data(
        x=x_out,
        edge_index=edge_index,
        edge_attr=edge_attr,
        uniprot_id=uid,
        pdb_id=pdb_id,
        structure_source=structure_source,
        selection_reason=selection_reason,
        structure_completion_used=False,
    )
    tmp_path = out_path.with_suffix(".pt.tmp")
    torch.save(thin, tmp_path)
    tmp_path.replace(out_path)
    return {
        "status": selection_reason,
        "structure_source": structure_source,
        "bytes": out_path.stat().st_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build all thin CaTree graphs for the 5 benchmark CSVs.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--ref-graph-dir",
        default="data/graphs_raw",
    )
    parser.add_argument("--crystal-dir", default="data/structures/crystal")
    parser.add_argument("--out-dir", default="data/graphs")
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--cutoff", type=float, default=10.0)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    data_dir = Path(args.data_dir)
    ref_dir = Path(args.ref_graph_dir)
    out_dir = Path(args.out_dir)
    manifest_dir = Path(args.manifest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    ref_names = {entry.name for entry in os.scandir(ref_dir)}
    ref_lower = {name.lower(): name for name in ref_names}

    csv_files = ["Seed41.csv", "Seed42.csv", "Seed43.csv", "ext2025.csv", "ext2026.csv"]
    tasks_by_fname: dict[str, dict[str, Any]] = {}
    seed42_fnames: set[str] = set()
    missing_refs: list[tuple[str, str, str]] = []

    for csv_name in csv_files:
        rows = read_csv_rows(data_dir / csv_name)
        for row in rows:
            uid = (row.get("uniprot_id") or "").strip()
            pdb_id = (row.get("pdb_id") or "").strip()
            seq = (row.get("sequence") or "").strip()
            fname = f"{uid}_{pdb_id}.pt" if pdb_id else f"{uid}.pt"
            src_name = fname if fname in ref_names else ref_lower.get(fname.lower())
            if src_name is None and pdb_id and f"{uid}.pt" in ref_names:
                src_name = f"{uid}.pt"
            if src_name is None:
                missing_refs.append((csv_name, uid, pdb_id))
                continue
            if csv_name in {"Seed42.csv", "ext2025.csv", "ext2026.csv"}:
                seed42_fnames.add(fname)
            if fname not in tasks_by_fname:
                tasks_by_fname[fname] = {
                    "uid": uid,
                    "pdb_id": pdb_id,
                    "sequence": seq,
                    "src_path": str(ref_dir / src_name),
                    "out_path": str(out_dir / fname),
                    "crystal_dir": args.crystal_dir,
                    "cutoff": args.cutoff,
                    "overwrite": args.overwrite,
                }

    if missing_refs:
        raise RuntimeError(f"Missing {len(missing_refs)} reference graphs; samples: {missing_refs[:5]}")

    tasks = [tasks_by_fname[k] for k in sorted(tasks_by_fname)]
    print(f"Prepared {len(tasks)} unique graph build tasks (seed42+ext={len(seed42_fnames)}) -> {out_dir}", flush=True)

    counts: collections.Counter[str] = collections.Counter()
    total_bytes = 0
    failures: list[str] = []
    done = 0

    with ProcessPoolExecutor(max_workers=max(int(args.workers), 1)) as pool:
        futures = [pool.submit(_process_one, task) for task in tasks]
        for fut in as_completed(futures):
            done += 1
            try:
                res = fut.result()
                st = str(res.get("status", "failed"))
                counts[st] += 1
                total_bytes += int(res.get("bytes", 0))
                if st == "failed":
                    failures.append(str(res.get("reason", "unknown")))
            except Exception as exc:
                counts["failed"] += 1
                failures.append(f"{type(exc).__name__}: {exc}")
            if done % 5000 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                print(
                    f"  Progress: {done}/{len(tasks)} ({100.0*done/len(tasks):.1f}%) | "
                    f"elapsed={elapsed:.1f}s | size={total_bytes/(1024**3):.2f} GiB | counts={dict(counts)}",
                    flush=True,
                )

    (manifest_dir / "graphs_all_3seeds_and_ext.txt").write_text(
        "\n".join(sorted(tasks_by_fname.keys())) + "\n", encoding="utf-8"
    )
    (manifest_dir / "graphs_seed42_and_ext.txt").write_text(
        "\n".join(sorted(seed42_fnames)) + "\n", encoding="utf-8"
    )

    summary = {
        "out_dir": str(out_dir),
        "ref_graph_dir": str(ref_dir),
        "total_unique_graphs": len(tasks),
        "seed42_and_ext_graphs": len(seed42_fnames),
        "total_gib": round(total_bytes / (1024**3), 3),
        "elapsed_seconds": round(time.time() - t0, 2),
        "counts": dict(counts),
        "failure_count": len(failures),
        "sample_failures": failures[:10],
    }
    (manifest_dir / "graphs_build_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("SUMMARY:", json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
