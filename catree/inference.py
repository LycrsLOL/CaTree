"""End-to-end raw-input inference pipeline for CaTree (`FASTA + PDB/mmCIF -> EC1-EC4`).

Implements:
  1. FASTA & single-sequence input loading
  2. Frozen `esm3-sm-open-v1` (1.4B, 1,536D, sequence-track-only) per-residue embedding extraction
  3. 10.0 A C-alpha 3D contact graph construction from raw PDB/mmCIF structures (zero structure completion)
  4. Single-checkpoint or multi-seed ensemble inference with exact top-down tree-gated decoding,
     threshold-scaled margin fallback (0.00% hierarchy violations), and within-parent sibling
     conditional logit margin (Delta z_sib) uncertainty reporting.
"""
from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from .dataloader.ec_labels import LEVELS
from .dataloader.embedding import load_embedding
from .dataloader.esm3_extractor import (
    DEFAULT_ESM3_MODEL_NAME,
    ESM3SequenceExtractor,
    extract_esm3_sequence_embeddings,
)
from .dataloader.graph_builder import build_edges_from_coords
from .dataloader.structure_selector import (
    _best_alignment,
    load_structure_chains,
    normalize_sequence,
)
from .training.metrics import apply_top_down_threshold_decode, hierarchy_violation_rate
from .training.train import _make_model, _resolve_device


@dataclass(frozen=True)
class ProteinInput:
    protein_id: str
    sequence: str
    structure_path: Path | None = None
    embedding_path: Path | None = None


def parse_fasta(path: str | Path) -> list[tuple[str, str]]:
    """Parse a FASTA file into a list of `(protein_id, uppercase_sequence)` tuples."""
    records: list[tuple[str, str]] = []
    cur_id: str | None = None
    seq_parts: list[str] = []
    with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    records.append((cur_id, normalize_sequence("".join(seq_parts))))
                header = line[1:].strip()
                token = header.split()[0] if header else f"protein_{len(records) + 1}"
                # Handle UniProt pipe headers like sp|O96017|CHK2_HUMAN
                if "|" in token:
                    parts = [p for p in token.split("|") if p]
                    token = parts[1] if len(parts) >= 2 else parts[0]
                cur_id = token
                seq_parts = []
            else:
                seq_parts.append(line)
    if cur_id is not None:
        records.append((cur_id, normalize_sequence("".join(seq_parts))))
    return [(pid, seq) for pid, seq in records if seq]


def resolve_structure_for_id(
    protein_id: str,
    *,
    pdb_path: str | Path | None = None,
    pdb_dir: str | Path | None = None,
) -> Path:
    """Locate a PDB or mmCIF structure file for `protein_id`."""
    if pdb_path is not None:
        p = Path(pdb_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Structure file not found: {p}")
        return p
    if pdb_dir is not None:
        root = Path(pdb_dir).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"Structure directory not found: {root}")
        candidates = [
            f"{protein_id}.pdb",
            f"{protein_id}.cif",
            f"{protein_id}.mmcif",
            f"{protein_id}.ent",
            f"AF-{protein_id}-F1-model_v6.cif",
            f"AF-{protein_id}-F1-model_v6.pdb",
            f"AF-{protein_id}-F1-model_v4.cif",
            f"AF-{protein_id}-F1-model_v4.pdb",
        ]
        for name in candidates:
            cand = root / name
            if cand.is_file():
                return cand
        # Case-insensitive fallback scan
        lower_prefix = protein_id.lower()
        for entry in sorted(root.iterdir()):
            if entry.is_file() and entry.suffix.lower() in {".pdb", ".cif", ".mmcif", ".ent"}:
                stem = entry.stem.lower()
                if stem == lower_prefix or stem.startswith(f"{lower_prefix}_") or stem.startswith(f"af-{lower_prefix}-"):
                    return entry
    raise FileNotFoundError(
        f"No PDB/mmCIF structure found for protein {protein_id!r}. "
        "Provide `--pdb <file>` for a single protein or `--pdb-dir <dir>` for multi-protein FASTA."
    )


def build_inference_graph(
    sequence: str,
    structure_path: str | Path,
    *,
    embeddings: torch.Tensor,
    cutoff: float = 10.0,
    min_coverage: float = 0.8,
    protein_id: str = "",
) -> tuple[Data, dict[str, Any]]:
    """Construct a CaTree 10.0 A C-alpha residue contact graph aligned to `embeddings`."""
    full_seq = normalize_sequence(sequence)
    if not full_seq:
        raise ValueError("Input protein sequence is empty after normalization")
    if embeddings.dim() != 2 or int(embeddings.size(0)) != len(full_seq):
        raise ValueError(
            f"Embedding shape {tuple(embeddings.shape)} does not match sequence length {len(full_seq)}"
        )

    spath = Path(structure_path)
    chains = load_structure_chains(spath)
    if not chains:
        raise ValueError(f"No C-alpha residues parsed from structure file: {spath}")
    aln = _best_alignment(chains, full_seq, strict_complete_only=False)
    if aln is None or aln.aligned_residues <= 0:
        raise ValueError(f"Failed to align structure {spath} to sequence (len={len(full_seq)})")
    if aln.sequence_coverage < float(min_coverage):
        raise ValueError(
            f"Structure coverage {aln.sequence_coverage:.3f} for {protein_id or spath.name} "
            f"is below --min-coverage={min_coverage:.3f} ({aln.aligned_residues}/{aln.sequence_length} aa)"
        )

    pos_0based = [p - 1 for p in aln.sequence_positions]
    idx_t = torch.tensor(pos_0based, dtype=torch.long)
    aligned_x = embeddings.index_select(0, idx_t).to(dtype=torch.float32).contiguous()

    edge_index, edge_attr = build_edges_from_coords(
        aln.coords,
        cutoff=float(cutoff),
        sequence_positions=aln.sequence_positions,
    )
    graph = Data(
        x=aligned_x,
        edge_index=edge_index.to(dtype=torch.long).contiguous(),
        edge_attr=edge_attr.to(dtype=torch.float32).contiguous(),
        uniprot_id=protein_id,
    )
    meta = {
        "protein_id": protein_id,
        "structure_path": str(spath),
        "sequence_length": len(full_seq),
        "aligned_residues": int(aln.aligned_residues),
        "structure_coverage": round(float(aln.sequence_coverage), 4),
        "alignment_mode": aln.alignment_mode,
        "num_edges": int(edge_index.size(1)),
    }
    return graph, meta


def load_thresholds_file(path: str | Path) -> tuple[dict[str, float], dict[str, Any]]:
    """Load calibrated per-level thresholds and optional decoding config from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    thresholds: dict[str, float] = {}
    decoding_cfg: dict[str, Any] = {}

    if isinstance(payload.get("thresholds"), dict):
        for lv in LEVELS:
            if lv in payload["thresholds"]:
                thresholds[lv] = float(payload["thresholds"][lv])
    elif isinstance(payload.get("micro_summary"), dict):
        levels_blk = payload["micro_summary"].get("levels") or {}
        for lv in LEVELS:
            if lv in levels_blk and "threshold" in levels_blk[lv]:
                thresholds[lv] = float(levels_blk[lv]["threshold"])
    else:
        for lv in LEVELS:
            if lv in payload:
                thresholds[lv] = float(payload[lv])

    if isinstance(payload.get("decoding"), dict):
        decoding_cfg.update(payload["decoding"])
    elif isinstance(payload.get("decoding_protocol"), dict):
        dp = payload["decoding_protocol"]
        key_map = {
            "fallback_margin_ratio": "hierarchy_fallback_margin_ratio",
            "fallback_min_prob": "hierarchy_fallback_min_prob",
            "fallback_min_prob_ratio": "hierarchy_fallback_min_prob_ratio",
            "fallback_top1_ec1": "hierarchy_fallback_top1_ec1",
            "hierarchy_fallback_margin_ratio": "hierarchy_fallback_margin_ratio",
            "hierarchy_fallback_min_prob": "hierarchy_fallback_min_prob",
            "hierarchy_fallback_min_prob_ratio": "hierarchy_fallback_min_prob_ratio",
            "hierarchy_fallback_top1_ec1": "hierarchy_fallback_top1_ec1",
        }
        for src_k, dst_k in key_map.items():
            if src_k in dp:
                decoding_cfg[dst_k] = dp[src_k]
    elif isinstance(payload.get("protocol"), dict):
        proto = payload["protocol"]
        for key in (
            "hierarchy_fallback_margin_ratio",
            "hierarchy_fallback_min_prob",
            "hierarchy_fallback_min_prob_ratio",
            "hierarchy_fallback_top1_ec1",
        ):
            if key in proto:
                decoding_cfg[key] = proto[key]

    if len(thresholds) != len(LEVELS):
        raise ValueError(f"Could not parse EC1-EC4 thresholds from {path}; found {thresholds}")
    return thresholds, decoding_cfg


def _thresholds_from_checkpoint(payload: dict[str, Any]) -> dict[str, float]:
    if isinstance(payload.get("thresholds"), dict):
        found = {lv: float(payload["thresholds"][lv]) for lv in LEVELS if lv in payload["thresholds"]}
        if len(found) == len(LEVELS):
            return found
    metrics = payload.get("metrics") or {}
    if isinstance(metrics, dict):
        found = {}
        for lv in LEVELS:
            for key in (f"val_{lv}_threshold_mean", f"val_{lv}_threshold", f"{lv}_threshold"):
                if key in metrics:
                    found[lv] = float(metrics[key])
                    break
        if len(found) == len(LEVELS):
            return found
    return {lv: 0.5 for lv in LEVELS}


def _decoding_cfg_from_checkpoint(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = payload.get("config") or {}
    mcfg = cfg.get("metrics") or {} if isinstance(cfg, dict) else {}
    return {
        "hierarchy_fallback_top1_ec1": bool(mcfg.get("hierarchy_fallback_top1_ec1", False)),
        "hierarchy_fallback_margin_ratio": float(mcfg.get("hierarchy_fallback_margin_ratio", 2.0)),
        "hierarchy_fallback_min_prob": float(mcfg.get("hierarchy_fallback_min_prob", 0.15)),
        "hierarchy_fallback_min_prob_ratio": float(mcfg.get("hierarchy_fallback_min_prob_ratio", 0.55)),
    }


def _compute_ec4_sibling_margin(
    ec4_cond_logits: np.ndarray,
    ec4_probs: np.ndarray,
    pred_ec4_mask: np.ndarray,
    parent_child_maps: dict[str, list[tuple[int, int]]],
) -> tuple[float | None, int | None]:
    """Compute within-parent sibling conditional logit margin Delta z_sib = z_{c*} - max_{s!=c*} z_s."""
    pairs = parent_child_maps.get("ec3_to_ec4") or []
    child_to_parent: dict[int, int] = {}
    siblings_by_parent: dict[int, list[int]] = {}
    for p_idx, c_idx in pairs:
        p_i, c_i = int(p_idx), int(c_idx)
        child_to_parent[c_i] = p_i
        siblings_by_parent.setdefault(p_i, []).append(c_i)

    pos_indices = np.flatnonzero(pred_ec4_mask)
    if pos_indices.size > 0:
        best_c = int(pos_indices[int(np.argmax(ec4_probs[pos_indices]))])
    elif ec4_probs.size > 0:
        best_c = int(np.argmax(ec4_probs))
    else:
        return None, None

    parent = child_to_parent.get(best_c)
    if parent is None:
        return None, best_c
    sibs = [c for c in siblings_by_parent.get(parent, []) if c != best_c and 0 <= c < ec4_cond_logits.size]
    if not sibs:
        return None, best_c
    best_sib_logit = float(np.max(ec4_cond_logits[sibs]))
    margin = float(ec4_cond_logits[best_c]) - best_sib_logit
    return margin, best_c


def _load_checkpoint_bundle(
    ckpt_path: str | Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, dict[str, int]], dict[str, list[tuple[int, int]]], dict[str, float], dict[str, Any]]:
    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    config = payload.get("config")
    label_maps = payload.get("label_maps")
    parent_child_maps = payload.get("parent_child_maps") or {}
    if not isinstance(config, dict) or not isinstance(label_maps, dict):
        raise ValueError(
            f"Checkpoint {ckpt_path} must contain `config` and `label_maps` dicts for standalone inference."
        )
    model = _make_model(config, label_maps, parent_child_maps=parent_child_maps)
    state_dict = payload.get("model_state_dict") or payload.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint {ckpt_path} does not contain `model_state_dict`.")
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return (
        model,
        label_maps,
        parent_child_maps,
        _thresholds_from_checkpoint(payload),
        _decoding_cfg_from_checkpoint(payload),
    )


def run_predict(
    *,
    checkpoints: Sequence[str | Path],
    fasta: str | Path | None = None,
    sequence: str | None = None,
    protein_id: str = "query",
    pdb: str | Path | None = None,
    pdb_dir: str | Path | None = None,
    thresholds_paths: Sequence[str | Path] | None = None,
    embeddings_pt: str | Path | None = None,
    esm3_model: str = DEFAULT_ESM3_MODEL_NAME,
    esm3_weights: str | Path | None = None,
    device: str | None = None,
    cutoff: float = 10.0,
    min_coverage: float = 0.8,
    top_k: int = 5,
    output_json: str | Path | None = None,
    output_tsv: str | Path | None = None,
    embedding_fn: Callable[[str], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Run end-to-end CaTree enzyme EC1-EC4 prediction from raw sequence(s) and 3D structure(s)."""
    if not checkpoints:
        raise ValueError("At least one `--checkpoint` must be provided")
    if fasta is None and not sequence:
        raise ValueError("Provide either `--fasta <file>` or `--sequence <AA_SEQ>`")

    if fasta is not None:
        raw_records = parse_fasta(fasta)
        if not raw_records:
            raise ValueError(f"No valid sequences parsed from FASTA file: {fasta}")
    else:
        raw_records = [(protein_id, normalize_sequence(sequence or ""))]

    if len(raw_records) > 1 and pdb is not None and pdb_dir is None:
        raise ValueError("Use `--pdb-dir <dir>` when predicting multiple sequences in a FASTA file.")

    dev_str = str(device or "auto").strip().lower()
    if dev_str == "auto":
        resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved_device = torch.device(dev_str)

    # Load one or more CaTree checkpoints (supporting single-seed or 3-seed ensemble)
    models = []
    ref_label_maps: dict[str, dict[str, int]] | None = None
    ref_parent_child_maps: dict[str, list[tuple[int, int]]] | None = None
    ckpt_thresholds_list: list[dict[str, float]] = []
    decoding_cfg: dict[str, Any] = {}

    for ckpt_idx, ckpt_path in enumerate(checkpoints):
        model, lmaps, pcmaps, ckpt_thr, ckpt_dec = _load_checkpoint_bundle(ckpt_path, resolved_device)
        if ref_label_maps is None:
            ref_label_maps = lmaps
            ref_parent_child_maps = pcmaps
            decoding_cfg = dict(ckpt_dec)
        else:
            for lv in LEVELS:
                if lmaps.get(lv) != ref_label_maps.get(lv):
                    raise ValueError(f"Ensemble checkpoint {ckpt_path} has mismatched label_maps[{lv!r}]")
        models.append(model)
        if thresholds_paths and ckpt_idx < len(thresholds_paths):
            ext_thr, ext_dec = load_thresholds_file(thresholds_paths[ckpt_idx])
            ckpt_thresholds_list.append(ext_thr)
            decoding_cfg.update(ext_dec)
        else:
            ckpt_thresholds_list.append(ckpt_thr)

    assert ref_label_maps is not None and ref_parent_child_maps is not None
    avg_thresholds = {
        lv: float(np.mean([t[lv] for t in ckpt_thresholds_list])) for lv in LEVELS
    }
    inv_label_maps = {
        lv: {idx: lbl for lbl, idx in ref_label_maps[lv].items()} for lv in LEVELS
    }

    # Prepare ESM-3 extractor lazily if precomputed embeddings are not supplied
    extractor: ESM3SequenceExtractor | None = None
    if embeddings_pt is None and embedding_fn is None:
        extractor = ESM3SequenceExtractor(
            model_name=esm3_model,
            weights_path=esm3_weights,
            device=resolved_device,
            dtype=torch.float16,
        )

    graphs: list[Data] = []
    graph_metas: list[dict[str, Any]] = []
    for pid, seq in raw_records:
        spath = resolve_structure_for_id(pid, pdb_path=pdb, pdb_dir=pdb_dir)
        if embeddings_pt is not None:
            epath = Path(embeddings_pt)
            if epath.is_dir():
                cand = epath / f"{pid}.pt"
                if not cand.is_file():
                    raise FileNotFoundError(f"Precomputed embedding not found for {pid}: {cand}")
                emb = load_embedding(cand, dtype=torch.float32)
            else:
                emb = load_embedding(epath, dtype=torch.float32)
        else:
            emb = extract_esm3_sequence_embeddings(
                seq,
                extractor=extractor,
                embedding_fn=embedding_fn,
                dtype=torch.float32,
            )
        graph, meta = build_inference_graph(
            seq,
            spath,
            embeddings=emb,
            cutoff=cutoff,
            min_coverage=min_coverage,
            protein_id=pid,
        )
        graphs.append(graph)
        graph_metas.append(meta)

    batch = Batch.from_data_list(graphs).to(resolved_device)

    probs_accum = {lv: None for lv in LEVELS}
    cond_ec4_accum = None
    with torch.inference_mode():
        for model in models:
            out = model(batch)
            for lv in LEVELS:
                p = torch.sigmoid(out[lv].float()).detach().cpu().numpy()
                probs_accum[lv] = p if probs_accum[lv] is None else (probs_accum[lv] + p)
            cond_dict = out.get("conditional_logits")
            if isinstance(cond_dict, dict) and "ec4" in cond_dict:
                cz = cond_dict["ec4"].float().detach().cpu().numpy()
            else:
                cz = out["ec4"].float().detach().cpu().numpy()
            cond_ec4_accum = cz if cond_ec4_accum is None else (cond_ec4_accum + cz)

    n_models = float(len(models))
    probs_by_level = {lv: probs_accum[lv] / n_models for lv in LEVELS}  # type: ignore[operator]
    ec4_cond_logits = cond_ec4_accum / n_models  # type: ignore[operator]

    preds_by_level = apply_top_down_threshold_decode(
        probs_by_level,
        avg_thresholds,
        ref_parent_child_maps,
        fallback_top1_ec1=bool(decoding_cfg.get("hierarchy_fallback_top1_ec1", False)),
        fallback_margin_ratio=float(decoding_cfg.get("hierarchy_fallback_margin_ratio", 2.0)),
        fallback_min_prob=float(decoding_cfg.get("hierarchy_fallback_min_prob", 0.15)),
        fallback_min_prob_ratio=float(decoding_cfg.get("hierarchy_fallback_min_prob_ratio", 0.55)),
    )
    hvr = hierarchy_violation_rate(preds_by_level, ref_parent_child_maps)

    predictions: list[dict[str, Any]] = []
    for row_i, meta in enumerate(graph_metas):
        pred_levels: dict[str, list[dict[str, Any]]] = {}
        for lv in LEVELS:
            pos_idx = np.flatnonzero(preds_by_level[lv][row_i])
            pos_sorted = sorted(pos_idx.tolist(), key=lambda c: -float(probs_by_level[lv][row_i, c]))
            pred_levels[lv] = [
                {"ec": inv_label_maps[lv][c], "probability": round(float(probs_by_level[lv][row_i, c]), 6)}
                for c in pos_sorted
            ]

        k_eff = min(max(int(top_k), 1), probs_by_level["ec4"].shape[1])
        top_ec4_idx = np.argsort(-probs_by_level["ec4"][row_i])[:k_eff]
        top_ec4 = [
            {"ec": inv_label_maps["ec4"][int(c)], "probability": round(float(probs_by_level["ec4"][row_i, int(c)]), 6)}
            for c in top_ec4_idx
        ]

        sib_margin, sib_ref_idx = _compute_ec4_sibling_margin(
            ec4_cond_logits[row_i],
            probs_by_level["ec4"][row_i],
            preds_by_level["ec4"][row_i],
            ref_parent_child_maps,
        )
        predictions.append(
            {
                **meta,
                "predicted": pred_levels,
                "top_ec4_candidates": top_ec4,
                "ec4_sibling_logit_margin": None if sib_margin is None else round(float(sib_margin), 4),
                "ec4_sibling_margin_target": None if sib_ref_idx is None else inv_label_maps["ec4"][sib_ref_idx],
            }
        )

    result = {
        "model": "CaTree",
        "esm3_model": esm3_model if embeddings_pt is None and embedding_fn is None else "precomputed",
        "checkpoints": [str(p) for p in checkpoints],
        "thresholds": avg_thresholds,
        "decoding": decoding_cfg,
        "hierarchy_violation_rate": float(hvr),
        "num_proteins": len(predictions),
        "predictions": predictions,
    }

    if output_json is not None:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        logging.info("Saved JSON predictions to %s", out_p)

    if output_tsv is not None:
        tsv_p = Path(output_tsv)
        tsv_p.parent.mkdir(parents=True, exist_ok=True)
        with tsv_p.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(
                [
                    "protein_id",
                    "ec1",
                    "ec2",
                    "ec3",
                    "ec4",
                    "top1_ec4",
                    "top1_ec4_prob",
                    "ec4_sibling_logit_margin",
                    "structure_coverage",
                ]
            )
            for rec in predictions:
                top1 = rec["top_ec4_candidates"][0] if rec["top_ec4_candidates"] else {"ec": "", "probability": ""}
                writer.writerow(
                    [
                        rec["protein_id"],
                        ";".join(x["ec"] for x in rec["predicted"]["ec1"]),
                        ";".join(x["ec"] for x in rec["predicted"]["ec2"]),
                        ";".join(x["ec"] for x in rec["predicted"]["ec3"]),
                        ";".join(x["ec"] for x in rec["predicted"]["ec4"]),
                        top1["ec"],
                        top1["probability"],
                        "" if rec["ec4_sibling_logit_margin"] is None else rec["ec4_sibling_logit_margin"],
                        rec["structure_coverage"],
                    ]
                )
        logging.info("Saved TSV predictions to %s", tsv_p)

    return result
