from __future__ import annotations

import csv
import logging
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(iterable, *args, **kwargs):
        return iterable

from ..config import ensure_dirs
from .ec_labels import LEVELS, build_label_maps, build_parent_child_maps, encode_ec_values
from ..utils import write_json


_EXCEL_SCI_PDB_RE = re.compile(r"^([0-9])[Ee]\+([0-9]{2})$")
_EXCEL_CURRENCY_PDB_RE = re.compile(r"^([A-Za-z]{3})[\s\xa0]+([0-9])(?:\.0+)?$")

_SPLIT_ALIASES = {
    "train": "train",
    "tr": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "te": "test",
}


def _norm(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null"}:
        return None
    return text


def normalize_pdb_id(value: Any) -> str | None:
    """Normalize a PDB ID string and repair common Excel auto-format corruptions."""
    text = _norm(value)
    if not text:
        return None
    # Excel converts PDB IDs such as 3e74 / 5e26 / 1e25 into scientific notation (3E+74).
    sci_match = _EXCEL_SCI_PDB_RE.match(text)
    if sci_match:
        return f"{sci_match.group(1)}e{sci_match.group(2)}"
    # Excel converts PDB IDs such as 8AON / 1BAM into currency strings ("AON\xa08.00").
    currency_match = _EXCEL_CURRENCY_PDB_RE.match(text)
    if currency_match:
        return f"{currency_match.group(2)}{currency_match.group(1).upper()}"
    return text


def normalize_split_name(value: Any) -> str | None:
    """Normalize split labels (e.g. Split/split column) to canonical train/val/test."""
    text = _norm(value)
    if not text:
        return None
    lowered = text.lower()
    return _SPLIT_ALIASES.get(lowered, lowered)


def _first_present(lower_row: Mapping[str, Any], aliases: tuple[str, ...]) -> Any:
    for alias in aliases:
        if alias in lower_row:
            val = _norm(lower_row[alias])
            if val is not None:
                return val
    return None


def normalize_csv_row(row: Mapping[str, Any]) -> dict[str, str]:
    """Return a CSV row with canonical CaTree keys populated alongside original columns."""
    normalized: dict[str, str] = {}
    lower_row: dict[str, Any] = {}
    for raw_key, raw_value in row.items():
        if raw_key is None:
            continue
        key = str(raw_key).lstrip("\ufeff").strip()
        value = "" if raw_value is None else str(raw_value).strip()
        normalized[key] = value
        lower_key = key.lower()
        if lower_key not in lower_row or not _norm(lower_row[lower_key]):
            lower_row[lower_key] = value

    if not _norm(normalized.get("uniprot_id")):
        uid = _first_present(lower_row, ("uniprot_id", "id", "entry", "accession", "protein_id"))
        if uid is not None:
            normalized["uniprot_id"] = uid

    raw_pdb = normalized.get("pdb_id")
    if not _norm(raw_pdb):
        raw_pdb = _first_present(lower_row, ("pdb_id", "pdb id", "pdb"))
    repaired_pdb = normalize_pdb_id(raw_pdb)
    if repaired_pdb is not None:
        normalized["pdb_id"] = repaired_pdb
    elif "pdb_id" not in normalized:
        normalized["pdb_id"] = ""

    if not _norm(normalized.get("ec_numbers")):
        ec = _first_present(lower_row, ("ec_numbers", "ec", "ec_number", "ec number"))
        if ec is not None:
            normalized["ec_numbers"] = ec

    if not _norm(normalized.get("sequence")):
        seq = _first_present(lower_row, ("sequence", "seq"))
        if seq is not None:
            normalized["sequence"] = seq

    if not _norm(normalized.get("homology_cluster")):
        hcl = _first_present(
            lower_row,
            ("homology_cluster", "homology cluster id", "homology_cluster_id", "cluster_id", "cluster"),
        )
        if hcl is not None:
            normalized["homology_cluster"] = hcl

    raw_split = normalized.get("split")
    if not _norm(raw_split):
        raw_split = _first_present(lower_row, ("split", "subset", "set"))
    norm_split = normalize_split_name(raw_split)
    if norm_split is not None:
        normalized["split"] = norm_split

    return normalized


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        return [normalize_csv_row(row) for row in csv.DictReader(handle)]


def dataset_graph_dir(config: Mapping[str, Any], dataset: str) -> Path:
    dataset_cfg = (config.get("datasets", {}) or {})[dataset]
    explicit_graph_dir = dataset_cfg.get("graph_dir")
    if explicit_graph_dir:
        return Path(explicit_graph_dir)
    storage_graph_dir = (config.get("storage", {}) or {}).get("graph_dir")
    if dataset == "train" and storage_graph_dir and not dataset_cfg.get("save_dir"):
        return Path(storage_graph_dir)
    save_dir = Path(dataset_cfg.get("save_dir") or config["storage"]["save_dir"])
    output_subdir = dataset_cfg.get("output_subdir", dataset)
    return save_dir / output_subdir / "graph"


def graph_path_for_row(
    config: dict,
    dataset: str,
    row: Mapping[str, Any],
    *,
    existing_names: set[str] | frozenset[str] | None = None,
    existing_lower_map: Mapping[str, str] | None = None,
) -> Path | None:
    uniprot_id = _norm(row.get("uniprot_id") or row.get("ID") or row.get("id"))
    if not uniprot_id:
        return None
    raw_pdb = row.get("pdb_id")
    if not _norm(raw_pdb):
        raw_pdb = row.get("PDB ID")
    pdb_id = normalize_pdb_id(raw_pdb)
    graph_dir = dataset_graph_dir(config, dataset)
    primary = f"{uniprot_id}_{pdb_id}.pt" if pdb_id else f"{uniprot_id}.pt"

    if existing_names is not None:
        if primary in existing_names:
            return graph_dir / primary
        if pdb_id:
            for variant in (f"{uniprot_id}_{pdb_id.lower()}.pt", f"{uniprot_id}_{pdb_id.upper()}.pt"):
                if variant in existing_names:
                    return graph_dir / variant
            if existing_lower_map is not None:
                matched = existing_lower_map.get(primary.lower())
                if matched:
                    return graph_dir / matched
            fallback = f"{uniprot_id}.pt"
            if fallback in existing_names:
                return graph_dir / fallback
        elif existing_lower_map is not None:
            matched = existing_lower_map.get(primary.lower())
            if matched:
                return graph_dir / matched
        return graph_dir / primary

    primary_path = graph_dir / primary
    if pdb_id and not primary_path.exists():
        for variant in (f"{uniprot_id}_{pdb_id.lower()}.pt", f"{uniprot_id}_{pdb_id.upper()}.pt"):
            candidate = graph_dir / variant
            if candidate.exists():
                return candidate
    return primary_path


def build_current_label_maps(config: dict) -> tuple[dict[str, dict[str, int]], dict[str, list[tuple[int, int]]]]:
    train_csv = Path(config["datasets"]["train"]["csv"])
    train_rows = read_csv_rows(train_csv)
    label_maps = build_label_maps(
        (row.get("ec_numbers_supervised") if "ec_numbers_supervised" in row else row.get("ec_numbers"))
        for row in train_rows
    )
    parent_child_maps = build_parent_child_maps(label_maps)
    return label_maps, parent_child_maps


def save_label_maps(config: dict, label_maps: dict[str, dict[str, int]], parent_child_maps: dict[str, list[tuple[int, int]]]) -> None:
    out_dir = Path(config["storage"]["label_map_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "ec_label_maps.json", label_maps)
    write_json(out_dir / "parent_child_maps.json", parent_child_maps)


def _labels_need_update(data, labels: dict[str, torch.Tensor]) -> bool:
    for level in LEVELS:
        expected = labels[level].float().view(-1)
        current = getattr(data, f"y_{level}", None)
        if current is None:
            return True
        current = current.detach().cpu().float().view(-1)
        if current.numel() != expected.numel():
            return True
        if not torch.equal(current, expected):
            return True
    return False


def repair_graph_labels(
    config: dict,
    dataset_names: Iterable[str] | None = None,
    *,
    dry_run: bool = False,
    limit: int | None = None,
    overwrite_label_maps: bool = True,
) -> dict[str, int]:
    ensure_dirs(config)
    selected = list(dataset_names or config.get("datasets", {}).keys())
    label_maps, parent_child_maps = build_current_label_maps(config)
    if overwrite_label_maps and not dry_run:
        save_label_maps(config, label_maps, parent_child_maps)

    stats = {
        "checked": 0,
        "updated": 0,
        "already_current": 0,
        "missing_graph": 0,
        "failed": 0,
    }
    processed = 0
    for dataset in selected:
        rows = read_csv_rows(config["datasets"][dataset]["csv"])
        progress = tqdm(rows, desc=f"Repairing {dataset} graph labels", unit="graph", dynamic_ncols=True)
        for row in progress:
            if limit is not None and processed >= limit:
                return stats
            processed += 1
            graph_path = graph_path_for_row(config, dataset, row)
            if graph_path is None or not graph_path.exists():
                stats["missing_graph"] += 1
                continue
            stats["checked"] += 1
            labels = encode_ec_values(row.get("ec_numbers"), label_maps)
            try:
                data = torch.load(graph_path, map_location="cpu", weights_only=False)
                if not _labels_need_update(data, labels):
                    stats["already_current"] += 1
                    continue
                if not dry_run:
                    for level, value in labels.items():
                        setattr(data, f"y_{level}", value.float())
                    tmp_path = graph_path.with_suffix(graph_path.suffix + ".tmp")
                    torch.save(data, tmp_path)
                    tmp_path.replace(graph_path)
                stats["updated"] += 1
            except Exception as exc:  # pragma: no cover - depends on data files
                stats["failed"] += 1
                logging.warning("Failed to repair labels for %s: %s", graph_path, exc)
    return stats

