from __future__ import annotations

import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# Ensure repository root is importable
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from catree.dataloader.ec_labels import (  # noqa: E402
    LEVELS,
    build_label_maps,
    build_parent_child_maps,
    parse_ec_list,
)
from catree.dataloader.label_repair import (  # noqa: E402
    dataset_graph_dir,
    graph_path_for_row,
    normalize_split_name,
    read_csv_rows,
)


SPLIT_NAMES = ("train", "val", "test")


@dataclass
class SplitBundle:
    name: str
    csv_path: str
    graph_dir: str
    identifiers: list[str]
    sequences: list[str]
    graph_paths: list[str]
    ec_raw: list[str]
    targets: dict[str, np.ndarray]  # level -> uint8 [N, C_level]
    split_path_sha256: str
    label_coverage: dict[str, dict[str, int]]

    @property
    def num_samples(self) -> int:
        return len(self.graph_paths)


def supervised_ec_value(row: Mapping[str, Any]) -> Any:
    """Exact CaTree EC column resolution priority."""
    if "ec_numbers_supervised" in row:
        return row.get("ec_numbers_supervised")
    return row.get("ec_numbers")


def path_list_sha256(paths: Sequence[str]) -> str:
    """Exact match to catree.training.evaluate._path_list_sha256."""
    payload = "\n".join(sorted(str(Path(path)) for path in paths)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_existing_graph_index(graph_dir: Path) -> tuple[set[str], dict[str, str]]:
    if not graph_dir.exists():
        return set(), {}
    existing_names = {entry.name for entry in graph_dir.iterdir()}
    lower_map = {name.lower(): name for name in existing_names}
    return existing_names, lower_map


def encode_targets_matrix(
    ec_values: Sequence[Any],
    label_maps: Mapping[str, Mapping[str, int]],
) -> dict[str, np.ndarray]:
    """Encode multi-label EC1-EC4 ground-truth binary uint8 matrices using CaTree's exact parser."""
    n = len(ec_values)
    out = {
        level: np.zeros((n, len(label_maps[level])), dtype=np.uint8)
        for level in LEVELS
    }
    for row_idx, ec_val in enumerate(ec_values):
        for parsed in parse_ec_list(ec_val):
            for level in LEVELS:
                lbl = getattr(parsed, level)
                if lbl is not None:
                    cls_idx = label_maps[level].get(lbl)
                    if cls_idx is not None:
                        out[level][row_idx, cls_idx] = 1
    return out


def compute_label_coverage(
    ec_values: Sequence[Any],
    label_maps: Mapping[str, Mapping[str, int]],
) -> dict[str, dict[str, int]]:
    """Exact match to catree.training.evaluate._dataset_label_coverage."""
    total_rows = len(ec_values)
    coverage: dict[str, dict[str, int]] = {}
    for level in LEVELS:
        vocab = set(label_maps.get(level, {}).keys())
        annotated_rows = 0
        in_vocab_rows = 0
        oov_only_rows = 0
        all_classes: set[str] = set()
        for ec_val in ec_values:
            level_labels = {
                getattr(parsed, level)
                for parsed in parse_ec_list(ec_val)
                if getattr(parsed, level) is not None
            }
            if level_labels:
                annotated_rows += 1
                all_classes.update(level_labels)
                if level_labels & vocab:
                    in_vocab_rows += 1
                else:
                    oov_only_rows += 1
        in_vocab_classes = len(all_classes & vocab)
        coverage[level] = {
            "total_rows": total_rows,
            "annotated_rows": annotated_rows,
            "in_vocab_rows": in_vocab_rows,
            "oov_only_rows": oov_only_rows,
            "partial_or_unannotated_rows": total_rows - annotated_rows,
            "unique_classes": len(all_classes),
            "in_vocab_classes": in_vocab_classes,
            "unseen_classes": len(all_classes) - in_vocab_classes,
        }
    return coverage


def _resolve_rows_with_graphs(
    config: dict[str, Any],
    dataset_name: str,
    *,
    graph_index_cache: dict[Path, tuple[set[str], dict[str, str]]],
) -> tuple[list[tuple[dict[str, str], Path]], int]:
    csv_path = Path(config["datasets"][dataset_name]["csv"])
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found for '{dataset_name}': {csv_path}")
    graph_dir = dataset_graph_dir(config, dataset_name)
    if graph_dir not in graph_index_cache:
        graph_index_cache[graph_dir] = build_existing_graph_index(graph_dir)
    existing_names, existing_lower_map = graph_index_cache[graph_dir]

    rows = read_csv_rows(csv_path)
    resolved: list[tuple[dict[str, str], Path]] = []
    seen_paths: set[str] = set()
    missing = 0
    for row in rows:
        gp = graph_path_for_row(
            config,
            dataset_name,
            row,
            existing_names=existing_names,
            existing_lower_map=existing_lower_map,
        )
        if gp is None or gp.name not in existing_names:
            missing += 1
            continue
        gp_str = str(gp)
        if gp_str in seen_paths:
            continue
        seen_paths.add(gp_str)
        resolved.append((row, gp))
    return resolved, missing


def _make_split_bundle(
    name: str,
    csv_path: str,
    graph_dir: str,
    items: Sequence[tuple[dict[str, str], Path]],
    label_maps: Mapping[str, Mapping[str, int]],
) -> SplitBundle:
    identifiers = [str(row.get("uniprot_id") or gp.stem) for row, gp in items]
    sequences = [str(row.get("sequence") or "").strip().upper() for row, _ in items]
    graph_paths = [str(gp) for _, gp in items]
    ec_raw = [str(supervised_ec_value(row) or "") for row, _ in items]
    targets = encode_targets_matrix(ec_raw, label_maps)
    coverage = compute_label_coverage(ec_raw, label_maps)
    return SplitBundle(
        name=name,
        csv_path=csv_path,
        graph_dir=graph_dir,
        identifiers=identifiers,
        sequences=sequences,
        graph_paths=graph_paths,
        ec_raw=ec_raw,
        targets=targets,
        split_path_sha256=path_list_sha256(graph_paths),
        label_coverage=coverage,
    )


def load_matched_datasets(
    config: dict[str, Any],
    *,
    include_external: bool = True,
    verify_catree_artifacts: bool = True,
) -> dict[str, Any]:
    """Load train/val/test (+ optional external datasets) 100% matched to CaTree.

    Returns a dictionary containing:
      - ``label_maps``: EC1-EC4 class-name -> index mapping (identical to CaTree)
      - ``parent_child_maps``: EC hierarchy edges (identical to CaTree)
      - ``splits``: dict mapping split/dataset name -> ``SplitBundle``
      - ``audit``: zero-leakage & CaTree parity audit summary
    """
    train_csv = str(Path(config["datasets"]["train"]["csv"]).resolve())
    train_graph_dir = str(dataset_graph_dir(config, "train"))
    split_col = str((config.get("train") or {}).get("split_column", "split"))

    # Build label_maps dynamically from the full seed CSV, exact match to CaTree build_current_label_maps
    all_train_csv_rows = read_csv_rows(train_csv)
    label_maps = build_label_maps(supervised_ec_value(r) for r in all_train_csv_rows)
    parent_child_maps = build_parent_child_maps(label_maps)

    graph_index_cache: dict[Path, tuple[set[str], dict[str, str]]] = {}
    resolved_train_rows, missing_train = _resolve_rows_with_graphs(
        config, "train", graph_index_cache=graph_index_cache
    )
    if missing_train > 0:
        raise RuntimeError(
            f"Missing {missing_train} graphs for training CSV {train_csv} in {train_graph_dir}. "
            "CaTree parity requires 100% graph coverage."
        )

    grouped: dict[str, list[tuple[dict[str, str], Path]]] = {name: [] for name in SPLIT_NAMES}
    for row, gp in resolved_train_rows:
        sp = normalize_split_name(row.get(split_col) or row.get("split") or row.get("Split"))
        if sp not in grouped:
            raise ValueError(
                f"Invalid or missing split value {sp!r} in {train_csv} for {row.get('uniprot_id')}"
            )
        grouped[sp].append((row, gp))

    splits: dict[str, SplitBundle] = {}
    for sp in SPLIT_NAMES:
        splits[sp] = _make_split_bundle(sp, train_csv, train_graph_dir, grouped[sp], label_maps)

    # Strict internal zero-leakage checks
    train_paths, val_paths, test_paths = (
        set(splits["train"].graph_paths),
        set(splits["val"].graph_paths),
        set(splits["test"].graph_paths),
    )
    if train_paths & val_paths or train_paths & test_paths or val_paths & test_paths:
        raise RuntimeError("Data leakage detected: overlapping graph paths across train/val/test!")
    train_ids, val_ids, test_ids = (
        set(splits["train"].identifiers),
        set(splits["val"].identifiers),
        set(splits["test"].identifiers),
    )
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise RuntimeError("Data leakage detected: overlapping protein IDs across train/val/test!")

    # Verify closed-set EC4 training coverage (every class in label_maps['ec4'] must appear in train)
    train_ec4_supports = splits["train"].targets["ec4"].sum(axis=0).astype(np.int64)
    zero_train_ec4 = int((train_ec4_supports == 0).sum())
    if zero_train_ec4 > 0:
        raise RuntimeError(
            f"Closed-set violation: {zero_train_ec4} EC4 classes have 0 training samples!"
        )

    external_names: list[str] = []
    external_missing: dict[str, int] = {}
    if include_external:
        all_internal_ids = train_ids | val_ids | test_ids
        for ds_name, ds_cfg in (config.get("datasets") or {}).items():
            if ds_name == "train":
                continue
            ds_csv = str(Path(ds_cfg["csv"]).resolve())
            ds_graph_dir = str(dataset_graph_dir(config, ds_name))
            resolved_ext, missing_ext = _resolve_rows_with_graphs(
                config, ds_name, graph_index_cache=graph_index_cache
            )
            if missing_ext > 0:
                raise RuntimeError(
                    f"Missing {missing_ext} graphs for external dataset '{ds_name}' ({ds_csv}) in {ds_graph_dir}."
                )
            bundle = _make_split_bundle(ds_name, ds_csv, ds_graph_dir, resolved_ext, label_maps)
            overlap = set(bundle.identifiers) & all_internal_ids
            if overlap:
                raise RuntimeError(
                    f"External benchmark leakage: {len(overlap)} proteins in '{ds_name}' overlap train/val/test!"
                )
            splits[ds_name] = bundle
            external_names.append(ds_name)
            external_missing[ds_name] = missing_ext

    # Optional cross-check against CaTree's reference split/label_map files (read-only!)
    catree_split_verified = False
    catree_label_map_verified = False
    if verify_catree_artifacts:
        storage = config.get("storage") or {}
        ref_split_dir = storage.get("catree_reference_split_dir")
        if ref_split_dir:
            ref_dir = Path(ref_split_dir)
            if all((ref_dir / f"{sp}_graphs.txt").is_file() for sp in SPLIT_NAMES):
                for sp in SPLIT_NAMES:
                    ref_paths = {
                        line.strip()
                        for line in (ref_dir / f"{sp}_graphs.txt").read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    }
                    cur_paths = set(splits[sp].graph_paths)
                    if ref_paths != cur_paths:
                        raise RuntimeError(
                            f"Split mismatch with CaTree reference {ref_dir / f'{sp}_graphs.txt'}: "
                            f"ref={len(ref_paths)}, cur={len(cur_paths)}, sym_diff={len(ref_paths ^ cur_paths)}"
                        )
                catree_split_verified = True
                logging.info("Verified exact split match against CaTree reference: %s", ref_dir)

        ref_lmap_dir = storage.get("catree_reference_label_map_dir")
        if ref_lmap_dir:
            ref_lmap_file = Path(ref_lmap_dir) / "ec_label_maps.json"
            if ref_lmap_file.is_file():
                ref_lmaps = json.loads(ref_lmap_file.read_text(encoding="utf-8"))
                if ref_lmaps != label_maps:
                    raise RuntimeError(
                        f"Label map mismatch with CaTree reference {ref_lmap_file}"
                    )
                catree_label_map_verified = True
                logging.info("Verified exact label_maps match against CaTree reference: %s", ref_lmap_file)

    audit = {
        "train_csv": train_csv,
        "graph_dir": train_graph_dir,
        "split_counts": {name: bundle.num_samples for name, bundle in splits.items()},
        "split_sha256": {name: bundle.split_path_sha256 for name, bundle in splits.items()},
        "num_classes": {lv: len(label_maps[lv]) for lv in LEVELS},
        "train_ec4_min_support": int(train_ec4_supports.min()),
        "train_ec4_median_support": float(np.median(train_ec4_supports)),
        "train_ec4_max_support": int(train_ec4_supports.max()),
        "train_ec4_singleton_classes": int((train_ec4_supports == 1).sum()),
        "train_multilabel_ec4_proteins": int((splits["train"].targets["ec4"].sum(axis=1) > 1).sum()),
        "val_multilabel_ec4_proteins": int((splits["val"].targets["ec4"].sum(axis=1) > 1).sum()),
        "test_multilabel_ec4_proteins": int((splits["test"].targets["ec4"].sum(axis=1) > 1).sum()),
        "zero_internal_overlap": True,
        "zero_external_overlap": True,
        "missing_graphs_train": missing_train,
        "missing_graphs_external": external_missing,
        "external_datasets": external_names,
        "catree_reference_split_verified": catree_split_verified,
        "catree_reference_label_map_verified": catree_label_map_verified,
    }
    return {
        "label_maps": label_maps,
        "parent_child_maps": parent_child_maps,
        "splits": splits,
        "audit": audit,
    }
