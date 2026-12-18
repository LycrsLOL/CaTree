from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch

from .ec_labels import LEVELS, encode_ec_values, parse_ec_list
from .embedding import load_embedding

try:
    from torch_geometric.data import Data, Dataset
except Exception:  # pragma: no cover
    Data = None
    Dataset = object


def apply_tail_node_feature_mask(
    data,
    *,
    class_support: torch.Tensor | None = None,
    config: Mapping[str, object],
    eligible_override: bool | None = None,
) -> tuple[bool, int]:
    if not hasattr(data, "x") or data.x is None:
        return False, 0
    if eligible_override is not None:
        eligible = bool(eligible_override)
    else:
        scope = str(config.get("scope", "tail")).strip().lower()
        if scope == "all":
            eligible = True
        else:
            level = str(config.get("level", "ec4"))
            target = getattr(data, f"y_{level}", None)
            if target is None or class_support is None:
                return False, 0
            target = target.view(-1)
            support = torch.as_tensor(class_support, dtype=torch.float32).view(-1)
            if target.numel() != support.numel():
                raise ValueError(
                    f"Tail node feature masking expected y_{level} size {support.numel()}, got {target.numel()}"
                )
            tail_max_support = max(int(config.get("tail_max_support", 10)), 1)
            tail_classes = (support > 0) & (support <= tail_max_support)
            eligible = bool(((target > 0) & tail_classes).any())
    if not eligible:
        return False, 0

    probability = float(config.get("apply_probability", 1.0))
    if probability <= 0.0 or (probability < 1.0 and float(torch.rand(())) >= probability):
        return True, 0

    num_nodes = int(data.x.size(0))
    min_nodes = max(int(config.get("min_nodes", 20)), 1)
    mask_ratio = float(config.get("mask_ratio", 0.1))
    if num_nodes < min_nodes or mask_ratio <= 0.0:
        return True, 0
    if mask_ratio > 1.0:
        raise ValueError("train.data_augmentation.node_feature_mask.mask_ratio must be <= 1")

    mask_count = min(max(int(round(num_nodes * mask_ratio)), 1), num_nodes)
    if mask_count <= 0:
        return True, 0
    selected = torch.randperm(num_nodes)[:mask_count]
    x = data.x.clone()
    fill_value = str(config.get("fill_value", "zero")).strip().lower()
    if fill_value in {"zero", "zeros", "0"}:
        x[selected] = 0
    elif fill_value in {"protein_mean", "mean"}:
        x[selected] = x.float().mean(dim=0, keepdim=True).to(dtype=x.dtype)
    else:
        raise ValueError(f"Unsupported node feature mask fill_value: {fill_value!r}")
    data.x = x
    return True, mask_count


def clear_ignored_label_indices(
    data,
    ignored_label_indices: Mapping[str, list[int] | tuple[int, ...]],
) -> None:
    """Clear placeholder EC indices before loss and metric computation."""
    for level, raw_indices in ignored_label_indices.items():
        if not raw_indices:
            continue
        target = getattr(data, f"y_{level}", None)
        if target is None:
            continue
        flattened = target.view(-1).clone()
        indices = torch.as_tensor(raw_indices, dtype=torch.long)
        if indices.numel() and int(indices.max()) >= flattened.numel():
            raise ValueError(
                f"Ignored y_{level} index {int(indices.max())} exceeds target size "
                f"{flattened.numel()}"
            )
        flattened[indices] = 0
        setattr(data, f"y_{level}", flattened.view(target.shape))


def replace_graph_ec_labels(
    data,
    ec_value: object,
    label_maps: Mapping[str, Mapping[str, int]],
    ignored_ec_value: object | None = None,
) -> None:
    """Encode EC labels and per-class supervision masks at graph load time."""
    labels = encode_ec_values(ec_value, label_maps)  # type: ignore[arg-type]
    ignored = encode_ec_values(ignored_ec_value, label_maps)  # type: ignore[arg-type]
    for level, target in labels.items():
        setattr(data, f"y_{level}", target.float())
        target_mask = torch.ones_like(target, dtype=torch.float32)
        target_mask[ignored[level] > 0] = 0.0
        target_mask[target > 0] = 1.0
        setattr(data, f"y_{level}_mask", target_mask)


def _sparse_label_indices(
    value: object,
    label_maps: Mapping[str, Mapping[str, int]],
    ignored_indices: Mapping[str, set[int]],
) -> dict[str, tuple[int, ...]]:
    indices: dict[str, set[int]] = {level: set() for level in LEVELS}
    for parsed in parse_ec_list(value):
        for level in LEVELS:
            label = getattr(parsed, level)
            if label is None:
                continue
            idx = label_maps[level].get(label)
            if idx is not None and idx not in ignored_indices.get(level, ()):
                indices[level].add(int(idx))
    return {level: tuple(sorted(values)) for level, values in indices.items()}


class ThinGraphDataset(Dataset):
    """Fast minimal-schema PyG dataset with pre-encoded sparse EC supervision."""

    def __init__(
        self,
        graph_paths: list[str | Path],
        embedding_dtype: torch.dtype = torch.float16,
        *,
        node_feature_mask_config: Mapping[str, object] | None = None,
        node_feature_mask_support: torch.Tensor | None = None,
        ignored_label_indices: Mapping[str, list[int] | tuple[int, ...]] | None = None,
        ec_values_by_path: Mapping[str, object] | None = None,
        ignored_ec_values_by_path: Mapping[str, object] | None = None,
        label_maps: Mapping[str, Mapping[str, int]] | None = None,
        include_graph_path: bool = False,
    ):
        super().__init__()
        self.graph_paths = [Path(path) for path in graph_paths]
        self.graph_path_strs = [str(path) for path in self.graph_paths]
        self.embedding_dtype = embedding_dtype
        self.include_graph_path = bool(include_graph_path)
        self.node_feature_mask_config = dict(node_feature_mask_config or {})
        self.node_mask_scope = str(self.node_feature_mask_config.get("scope", "tail")).strip().lower()
        self.node_mask_enabled = bool(
            self.node_feature_mask_config.get("enabled", False)
            and (self.node_mask_scope == "all" or node_feature_mask_support is not None)
        )
        self.node_feature_mask_support = (
            torch.as_tensor(node_feature_mask_support, dtype=torch.float32)
            if node_feature_mask_support is not None
            else None
        )
        self.ignored_label_indices = {
            str(level): tuple(int(index) for index in indices)
            for level, indices in (ignored_label_indices or {}).items()
        }
        ignored_index_sets = {
            level: set(indices) for level, indices in self.ignored_label_indices.items()
        }
        self.label_maps = {
            str(level): dict(level_map)
            for level, level_map in (label_maps or {}).items()
        }
        self.level_num_classes = {
            level: len(self.label_maps[level]) for level in LEVELS if level in self.label_maps
        }

        raw_ec = {str(path): value for path, value in (ec_values_by_path or {}).items()}
        raw_ignored = {str(path): value for path, value in (ignored_ec_values_by_path or {}).items()}
        if (raw_ec or raw_ignored) and not self.label_maps:
            raise ValueError("label_maps are required when per-path EC supervision is provided")

        self.dynamic_labels = bool(raw_ec)
        self.has_any_ignored = False
        self._pos_indices: list[dict[str, tuple[int, ...]] | None] = []
        self._ign_indices: list[dict[str, tuple[int, ...]] | None] = []
        self._tail_eligible: list[bool | None] = []

        tail_level = str(self.node_feature_mask_config.get("level", "ec4"))
        tail_class_set: set[int] = set()
        if (
            self.node_mask_enabled
            and self.node_mask_scope != "all"
            and self.node_feature_mask_support is not None
        ):
            tail_max_support = max(int(self.node_feature_mask_config.get("tail_max_support", 10)), 1)
            support = self.node_feature_mask_support.view(-1)
            tail_class_set = set(
                torch.nonzero((support > 0) & (support <= tail_max_support), as_tuple=False)
                .view(-1)
                .tolist()
            )

        for path_str in self.graph_path_strs:
            if path_str in raw_ec:
                pos = _sparse_label_indices(raw_ec[path_str], self.label_maps, ignored_index_sets)
                ign_raw = raw_ignored.get(path_str)
                if ign_raw:
                    ign_parsed = _sparse_label_indices(ign_raw, self.label_maps, {})
                    ign = {
                        level: tuple(idx for idx in ign_parsed[level] if idx not in set(pos[level]))
                        for level in LEVELS
                    }
                    if any(ign.values()):
                        self.has_any_ignored = True
                else:
                    ign = {level: () for level in LEVELS}
                self._pos_indices.append(pos)
                self._ign_indices.append(ign)
                if self.node_mask_enabled:
                    if self.node_mask_scope == "all":
                        self._tail_eligible.append(True)
                    else:
                        self._tail_eligible.append(any(idx in tail_class_set for idx in pos.get(tail_level, ())))
                else:
                    self._tail_eligible.append(False)
            else:
                self._pos_indices.append(None)
                self._ign_indices.append(None)
                self._tail_eligible.append(True if (self.node_mask_enabled and self.node_mask_scope == "all") else None)

    def len(self) -> int:
        return len(self.graph_paths)

    def __len__(self) -> int:
        return self.len()

    def get(self, idx: int):
        path = self.graph_paths[idx]
        raw = torch.load(path, map_location="cpu", weights_only=False)
        x = getattr(raw, "x", None)
        if x is None:
            embedding_path = getattr(raw, "embedding_path", None)
            if not embedding_path:
                raise ValueError(f"{path} is missing x and embedding_path")
            embedding = load_embedding(embedding_path, dtype=self.embedding_dtype)
            embedding_indices = getattr(raw, "embedding_indices", None)
            if embedding_indices is not None:
                embedding_indices = torch.as_tensor(embedding_indices, dtype=torch.long)
                x = embedding[embedding_indices]
            else:
                start = int(getattr(raw, "embedding_start", 0) or 0)
                end = getattr(raw, "embedding_end", None)
                end = int(end) if end is not None else embedding.size(0)
                x = embedding[start:end]

        edge_index = raw.edge_index
        if edge_index.dtype != torch.long:
            edge_index = edge_index.long()
        edge_attr = raw.edge_attr
        if edge_attr.dtype != torch.float32:
            edge_attr = edge_attr.float()

        # Construct a clean, minimal PyG Data object to prevent heterogeneous schema
        # KeyErrors and avoid collating/transferring unused H-ResAnnoGAT fields.
        if Data is not None:
            data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        else:  # pragma: no cover
            data = raw
            data.x = x
            data.edge_index = edge_index
            data.edge_attr = edge_attr

        pos = self._pos_indices[idx]
        if pos is not None:
            ign = self._ign_indices[idx]
            for level in LEVELS:
                n_cls = self.level_num_classes[level]
                target = torch.zeros(n_cls, dtype=torch.uint8)
                pos_idx = pos[level]
                if pos_idx:
                    target[list(pos_idx)] = 1
                setattr(data, f"y_{level}", target)
                if self.has_any_ignored:
                    mask = torch.ones(n_cls, dtype=torch.bool)
                    ign_idx = ign[level] if ign is not None else ()
                    if ign_idx:
                        mask[list(ign_idx)] = False
                    setattr(data, f"y_{level}_mask", mask)
        else:
            for level in LEVELS:
                target = getattr(raw, f"y_{level}", None)
                if target is not None:
                    setattr(data, f"y_{level}", (target.view(-1) > 0).to(dtype=torch.uint8))
                mask = getattr(raw, f"y_{level}_mask", None)
                if mask is not None:
                    setattr(data, f"y_{level}_mask", mask.view(-1) > 0)
            clear_ignored_label_indices(data, self.ignored_label_indices)

        augmentation_eligible = False
        augmentation_masked_nodes = 0
        if self.node_mask_enabled:
            augmentation_eligible, augmentation_masked_nodes = apply_tail_node_feature_mask(
                data,
                class_support=self.node_feature_mask_support,
                config=self.node_feature_mask_config,
                eligible_override=self._tail_eligible[idx],
            )
            data.augmentation_eligible = torch.tensor([int(augmentation_eligible)], dtype=torch.long)
            data.augmentation_applied = torch.tensor([int(augmentation_masked_nodes > 0)], dtype=torch.long)
            data.augmentation_masked_nodes = torch.tensor([augmentation_masked_nodes], dtype=torch.long)

        if self.include_graph_path:
            data.graph_path = self.graph_path_strs[idx]
        return data

    def __getitem__(self, idx: int):
        return self.get(idx)
