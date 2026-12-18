from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset

from .config import assert_outside_home


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _worker_init_fn(_worker_id: int) -> None:
    torch.set_num_threads(1)


def _barrier(world_size: int, local_rank: int) -> None:
    if world_size > 1 and dist.is_initialized():
        if torch.cuda.is_available() and dist.get_backend() == "nccl":
            dist.barrier(device_ids=[local_rank])
        else:
            dist.barrier()


def _atomic_save_store(store_dir: Path, keys: list[str], embeddings: np.ndarray) -> None:
    store_dir.mkdir(parents=True, exist_ok=True)
    emb_tmp = store_dir / "embeddings.tmp.npy"
    keys_tmp = store_dir / "keys.tmp.json"
    np.save(emb_tmp, np.ascontiguousarray(embeddings, dtype=np.float16))
    keys_tmp.write_text(json.dumps(keys, ensure_ascii=False), encoding="utf-8")
    emb_tmp.replace(store_dir / "embeddings.npy")
    keys_tmp.replace(store_dir / "keys.json")


def _load_existing_store(store_dir: Path) -> tuple[list[str], dict[str, int]]:
    keys_path = store_dir / "keys.json"
    emb_path = store_dir / "embeddings.npy"
    if not (keys_path.is_file() and emb_path.is_file()):
        return [], {}
    keys = json.loads(keys_path.read_text(encoding="utf-8"))
    key_to_idx = {str(k): i for i, k in enumerate(keys)}
    return [str(k) for k in keys], key_to_idx


def _gather_from_store(store_dir: Path, requested_keys: Sequence[str]) -> np.ndarray:
    keys, key_to_idx = _load_existing_store(store_dir)
    if not keys:
        raise FileNotFoundError(f"Feature cache store missing or empty: {store_dir}")
    mm = np.load(store_dir / "embeddings.npy", mmap_mode="r")
    indices = np.empty(len(requested_keys), dtype=np.int64)
    for i, k in enumerate(requested_keys):
        idx = key_to_idx.get(str(k))
        if idx is None:
            raise KeyError(f"Key {k!r} missing from feature store {store_dir}")
        indices[i] = idx
    return np.asarray(mm[indices], dtype=np.float32)


def _merge_shards_into_store(
    store_dir: Path,
    *,
    existing_keys: list[str],
    missing_keys: list[str],
    dim: int,
    world_size: int,
    prefix: str,
) -> None:
    new_embs = np.empty((len(missing_keys), dim), dtype=np.float16)
    filled = np.zeros(len(missing_keys), dtype=bool)
    for r in range(world_size):
        shard_path = store_dir / f"_tmp_{prefix}_rank{r}.npz"
        if not shard_path.is_file():
            continue
        z = np.load(shard_path)
        local_idx = z["indices"].astype(np.int64)
        embs = z["embeddings"].astype(np.float16)
        if local_idx.size > 0:
            new_embs[local_idx] = embs
            filled[local_idx] = True
        shard_path.unlink(missing_ok=True)
    if not bool(filled.all()):
        n_miss = int((~filled).sum())
        raise RuntimeError(f"Incomplete shard merge for {store_dir}: {n_miss} missing entries")

    if existing_keys:
        old_embs = np.load(store_dir / "embeddings.npy")
        merged_embs = np.concatenate([old_embs.astype(np.float16, copy=False), new_embs], axis=0)
        merged_keys = existing_keys + missing_keys
    else:
        merged_embs = new_embs
        merged_keys = missing_keys

    _atomic_save_store(store_dir, merged_keys, merged_embs)


# ==============================================================================
# 1. Frozen ESM-3 Residue-Mean Embeddings (1536-dim, directly from CaTree .pt graphs)
# ==============================================================================
class _ESM3MeanGraphDataset(Dataset):
    def __init__(self, pairs: Sequence[tuple[int, str]]) -> None:
        self.pairs = list(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[int, np.ndarray]:
        pos, gpath = self.pairs[idx]
        g = torch.load(gpath, map_location="cpu", weights_only=False)
        x = getattr(g, "x", None)
        if x is None or x.ndim != 2 or x.shape[0] == 0:
            raise ValueError(f"Graph {gpath} is missing valid 2D residue tensor 'x'")
        mean_vec = x.float().mean(dim=0).numpy().astype(np.float16)
        return pos, mean_vec


def ensure_esm3_mean_features(
    graph_paths: Sequence[str],
    *,
    cache_dir: Path,
    expected_dim: int = 1536,
    num_workers: int = 8,
    rank: int = 0,
    local_rank: int = 0,
    world_size: int = 1,
) -> np.ndarray:
    """Extract or reuse frozen ESM-3 residue-mean features directly from CaTree .pt graphs."""
    assert_outside_home(cache_dir, "features.cache_dir")
    store_dir = cache_dir / f"esm3_mean_d{int(expected_dim)}"
    req_keys = [str(Path(p).resolve()) for p in graph_paths]

    existing_keys, existing_map = _load_existing_store(store_dir)
    missing_keys: list[str] = []
    seen_missing: set[str] = set()
    for k in req_keys:
        if k not in existing_map and k not in seen_missing:
            seen_missing.add(k)
            missing_keys.append(k)

    if missing_keys:
        t0 = time.time()
        store_dir.mkdir(parents=True, exist_ok=True)
        my_pairs = [(i, missing_keys[i]) for i in range(rank, len(missing_keys), world_size)]
        if rank == 0:
            logging.info(
                "[CLEAN-Contact] Extracting ESM-3 mean embeddings from CaTree graphs: "
                "new=%d (cached=%d) on %d rank(s)...",
                len(missing_keys),
                len(existing_keys),
                world_size,
            )
        my_idx = np.empty(len(my_pairs), dtype=np.int64)
        my_embs = np.empty((len(my_pairs), expected_dim), dtype=np.float16)
        if my_pairs:
            ds = _ESM3MeanGraphDataset(my_pairs)
            loader = DataLoader(
                ds,
                batch_size=128,
                shuffle=False,
                num_workers=max(0, int(num_workers)),
                prefetch_factor=2 if int(num_workers) > 0 else None,
                collate_fn=lambda batch: batch,
                worker_init_fn=_worker_init_fn if int(num_workers) > 0 else None,
            )
            ptr = 0
            for batch in loader:
                for pos, vec in batch:
                    if vec.shape[0] != expected_dim:
                        raise ValueError(
                            f"ESM-3 dim mismatch for {missing_keys[pos]}: got {vec.shape[0]}, expected {expected_dim}"
                        )
                    my_idx[ptr] = pos
                    my_embs[ptr] = vec
                    ptr += 1
                if rank == 0 and (ptr % 5000 < len(batch) or ptr == len(my_pairs)):
                    logging.info(
                        "[CLEAN-Contact] ESM-3 rank0 progress: %d/%d (%.1fs)",
                        ptr,
                        len(my_pairs),
                        time.time() - t0,
                    )

        np.savez(store_dir / f"_tmp_esm3_rank{rank}.npz", indices=my_idx, embeddings=my_embs)
        _barrier(world_size, local_rank)
        if rank == 0:
            _merge_shards_into_store(
                store_dir,
                existing_keys=existing_keys,
                missing_keys=missing_keys,
                dim=expected_dim,
                world_size=world_size,
                prefix="esm3",
            )
            logging.info(
                "[CLEAN-Contact] Saved ESM-3 mean store (%d total proteins) in %.1fs -> %s",
                len(existing_keys) + len(missing_keys),
                time.time() - t0,
                store_dir,
            )
        _barrier(world_size, local_rank)
    elif rank == 0:
        logging.info(
            "[CLEAN-Contact] Reusing cached ESM-3 mean embeddings (%d requested, %d cached) from %s",
            len(req_keys),
            len(existing_keys),
            store_dir,
        )

    return _gather_from_store(store_dir, req_keys)


# ==============================================================================
# 2. Frozen ESM-2 650M Residue-Mean Embeddings (1280-dim, RoPE full-length!)
# ==============================================================================
def _seq_cache_key(seq: str, max_seq_len: int) -> str:
    clipped = str(seq).strip().upper()[:max_seq_len]
    return hashlib.sha256(clipped.encode("utf-8")).hexdigest()


def ensure_esm2_mean_features(
    sequences: Sequence[str],
    *,
    cache_dir: Path,
    esm2_model_dir: Path,
    device: torch.device,
    max_length: int = 2048,
    token_budget: int = 24000,
    max_batch_size: int = 128,
    rank: int = 0,
    local_rank: int = 0,
    world_size: int = 1,
) -> np.ndarray:
    """Extract or reuse frozen ESM-2 650M layer-33 residue-only mean embeddings (1280-dim).

    Uses ESM-2 rotary positional embeddings (RoPE) up to ``max_length`` (default 2048,
    covering 100% of CaTree sequences up to 1,998 aa without C-terminal truncation).
    """
    assert_outside_home(cache_dir, "features.cache_dir")
    assert_outside_home(esm2_model_dir, "features.esm2_model_dir")
    max_seq_len = max(1, int(max_length) - 2)
    store_dir = cache_dir / f"esm2_650m_max{int(max_length)}"
    req_keys = [_seq_cache_key(s, max_seq_len) for s in sequences]

    existing_keys, existing_map = _load_existing_store(store_dir)
    missing_keys: list[str] = []
    missing_seqs: list[str] = []
    seen_missing: set[str] = set()
    for seq, key in zip(sequences, req_keys):
        if key not in existing_map and key not in seen_missing:
            seen_missing.add(key)
            missing_keys.append(key)
            missing_seqs.append(str(seq).strip().upper()[:max_seq_len])

    if missing_keys:
        from transformers import AutoModel, AutoTokenizer

        t0 = time.time()
        store_dir.mkdir(parents=True, exist_ok=True)
        # Sort by sequence length for minimal padding waste across batches
        sorted_positions = sorted(range(len(missing_seqs)), key=lambda idx: len(missing_seqs[idx]))
        my_positions = sorted_positions[rank::world_size]
        if rank == 0:
            logging.info(
                "[CLEAN-Contact] Extracting ESM-2 650M (max_length=%d) for %d new unique sequences "
                "(cached=%d) on %d rank(s)...",
                max_length,
                len(missing_keys),
                len(existing_keys),
                world_size,
            )

        my_idx = np.asarray(my_positions, dtype=np.int64)
        my_embs = np.empty((len(my_positions), 1280), dtype=np.float16)

        if my_positions:
            tokenizer = AutoTokenizer.from_pretrained(str(esm2_model_dir), local_files_only=True)
            use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
            esm_dtype = torch.bfloat16 if use_bf16 else torch.float32
            esm_model = (
                AutoModel.from_pretrained(
                    str(esm2_model_dir),
                    local_files_only=True,
                    torch_dtype=esm_dtype,
                )
                .to(device)
                .eval()
            )
            i = 0
            done = 0
            with torch.inference_mode():
                while i < len(my_positions):
                    batch_slots: list[int] = []
                    cur_max_len = 0
                    while i < len(my_positions) and len(batch_slots) < int(max_batch_size):
                        seq_tok_len = len(missing_seqs[my_positions[i]]) + 2
                        new_max = max(cur_max_len, seq_tok_len)
                        # Guard O(L^2) self-attention memory for long enzymes (>1024 aa)
                        eff_budget = int(token_budget) if new_max <= 1024 else min(int(token_budget), 8192)
                        max_bs_for_len = int(max_batch_size) if new_max <= 1024 else 4
                        if batch_slots and (
                            new_max * (len(batch_slots) + 1) > eff_budget
                            or len(batch_slots) >= max_bs_for_len
                        ):
                            break
                        batch_slots.append(i)
                        cur_max_len = new_max
                        i += 1

                    seqs_b = [missing_seqs[my_positions[s]] for s in batch_slots]
                    enc = tokenizer(
                        seqs_b,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=int(max_length),
                        add_special_tokens=True,
                    )
                    input_ids = enc["input_ids"].to(device, non_blocking=True)
                    attn_mask = enc["attention_mask"].to(device, non_blocking=True)
                    if device.type == "cuda":
                        with torch.amp.autocast("cuda", dtype=esm_dtype):
                            hs = esm_model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
                    else:
                        hs = esm_model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state

                    # Exact residue-only mean excluding BOS (index 0) and EOS (last non-pad token)
                    res_mask = attn_mask.clone()
                    res_mask[:, 0] = 0
                    eos_pos = (attn_mask.sum(dim=1) - 1).clamp_min(0)
                    res_mask[torch.arange(len(seqs_b), device=device), eos_pos] = 0
                    denom = res_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
                    mean_vec = (hs.float() * res_mask.unsqueeze(-1).float()).sum(dim=1) / denom
                    my_embs[batch_slots[0] : batch_slots[-1] + 1] = mean_vec.cpu().numpy().astype(np.float16)

                    done += len(batch_slots)
                    if rank == 0 and (done % 5000 < len(batch_slots) or i == len(my_positions)):
                        logging.info(
                            "[CLEAN-Contact] ESM-2 rank0 progress: %d/%d (%.1fs)",
                            done,
                            len(my_positions),
                            time.time() - t0,
                        )
            del esm_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        np.savez(store_dir / f"_tmp_esm2_rank{rank}.npz", indices=my_idx, embeddings=my_embs)
        _barrier(world_size, local_rank)
        if rank == 0:
            _merge_shards_into_store(
                store_dir,
                existing_keys=existing_keys,
                missing_keys=missing_keys,
                dim=1280,
                world_size=world_size,
                prefix="esm2",
            )
            logging.info(
                "[CLEAN-Contact] Saved ESM-2 650M store (%d total unique sequences) in %.1fs -> %s",
                len(existing_keys) + len(missing_keys),
                time.time() - t0,
                store_dir,
            )
        _barrier(world_size, local_rank)
    elif rank == 0:
        logging.info(
            "[CLEAN-Contact] Reusing cached ESM-2 650M embeddings (%d requested, %d cached) from %s",
            len(req_keys),
            len(existing_keys),
            store_dir,
        )

    return _gather_from_store(store_dir, req_keys)


# ==============================================================================
# 3. Frozen ResNet-50 (IMAGENET1K_V2) 3D Contact-Map Embeddings (2048-dim)
# ==============================================================================
class _ContactGraphDataset(Dataset):
    def __init__(self, pairs: Sequence[tuple[int, str]], contact_cutoff_angstrom: float = 8.0) -> None:
        self.pairs = list(pairs)
        self.cutoff = float(contact_cutoff_angstrom)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[int, int, np.ndarray, np.ndarray]:
        pos, gpath = self.pairs[idx]
        g = torch.load(gpath, map_location="cpu", weights_only=False)
        n_nodes = int(getattr(g, "node_count", 0) or 0)
        if n_nodes <= 0:
            n_nodes = int(g.x.shape[0])
        ei = g.edge_index
        ea = g.edge_attr
        if ei is not None and ea is not None and ei.numel() > 0:
            keep = ea[:, 0] < self.cutoff
            src = ei[0, keep].numpy().astype(np.int32, copy=False)
            dst = ei[1, keep].numpy().astype(np.int32, copy=False)
        else:
            src = np.empty((0,), dtype=np.int32)
            dst = np.empty((0,), dtype=np.int32)
        return pos, n_nodes, src, dst


def load_pretrained_resnet50(
    *,
    weights_path: Path,
    torch_home_dir: Path,
    device: torch.device,
) -> nn.Module:
    assert_outside_home(weights_path, "features.resnet50_weights_path")
    assert_outside_home(torch_home_dir, "features.torch_home_dir")
    os.environ["TORCH_HOME"] = str(torch_home_dir)
    torch.hub.set_dir(str(torch_home_dir / "hub"))

    model = torchvision.models.resnet50(weights=None)
    if weights_path.is_file():
        sd = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
    else:
        raise FileNotFoundError(
            f"Pretrained ResNet-50 weights not found at {weights_path}. "
            "Stage IMAGENET1K_V2 weights under outputs/baselines/clean_contact/pretrained/."
        )
    model.fc = nn.Identity()
    return model.to(device).eval()


def _format_resnet_input(
    cmap_3ch: torch.Tensor,
    *,
    imagenet_norm: bool,
    mean_t: torch.Tensor | None,
    std_t: torch.Tensor | None,
) -> torch.Tensor:
    if imagenet_norm and mean_t is not None and std_t is not None:
        return (cmap_3ch - mean_t) / std_t
    return cmap_3ch


@torch.inference_mode()
def _run_resnet_on_bucket(
    resnet: nn.Module,
    length: int,
    items: Sequence[tuple[int, np.ndarray, np.ndarray]],
    device: torch.device,
    *,
    max_native_len: int,
    imagenet_norm: bool,
    mean_t: torch.Tensor | None,
    std_t: torch.Tensor | None,
) -> tuple[list[int], np.ndarray]:
    bsz = len(items)
    positions = [it[0] for it in items]
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    if length <= max_native_len:
        cmap = torch.zeros((bsz, length, length), dtype=torch.float32, device=device)
        diag = torch.arange(length, device=device)
        cmap[:, diag, diag] = 1.0

        b_list, s_list, d_list = [], [], []
        for bi, (_, src, dst) in enumerate(items):
            if src.size > 0:
                valid = (src >= 0) & (src < length) & (dst >= 0) & (dst < length)
                if valid.any():
                    sv = src[valid]
                    dv = dst[valid]
                    b_list.append(np.full(sv.shape, bi, dtype=np.int64))
                    s_list.append(sv.astype(np.int64, copy=False))
                    d_list.append(dv.astype(np.int64, copy=False))
        if b_list:
            bi_t = torch.from_numpy(np.concatenate(b_list)).to(device, non_blocking=True)
            sr_t = torch.from_numpy(np.concatenate(s_list)).to(device, non_blocking=True)
            ds_t = torch.from_numpy(np.concatenate(d_list)).to(device, non_blocking=True)
            cmap[bi_t, sr_t, ds_t] = 1.0
            cmap[bi_t, ds_t, sr_t] = 1.0

        x3 = _format_resnet_input(
            cmap.unsqueeze(1).expand(bsz, 3, length, length),
            imagenet_norm=imagenet_norm,
            mean_t=mean_t,
            std_t=std_t,
        )
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                emb = resnet(x3)
        else:
            emb = resnet(x3)
        return positions, emb.float().cpu().numpy().astype(np.float16)

    out = np.empty((bsz, 2048), dtype=np.float16)
    for bi, (_, src, dst) in enumerate(items):
        cmap = torch.zeros((1, 1, length, length), dtype=torch.float32, device=device)
        diag = torch.arange(length, device=device)
        cmap[0, 0, diag, diag] = 1.0
        if src.size > 0:
            valid = (src >= 0) & (src < length) & (dst >= 0) & (dst < length)
            if valid.any():
                sr_t = torch.from_numpy(src[valid].astype(np.int64)).to(device)
                ds_t = torch.from_numpy(dst[valid].astype(np.int64)).to(device)
                cmap[0, 0, sr_t, ds_t] = 1.0
                cmap[0, 0, ds_t, sr_t] = 1.0
        cmap_p = F.adaptive_max_pool2d(cmap, (max_native_len, max_native_len))
        x3 = _format_resnet_input(
            cmap_p.expand(1, 3, max_native_len, max_native_len),
            imagenet_norm=imagenet_norm,
            mean_t=mean_t,
            std_t=std_t,
        )
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                emb = resnet(x3)
        else:
            emb = resnet(x3)
        out[bi] = emb.squeeze(0).float().cpu().numpy().astype(np.float16)
    return positions, out


def ensure_resnet_contact_features(
    graph_paths: Sequence[str],
    *,
    cache_dir: Path,
    weights_path: Path,
    torch_home_dir: Path,
    device: torch.device,
    contact_cutoff_angstrom: float = 8.0,
    max_native_len: int = 2048,
    imagenet_norm: bool = False,
    num_workers: int = 8,
    rank: int = 0,
    local_rank: int = 0,
    world_size: int = 1,
) -> np.ndarray:
    """Extract or reuse frozen ResNet-50 (IMAGENET1K_V2) 3D contact-map embeddings (2048-dim).

    Constructs binary symmetric residue-residue contact maps (d < contact_cutoff_angstrom,
    diagonal = 1.0) directly from CaTree's exact matched .pt graphs with exact-length
    bucketing (zero padding distortion, zero downsampling for L <= 2048).
    """
    assert_outside_home(cache_dir, "features.cache_dir")
    norm_tag = "inorm" if imagenet_norm else "raw"
    store_dir = cache_dir / f"resnet50_contact_c{contact_cutoff_angstrom:.1f}A_{norm_tag}_max{int(max_native_len)}"
    req_keys = [str(Path(p).resolve()) for p in graph_paths]

    existing_keys, existing_map = _load_existing_store(store_dir)
    missing_keys: list[str] = []
    seen_missing: set[str] = set()
    for k in req_keys:
        if k not in existing_map and k not in seen_missing:
            seen_missing.add(k)
            missing_keys.append(k)

    if missing_keys:
        t0 = time.time()
        store_dir.mkdir(parents=True, exist_ok=True)
        my_pairs = [(i, missing_keys[i]) for i in range(rank, len(missing_keys), world_size)]
        if rank == 0:
            logging.info(
                "[CLEAN-Contact] Extracting ResNet-50 (IMAGENET1K_V2, cutoff=%.1fA, norm=%s, max_len=%d) "
                "for %d new unique graphs (cached=%d) on %d rank(s)...",
                contact_cutoff_angstrom,
                norm_tag,
                max_native_len,
                len(missing_keys),
                len(existing_keys),
                world_size,
            )

        my_idx = np.empty(len(my_pairs), dtype=np.int64)
        my_embs = np.empty((len(my_pairs), 2048), dtype=np.float16)

        if my_pairs:
            resnet = load_pretrained_resnet50(
                weights_path=weights_path,
                torch_home_dir=torch_home_dir,
                device=device,
            )
            mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1) if imagenet_norm else None
            std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1) if imagenet_norm else None

            ds = _ContactGraphDataset(my_pairs, contact_cutoff_angstrom=contact_cutoff_angstrom)
            loader = DataLoader(
                ds,
                batch_size=64,
                shuffle=False,
                num_workers=max(0, int(num_workers)),
                prefetch_factor=2 if int(num_workers) > 0 else None,
                collate_fn=lambda batch: batch,
                worker_init_fn=_worker_init_fn if int(num_workers) > 0 else None,
            )

            write_ptr = 0
            buckets: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
            buffered_count = 0

            def target_bs(length: int) -> int:
                if length > max_native_len:
                    return 1
                # Keeps ResNet-50 peak activation well under ~3 GB even on shared GPUs
                return max(1, min(64, int(4_000_000 // max(1, length * length))))

            def flush_bucket(length: int) -> None:
                nonlocal write_ptr, buffered_count
                items = buckets.pop(length)
                buffered_count -= len(items)
                tbs = target_bs(length)
                for s in range(0, len(items), tbs):
                    chunk = items[s : s + tbs]
                    pos_c, emb_c = _run_resnet_on_bucket(
                        resnet,
                        length,
                        chunk,
                        device,
                        max_native_len=max_native_len,
                        imagenet_norm=imagenet_norm,
                        mean_t=mean_t,
                        std_t=std_t,
                    )
                    k = len(pos_c)
                    my_idx[write_ptr : write_ptr + k] = pos_c
                    my_embs[write_ptr : write_ptr + k] = emb_c
                    write_ptr += k

            seen = 0
            for batch in loader:
                for pos, length, src, dst in batch:
                    seen += 1
                    if length > max_native_len:
                        pos_c, emb_c = _run_resnet_on_bucket(
                            resnet,
                            length,
                            [(pos, src, dst)],
                            device,
                            max_native_len=max_native_len,
                            imagenet_norm=imagenet_norm,
                            mean_t=mean_t,
                            std_t=std_t,
                        )
                        my_idx[write_ptr] = pos_c[0]
                        my_embs[write_ptr] = emb_c[0]
                        write_ptr += 1
                    else:
                        buckets[length].append((pos, src, dst))
                        buffered_count += 1
                        if len(buckets[length]) >= target_bs(length):
                            flush_bucket(length)
                while buffered_count >= 2048:
                    largest_len = max(buckets.keys(), key=lambda k: len(buckets[k]))
                    flush_bucket(largest_len)

                if rank == 0 and (seen % 5000 < len(batch) or seen == len(my_pairs)):
                    logging.info(
                        "[CLEAN-Contact] ResNet-50 rank0 loaded=%d/%d embedded=%d (%.1fs)",
                        seen,
                        len(my_pairs),
                        write_ptr,
                        time.time() - t0,
                    )

            for length in list(buckets.keys()):
                flush_bucket(length)
            assert write_ptr == len(my_pairs), f"ResNet-50 write mismatch: {write_ptr} vs {len(my_pairs)}"
            del resnet
            if device.type == "cuda":
                torch.cuda.empty_cache()

        np.savez(store_dir / f"_tmp_resnet50_rank{rank}.npz", indices=my_idx, embeddings=my_embs)
        _barrier(world_size, local_rank)
        if rank == 0:
            _merge_shards_into_store(
                store_dir,
                existing_keys=existing_keys,
                missing_keys=missing_keys,
                dim=2048,
                world_size=world_size,
                prefix="resnet50",
            )
            logging.info(
                "[CLEAN-Contact] Saved ResNet-50 contact store (%d total graphs) in %.1fs -> %s",
                len(existing_keys) + len(missing_keys),
                time.time() - t0,
                store_dir,
            )
        _barrier(world_size, local_rank)
    elif rank == 0:
        logging.info(
            "[CLEAN-Contact] Reusing cached ResNet-50 contact embeddings (%d requested, %d cached) from %s",
            len(req_keys),
            len(existing_keys),
            store_dir,
        )

    return _gather_from_store(store_dir, req_keys)


# ==============================================================================
# 4. Singleton EC4 Dual-Modality Mutant Augmentation (Upstream CLEAN-Contact)
# ==============================================================================
def build_singleton_mutants(
    singleton_indices: Sequence[int],
    *,
    sequences: Sequence[str],
    graph_paths: Sequence[str],
    seq_encoder: str,
    cache_dir: Path,
    esm2_model_dir: Path,
    resnet_weights_path: Path,
    torch_home_dir: Path,
    device: torch.device,
    contact_cutoff_angstrom: float = 8.0,
    max_native_len: int = 2048,
    esm2_max_length: int = 2048,
    imagenet_norm: bool = False,
    n_mutants: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Generate dual-modality masked mutants for singleton EC4 training proteins.

    Faithful to upstream CLEAN-Contact ``mutate_conmap_for_single_EC.py``:
      - Samples mutation fraction ~ N(0.10, 0.02) clipped to [0.02, 0.25].
      - Masks exact same residue positions in both sequence embedding and 3D contact map.
      - No-ops cleanly with zero overhead when a split has 0 singleton EC4 classes
        (e.g., CaTree Seed41/42/43 where minimum EC4 training support is 10).
    """
    seq_dim = 1536 if seq_encoder == "esm3" else 1280
    if not singleton_indices:
        return (
            np.zeros((0, seq_dim), dtype=np.float32),
            np.zeros((0, 2048), dtype=np.float32),
            [],
        )

    assert_outside_home(cache_dir, "features.cache_dir")
    mut_dir = cache_dir / "mutants"
    mut_dir.mkdir(parents=True, exist_ok=True)
    sig_payload = json.dumps(
        {
            "seq_encoder": seq_encoder,
            "graph_paths": [str(Path(graph_paths[i]).resolve()) for i in singleton_indices],
            "n_mutants": int(n_mutants),
            "seed": int(seed),
            "cutoff": float(contact_cutoff_angstrom),
            "imagenet_norm": bool(imagenet_norm),
        },
        sort_keys=True,
    ).encode("utf-8")
    sig_hash = hashlib.sha256(sig_payload).hexdigest()[:16]
    cache_path = mut_dir / f"mutants_{seq_encoder}_s{int(seed)}_{sig_hash}.npz"
    if cache_path.is_file():
        z = np.load(cache_path)
        return (
            z["seq_feats"].astype(np.float32),
            z["struct_feats"].astype(np.float32),
            z["owner_indices"].tolist(),
        )

    rng_py = random.Random(int(seed))
    rng_np = np.random.default_rng(int(seed))
    max_seq_len = max(1, int(esm2_max_length) - 2)

    mut_positions: list[list[int]] = []
    owner_indices: list[int] = []
    mut_seqs: list[str] = []

    tokenizer = None
    mask_tok = "<mask>"
    if seq_encoder == "esm2":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(esm2_model_dir), local_files_only=True)
        mask_tok = tokenizer.mask_token or "<mask>"

    for orig_idx in singleton_indices:
        seq = str(sequences[orig_idx]).strip().upper()[:max_seq_len]
        n_pos = max(len(seq), 2)
        for _ in range(int(n_mutants)):
            mut_rate = float(np.clip(rng_np.normal(0.10, 0.02), 0.02, 0.25))
            k_mask = max(1, min(n_pos - 1, math.ceil(n_pos * mut_rate)))
            positions = sorted(rng_py.sample(range(n_pos), k_mask))
            if seq_encoder == "esm2":
                chars = list(seq)
                for p in positions:
                    if p < len(chars):
                        chars[p] = mask_tok
                mut_seqs.append("".join(chars))
            mut_positions.append(positions)
            owner_indices.append(int(orig_idx))

    # 1. Sequence modality for mutants
    seq_feats = np.empty((len(owner_indices), seq_dim), dtype=np.float32)
    if seq_encoder == "esm2":
        from transformers import AutoModel

        assert tokenizer is not None
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        esm_dtype = torch.bfloat16 if use_bf16 else torch.float32
        esm_model = (
            AutoModel.from_pretrained(str(esm2_model_dir), local_files_only=True, torch_dtype=esm_dtype)
            .to(device)
            .eval()
        )
        with torch.inference_mode():
            for s in range(0, len(mut_seqs), 16):
                enc = tokenizer(
                    mut_seqs[s : s + 16],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=int(esm2_max_length),
                    add_special_tokens=True,
                )
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)
                if device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=esm_dtype):
                        hs = esm_model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
                else:
                    hs = esm_model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
                res_mask = attn_mask.clone()
                res_mask[:, 0] = 0
                eos_pos = (attn_mask.sum(dim=1) - 1).clamp_min(0)
                res_mask[torch.arange(input_ids.shape[0], device=device), eos_pos] = 0
                denom = res_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
                mean_vec = (hs.float() * res_mask.unsqueeze(-1).float()).sum(dim=1) / denom
                seq_feats[s : s + 16] = mean_vec.cpu().numpy()
        del esm_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        # ESM-3 residue masking directly on graph.x (drop masked residues before mean pooling)
        gx_cache: dict[int, torch.Tensor] = {}
        for m_idx, (orig_idx, pos_list) in enumerate(zip(owner_indices, mut_positions)):
            if orig_idx not in gx_cache:
                g = torch.load(graph_paths[orig_idx], map_location="cpu", weights_only=False)
                gx_cache[orig_idx] = g.x.float()
            x_res = gx_cache[orig_idx]
            length = x_res.shape[0]
            keep = torch.ones(length, dtype=torch.bool)
            valid_pos = [p for p in pos_list if 0 <= p < length]
            if valid_pos:
                keep[valid_pos] = False
            if not bool(keep.any()):
                keep[0] = True
            seq_feats[m_idx] = x_res[keep].mean(dim=0).numpy()

    # 2. Structural modality (masked contact maps through frozen ResNet-50)
    resnet = load_pretrained_resnet50(
        weights_path=resnet_weights_path,
        torch_home_dir=torch_home_dir,
        device=device,
    )
    mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1) if imagenet_norm else None
    std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1) if imagenet_norm else None
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    struct_feats = np.empty((len(owner_indices), 2048), dtype=np.float32)
    graph_cache: dict[int, tuple[int, np.ndarray, np.ndarray]] = {}
    with torch.inference_mode():
        for m_idx, (orig_idx, pos_list) in enumerate(zip(owner_indices, mut_positions)):
            if orig_idx not in graph_cache:
                g = torch.load(graph_paths[orig_idx], map_location="cpu", weights_only=False)
                length = int(getattr(g, "node_count", 0) or g.x.shape[0])
                ei, ea = g.edge_index, g.edge_attr
                keep = ea[:, 0] < float(contact_cutoff_angstrom)
                src = ei[0, keep].numpy().astype(np.int64)
                dst = ei[1, keep].numpy().astype(np.int64)
                graph_cache[orig_idx] = (length, src, dst)
            length, src, dst = graph_cache[orig_idx]
            cmap = torch.zeros((length, length), dtype=torch.float32, device=device)
            diag = torch.arange(length, device=device)
            cmap[diag, diag] = 1.0
            if src.size > 0:
                valid = (src >= 0) & (src < length) & (dst >= 0) & (dst < length)
                if valid.any():
                    st = torch.from_numpy(src[valid]).to(device)
                    dt = torch.from_numpy(dst[valid]).to(device)
                    cmap[st, dt] = 1.0
                    cmap[dt, st] = 1.0
            valid_pos = [p for p in pos_list if 0 <= p < length]
            if valid_pos:
                pt = torch.tensor(valid_pos, dtype=torch.long, device=device)
                cmap[pt, :] = 0.0
                cmap[:, pt] = 0.0
            if length > max_native_len:
                cmap = F.adaptive_max_pool2d(
                    cmap.unsqueeze(0).unsqueeze(0), (max_native_len, max_native_len)
                ).squeeze(0).squeeze(0)
            x3 = _format_resnet_input(
                cmap.unsqueeze(0).unsqueeze(0).expand(1, 3, cmap.shape[0], cmap.shape[1]),
                imagenet_norm=imagenet_norm,
                mean_t=mean_t,
                std_t=std_t,
            )
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    emb = resnet(x3)
            else:
                emb = resnet(x3)
            struct_feats[m_idx] = emb.squeeze(0).float().cpu().numpy()
    del resnet
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tmp_path = cache_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_path,
        owner_indices=np.asarray(owner_indices, dtype=np.int64),
        seq_feats=seq_feats,
        struct_feats=struct_feats,
    )
    tmp_path.replace(cache_path)
    return seq_feats, struct_feats, owner_indices


def load_concat_modalities(
    *,
    sequences: Sequence[str],
    graph_paths: Sequence[str],
    config: Mapping[str, Any],
    device: torch.device,
    rank: int = 0,
    local_rank: int = 0,
    world_size: int = 1,
) -> tuple[np.ndarray, int, int]:
    """Extract or load concatenated [seq_emb, resnet50_contact_emb] float32 matrix."""
    storage = config.get("storage") or {}
    features_cfg = config.get("features") or {}
    cache_dir = Path(storage["cache_dir"])
    seq_encoder = str(features_cfg.get("seq_encoder", "esm3")).strip().lower()
    num_workers = int(features_cfg.get("num_workers", 8))

    if seq_encoder == "esm3":
        seq_dim = int(features_cfg.get("esm3_dim", 1536))
        seq_arr = ensure_esm3_mean_features(
            graph_paths,
            cache_dir=cache_dir,
            expected_dim=seq_dim,
            num_workers=num_workers,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
        )
    elif seq_encoder == "esm2":
        seq_dim = 1280
        seq_arr = ensure_esm2_mean_features(
            sequences,
            cache_dir=cache_dir,
            esm2_model_dir=Path(features_cfg["esm2_model_dir"]),
            device=device,
            max_length=int(features_cfg.get("esm2_max_length", 2048)),
            token_budget=int(features_cfg.get("esm2_token_budget", 24000)),
            max_batch_size=int(features_cfg.get("esm2_max_batch_size", 128)),
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
        )
    else:
        raise ValueError(f"Unsupported features.seq_encoder: {seq_encoder!r} (expected 'esm3' or 'esm2')")

    struct_arr = ensure_resnet_contact_features(
        graph_paths,
        cache_dir=cache_dir,
        weights_path=Path(features_cfg["resnet50_weights_path"]),
        torch_home_dir=Path(features_cfg["torch_home_dir"]),
        device=device,
        contact_cutoff_angstrom=float(features_cfg.get("contact_cutoff_angstrom", 8.0)),
        max_native_len=int(features_cfg.get("max_native_len", 2048)),
        imagenet_norm=bool(features_cfg.get("contact_imagenet_norm", False)),
        num_workers=num_workers,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
    )
    concat = np.ascontiguousarray(np.concatenate([seq_arr, struct_arr], axis=1), dtype=np.float32)
    return concat, seq_dim, 2048
