from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from baseline.clean_contact.config import ensure_output_dirs, validate_storage_paths  # noqa: E402
from baseline.clean_contact.data import load_matched_datasets  # noqa: E402
from baseline.clean_contact.decoding import decode_clean_max_separation  # noqa: E402
from baseline.clean_contact.features import ensure_esm3_mean_features  # noqa: E402
from baseline.clean_contact.metrics import compute_catree_micro_metrics  # noqa: E402
from baseline.clean_contact.model import (  # noqa: E402
    FeatureStandardizer,
    compute_distances_np,
    compute_ec_centers,
    compute_hard_negatives,
    project_features,
    sample_clean_triplets,
)
from catree.dataloader.ec_labels import LEVELS  # noqa: E402

from .model import build_clean_model


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _init_distributed(train_cfg: dict[str, Any]) -> tuple[int, int, int, torch.device]:
    dist_mode = str(train_cfg.get("distributed", "auto")).strip().lower()
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = (dist_mode == "true") or (dist_mode == "auto" and env_world > 1)
    if use_ddp and env_world > 1:
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        world_size = env_world
        backend = str(train_cfg.get("dist_backend", "nccl" if torch.cuda.is_available() else "gloo"))
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, local_rank, world_size, device
    dev_str = str(train_cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev_str.startswith("cuda") and not torch.cuda.is_available():
        dev_str = "cpu"
    return 0, 0, 1, torch.device(dev_str)


def _barrier(world_size: int, local_rank: int) -> None:
    if world_size > 1 and dist.is_initialized():
        if torch.cuda.is_available() and dist.get_backend() == "nccl":
            dist.barrier(device_ids=[local_rank])
        else:
            dist.barrier()


def run_train(
    config: dict[str, Any],
    *,
    dry_run: bool = False,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Train representation-matched CLEAN (ESM-3) strictly matched to CaTree.

    Zero-leakage & paper-fidelity contract:
      - Exact upstream LayerNormNet(1536 -> 512 -> 512 -> 128, dropout=0.1) without L2 norm
      - Frozen ESM-3 residue-mean embeddings (reusing CaTree .pt graphs & shared cache)
      - Train-only FeatureStandardizer(mode="train_zscore") neutralizing ESM-3 outlier channels
      - TripletMarginLoss(margin=1.0) + Adam(lr=5e-4), reset + top-30 hard-negative refresh every 100 steps
      - Bidirectional multi-EC false-negative exclusion (matching official CLEAN while fixing multi-EC collisions)
      - Validation-only model selection & early stopping on val_ec4_f1_micro (100 outer epochs, patience=20)
    """
    validate_storage_paths(config)
    storage_cfg = config.get("storage") or {}
    feat_cfg = config.get("features") or {}
    model_cfg = config.get("model") or {}
    train_cfg = config.get("train") or {}
    metrics_cfg = config.get("metrics") or {}

    bundle = load_matched_datasets(config, include_external=True, verify_catree_artifacts=True)
    label_maps = bundle["label_maps"]
    parent_child_maps = bundle["parent_child_maps"]
    splits = bundle["splits"]
    audit = bundle["audit"]

    train_sp = splits["train"]
    val_sp = splits["val"]
    ec4_map = label_maps["ec4"]
    ec_order = [ec for ec, _ in sorted(ec4_map.items(), key=lambda kv: kv[1])]
    n_ec4 = len(ec_order)

    seq_dim = int(feat_cfg.get("esm3_dim", 1536))
    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 100))
    steps_per_epoch = int(train_cfg.get("triplet_steps_per_epoch", 70))
    adaptive_rate = int(train_cfg.get("adaptive_rate_steps", 100))
    lr = float(train_cfg.get("learning_rate", 5e-4))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))
    margin = float(train_cfg.get("triplet_margin", 1.0))
    hard_neg_k = int(train_cfg.get("hard_neg_k", 30))
    triplets_per_ec = int(train_cfg.get("triplets_per_ec", 4))
    batch_size = int(train_cfg.get("batch_size", 2048))
    grad_clip = float(train_cfg.get("gradient_clip_norm", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 20))
    exclude_multiec = bool(train_cfg.get("exclude_multiec_false_negatives", True))
    feature_norm = str(model_cfg.get("feature_norm", "train_zscore"))
    out_dim = int(model_cfg.get("out_dim", 128))
    seed = int(train_cfg.get("seed", 42))

    if dry_run:
        summary = {
            "status": "dry_run",
            "model": "CLEAN",
            "seq_encoder": "esm3",
            "seq_dim": seq_dim,
            "out_dim": out_dim,
            "feature_norm": feature_norm,
            "epochs": epochs,
            "total_triplet_steps": epochs * steps_per_epoch,
            "seed": seed,
            "checkpoint_dir": str(storage_cfg["checkpoint_dir"]),
            "cache_dir": str(storage_cfg["cache_dir"]),
            "audit": audit,
        }
        logging.info("[CLEAN] TRAIN DRY RUN PASSED:\n%s", json.dumps(summary, indent=2, ensure_ascii=False))
        return summary

    rank, local_rank, world_size, device = _init_distributed(train_cfg)
    _seed_everything(seed + rank)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if rank == 0:
        ensure_output_dirs(config)
    _barrier(world_size, local_rank)

    cache_dir = Path(storage_cfg["cache_dir"])
    num_workers = int(feat_cfg.get("num_workers", 4))
    all_paths = list(train_sp.graph_paths) + list(val_sp.graph_paths)
    # Extract or reuse cached ESM-3 mean embeddings (shares cache cleanly with CLEAN-Contact)
    ensure_esm3_mean_features(
        all_paths,
        cache_dir=cache_dir,
        expected_dim=seq_dim,
        num_workers=num_workers,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
    )
    x_train_raw = ensure_esm3_mean_features(
        train_sp.graph_paths,
        cache_dir=cache_dir,
        expected_dim=seq_dim,
        num_workers=num_workers,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
    )
    x_val_raw = ensure_esm3_mean_features(
        val_sp.graph_paths,
        cache_dir=cache_dir,
        expected_dim=seq_dim,
        num_workers=num_workers,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
    )

    # Zero-leakage standardization fitted strictly on training split
    standardizer = FeatureStandardizer(mode=feature_norm, seq_dim=seq_dim, struct_dim=0)
    standardizer.fit(x_train_raw)
    x_train_std = standardizer.transform(x_train_raw)
    x_val_std = standardizer.transform(x_val_raw)

    # Build EC4 membership index tables strictly on training split
    y_train_ec4 = train_sp.targets["ec4"]
    ec_members_raw: list[list[int]] = []
    singleton_indices: list[int] = []
    for c in range(n_ec4):
        rows = np.nonzero(y_train_ec4[:, c] > 0)[0].tolist()
        if not rows:
            raise RuntimeError(f"EC4 class {ec_order[c]} has 0 training samples!")
        ec_members_raw.append(rows)
        if len(rows) == 1:
            singleton_indices.append(rows[0])

    # Fallback Gaussian jitter augmentation ONLY if a custom split contains singleton EC4 classes
    if singleton_indices:
        rng_aug = np.random.default_rng(seed)
        n_mut = int(train_cfg.get("singleton_mutants", 10))
        extra_vecs: list[np.ndarray] = []
        extra_owner_map: dict[int, list[int]] = {}
        base_n = x_train_std.shape[0]
        for orig_idx in sorted(set(singleton_indices)):
            mut_ids: list[int] = []
            for _ in range(n_mut):
                noise = rng_aug.normal(0.0, 0.05, size=(seq_dim,)).astype(np.float32)
                extra_vecs.append(x_train_std[orig_idx] + noise)
                mut_ids.append(base_n + len(extra_vecs) - 1)
            extra_owner_map[orig_idx] = mut_ids
        x_all_np = np.concatenate([x_train_std, np.stack(extra_vecs, axis=0)], axis=0)
        y_extra = np.zeros((len(extra_vecs), n_ec4), dtype=np.uint8)
        for orig_idx, mut_ids in extra_owner_map.items():
            for mid in mut_ids:
                y_extra[mid - base_n] = y_train_ec4[orig_idx]
        y_all_ec4 = np.concatenate([y_train_ec4, y_extra], axis=0)
        for c in range(n_ec4):
            if len(ec_members_raw[c]) == 1 and ec_members_raw[c][0] in extra_owner_map:
                ec_members_raw[c] = ec_members_raw[c] + extra_owner_map[ec_members_raw[c][0]]
    else:
        x_all_np = x_train_std
        y_all_ec4 = y_train_ec4

    x_all_gpu = torch.from_numpy(x_all_np).to(device=device, dtype=torch.float32)
    x_val_gpu = torch.from_numpy(x_val_std).to(device=device, dtype=torch.float32)
    protein_has_ec = (
        torch.from_numpy(y_all_ec4 > 0).to(device=device, dtype=torch.bool) if exclude_multiec else None
    )

    ec_member_tensors = [torch.tensor(m, dtype=torch.long, device=device) for m in ec_members_raw]
    member_counts = torch.tensor([len(m) for m in ec_members_raw], dtype=torch.long, device=device)
    member_offsets = torch.zeros(n_ec4, dtype=torch.long, device=device)
    member_offsets[1:] = torch.cumsum(member_counts[:-1], dim=0)
    member_flat = torch.cat(ec_member_tensors, dim=0)

    base_model = build_clean_model(model_cfg, in_dim=seq_dim).to(device)
    model: nn.Module = DDP(base_model, device_ids=[local_rank]) if world_size > 1 else base_model

    criterion = nn.TripletMarginLoss(margin=margin, reduction="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay)

    # Initial hard-negative mining from input ESM-3 centroids (exact upstream CLEAN)
    raw_centers = compute_ec_centers(x_all_gpu, ec_member_tensors)
    hard_neg_idx, hard_neg_probs = compute_hard_negatives(raw_centers, top_k=hard_neg_k)
    del raw_centers

    # Pad EC4 list evenly across DDP ranks so every rank executes identical mini-batch counts
    all_ecs_rep = torch.arange(n_ec4, device=device, dtype=torch.long).repeat(triplets_per_ec)
    rem = int(all_ecs_rep.numel()) % world_size
    if rem != 0:
        pad = all_ecs_rep[: world_size - rem]
        all_ecs_rep = torch.cat([all_ecs_rep, pad], dim=0)
    local_ecs_rep = all_ecs_rep[rank::world_size]

    ckpt_dir = Path(storage_cfg["checkpoint_dir"])
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"
    top_k_maxsep = int(metrics_cfg.get("maxsep_top_k", 10))

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    total_triplet_steps = 0
    history: list[dict[str, Any]] = []
    t_start = time.time()

    if rank == 0:
        n_params = sum(p.numel() for p in base_model.parameters())
        logging.info(
            "[CLEAN] Start training | world_size=%d device=%s params=%d train=%d val=%d ec4=%d "
            "epochs=%d steps/ep=%d adaptive_rate=%d feature_norm=%s exclude_multiec=%s",
            world_size, device, n_params, train_sp.num_samples, val_sp.num_samples, n_ec4,
            epochs, steps_per_epoch, adaptive_rate, feature_norm, exclude_multiec,
        )

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_batches = 0
        t_ep = time.time()

        for _ in range(steps_per_epoch):
            if total_triplet_steps > 0 and total_triplet_steps % adaptive_rate == 0:
                if bool(train_cfg.get("reset_optimizer_on_refresh", True)):
                    optimizer = torch.optim.Adam(
                        model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay
                    )
                proj_tr = project_features(base_model, x_all_gpu, out_dim=out_dim)
                centers_cur = compute_ec_centers(proj_tr, ec_member_tensors)
                hard_neg_idx, hard_neg_probs = compute_hard_negatives(centers_cur, top_k=hard_neg_k)
                model.train()

            anc_idx, pos_idx, neg_idx = sample_clean_triplets(
                local_ecs_rep,
                member_counts,
                member_offsets,
                member_flat,
                hard_neg_idx,
                hard_neg_probs,
                protein_has_ec=protein_has_ec,
            )

            for s in range(0, anc_idx.shape[0], batch_size):
                xa = x_all_gpu[anc_idx[s : s + batch_size]]
                xp = x_all_gpu[pos_idx[s : s + batch_size]]
                xn = x_all_gpu[neg_idx[s : s + batch_size]]
                optimizer.zero_grad(set_to_none=True)
                cat = torch.cat([xa, xp, xn], dim=0)
                out = model(cat)
                b = xa.shape[0]
                loss = criterion(out[:b], out[b : 2 * b], out[2 * b :])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite triplet loss at epoch={epoch} step={total_triplet_steps}")
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                ep_loss += float(loss.item())
                ep_batches += 1

            total_triplet_steps += 1

        # Validation on rank 0 using strictly train-derived EC4 centroids
        stop_flag = 0
        if rank == 0:
            proj_tr = project_features(base_model, x_all_gpu, out_dim=out_dim)
            centers = compute_ec_centers(proj_tr, ec_member_tensors)
            proj_val = project_features(base_model, x_val_gpu, out_dim=out_dim)
            val_dists = compute_distances_np(proj_val, centers)
            val_preds, val_scores = decode_clean_max_separation(
                val_dists, ec_order, ec4_map, label_maps, top_k=top_k_maxsep
            )
            val_metrics, _ = compute_catree_micro_metrics(
                val_sp.targets, val_scores, val_preds, parent_child_maps, metric_prefix="val"
            )
            val_ec4_f1 = float(val_metrics["val_ec4_f1_micro"])
            val_mean_f1 = float(val_metrics["val_mean_f1_micro"])
            val_overall_f1 = float(val_metrics["val_overall_f1_micro"])
            avg_loss = ep_loss / max(1, ep_batches)

            improved = val_ec4_f1 > best_score + 1e-6
            if improved:
                best_score = val_ec4_f1
                best_epoch = epoch
                no_improve = 0
                payload = {
                    "model_name": "CLEAN",
                    "seq_encoder": "esm3",
                    "epoch": epoch,
                    "triplet_steps": total_triplet_steps,
                    "seq_dim": seq_dim,
                    "out_dim": out_dim,
                    "model_state_dict": base_model.state_dict(),
                    "standardizer_state_dict": standardizer.state_dict(),
                    "ec_order": ec_order,
                    "ec_centers": centers.detach().cpu(),
                    "label_maps": label_maps,
                    "val_ec4_f1_micro": val_ec4_f1,
                    "val_mean_f1_micro": val_mean_f1,
                    "val_overall_f1_micro": val_overall_f1,
                    "config": config,
                }
                torch.save(payload, best_path)
            else:
                no_improve += 1

            history.append(
                {
                    "epoch": epoch,
                    "triplet_steps": total_triplet_steps,
                    "train_loss": avg_loss,
                    "val_ec4_f1_micro": val_ec4_f1,
                    "val_mean_f1_micro": val_mean_f1,
                    "val_overall_f1_micro": val_overall_f1,
                    "elapsed_sec": round(time.time() - t_ep, 2),
                }
            )
            logging.info(
                "[CLEAN] Epoch %03d/%03d (steps=%d) | loss=%.5f | val_ec4_f1=%.4f "
                "val_mean_f1=%.4f val_overall_f1=%.4f | best=%.4f@%03d | %.1fs",
                epoch, epochs, total_triplet_steps, avg_loss, val_ec4_f1,
                val_mean_f1, val_overall_f1, best_score, best_epoch, time.time() - t_ep,
            )
            if no_improve >= patience:
                stop_flag = 1
                logging.info("[CLEAN] Early stopping at epoch %d (best=%d, val_ec4_f1=%.4f)", epoch, best_epoch, best_score)

        if world_size > 1:
            t_stop = torch.tensor([stop_flag], dtype=torch.long, device=device)
            dist.broadcast(t_stop, src=0)
            stop_flag = int(t_stop.item())
        if stop_flag == 1:
            break

    if rank == 0:
        proj_tr = project_features(base_model, x_all_gpu, out_dim=out_dim)
        centers_last = compute_ec_centers(proj_tr, ec_member_tensors)
        torch.save(
            {
                "model_name": "CLEAN",
                "seq_encoder": "esm3",
                "epoch": epoch,
                "triplet_steps": total_triplet_steps,
                "seq_dim": seq_dim,
                "out_dim": out_dim,
                "model_state_dict": base_model.state_dict(),
                "standardizer_state_dict": standardizer.state_dict(),
                "ec_order": ec_order,
                "ec_centers": centers_last.detach().cpu(),
                "label_maps": label_maps,
                "config": config,
            },
            last_path,
        )
        repro_dir = Path(storage_cfg["reproducibility_dir"])
        repro_dir.mkdir(parents=True, exist_ok=True)
        (repro_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        (repro_dir / "fairness_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    _barrier(world_size, local_rank)
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()

    return {
        "status": "completed",
        "best_epoch": best_epoch,
        "best_val_ec4_f1_micro": best_score,
        "checkpoint": str(best_path),
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
