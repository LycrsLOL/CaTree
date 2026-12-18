from __future__ import annotations

import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from functools import partial
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from baseline.clean_contact.config import ensure_output_dirs, validate_storage_paths  # noqa: E402
from baseline.clean_contact.data import load_matched_datasets  # noqa: E402
from baseline.clean_contact.decoding import (  # noqa: E402
    calibrate_global_micro_f1_thresholds,
    decode_with_calibrated_thresholds,
)
from baseline.clean_contact.metrics import compute_catree_micro_metrics  # noqa: E402
from catree.dataloader.ec_labels import LEVELS  # noqa: E402

from .model import (
    DEFAULT_MAX_SEQ_LEN,
    DeepECTransformerESM3Dataset,
    build_deepectransformer_model,
    collate_esm3_batch,
    collate_tokens,
    encode_sequences,
)


def _worker_init_fn(_worker_id: int) -> None:
    torch.set_num_threads(1)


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


def make_length_bucketed_batches(
    lengths: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    bucket_mult: int = 32,
) -> list[np.ndarray]:
    """Group similar-length sequences to minimize padding overhead while preserving shuffled batch order."""
    perm = indices[rng.permutation(len(indices))]
    chunk = batch_size * bucket_mult
    batches: list[np.ndarray] = []
    for s in range(0, len(perm), chunk):
        part = perm[s : s + chunk]
        order = np.argsort(lengths[part], kind="mergesort")
        part = part[order]
        for j in range(0, len(part), batch_size):
            batches.append(part[j : j + batch_size].copy())
    order_b = rng.permutation(len(batches))
    return [batches[int(i)] for i in order_b]


def compute_multilevel_focal_loss(
    logits: torch.Tensor,
    targets_by_lv: Mapping[str, torch.Tensor],
    level_slices: Mapping[str, tuple[int, int]],
    level_weights: Mapping[str, float],
    *,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Exact DeepECtransformer FocalLoss(gamma=1.0) balanced cleanly across EC1-EC4."""
    total = logits.new_tensor(0.0, dtype=torch.float32)
    logits_f = logits.float()
    g = float(gamma)
    for lv in LEVELS:
        a, b = level_slices[lv]
        y = targets_by_lv[lv]
        bce = F.binary_cross_entropy_with_logits(logits_f[:, a:b], y, reduction="none")
        pt = torch.exp(-bce)
        focal = ((1.0 - pt).clamp_min(0.0) ** g) * bce
        if lv != "ec1":
            has_pos = (y.sum(dim=1, keepdim=True) > 0).to(dtype=torch.float32)
            denom = (has_pos.sum() * float(b - a)).clamp_min(1.0)
            lv_loss = (focal * has_pos).sum() / denom
        else:
            lv_loss = focal.mean()
        total = total + float(level_weights.get(lv, 1.0)) * lv_loss
    return total


@torch.no_grad()
def predict_deepectransformer_probs(
    model: nn.Module,
    encoded_seqs: Sequence[np.ndarray],
    label_lengths: Sequence[int],
    device: torch.device,
    *,
    batch_size: int = 128,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    amp_enabled: bool = True,
) -> dict[str, np.ndarray]:
    was_training = model.training
    model.eval()
    n = len(encoded_seqs)
    lengths = np.asarray([len(a) for a in encoded_seqs], dtype=np.int32)
    order = np.argsort(lengths, kind="mergesort")
    out_all = np.empty((n, int(sum(label_lengths))), dtype=np.float32)
    use_amp = amp_enabled and device.type == "cuda"
    for s in range(0, n, int(batch_size)):
        idx = order[s : s + int(batch_size)]
        input_ids, attn_mask = collate_tokens(encoded_seqs, idx, device, max_seq_len=max_seq_len)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(input_ids, attn_mask).float()
        out_all[idx] = torch.sigmoid(logits).cpu().numpy()
    if was_training:
        model.train()
    res: dict[str, np.ndarray] = {}
    off = 0
    for lv, length in zip(LEVELS, label_lengths):
        res[lv] = out_all[:, off : off + int(length)]
        off += int(length)
    return res


@torch.no_grad()
def predict_deepectransformer_esm3_probs(
    model: nn.Module,
    graph_paths: Sequence[str],
    label_lengths: Sequence[int],
    device: torch.device,
    *,
    batch_size: int = 128,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    num_workers: int = 2,
    amp_enabled: bool = True,
) -> dict[str, np.ndarray]:
    was_training = model.training
    model.eval()
    ds = DeepECTransformerESM3Dataset(graph_paths, max_seq_len=max_seq_len)
    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=(device.type == "cuda"),
        collate_fn=partial(collate_esm3_batch, max_seq_len=max_seq_len),
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
    )
    n = len(graph_paths)
    out_all = np.empty((n, int(sum(label_lengths))), dtype=np.float32)
    use_amp = amp_enabled and device.type == "cuda"
    for feats, attn_mask, idx in loader:
        feats = feats.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(feats, attn_mask).float()
        out_all[idx] = torch.sigmoid(logits).cpu().numpy()
    if was_training:
        model.train()
    res: dict[str, np.ndarray] = {}
    off = 0
    for lv, length in zip(LEVELS, label_lengths):
        res[lv] = out_all[:, off : off + int(length)]
        off += int(length)
    return res


def _build_warmup_cosine(optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int, min_lr_ratio: float = 0.02):
    def lr_lambda(ep: int) -> float:
        if warmup_epochs > 0 and ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_train(
    config: dict[str, Any],
    *,
    dry_run: bool = False,
    epochs_override: int | None = None,
    resume_checkpoint: str | None = None,
) -> dict[str, Any]:
    """Train paper-faithful DeepECtransformer (raw AA seq or ESM-3 matched) strictly aligned to CaTree."""
    train_start_wall = time.monotonic()
    validate_storage_paths(config)
    storage_cfg = config.get("storage") or {}
    model_cfg = config.get("model") or {}
    train_cfg = config.get("train") or {}
    loss_cfg = config.get("loss") or {}
    metrics_cfg = config.get("metrics") or {}
    raw_wall_limit = os.environ.get("CATREE_MAX_WALL_SECONDS")
    if raw_wall_limit in {None, ""}:
        raw_wall_limit = train_cfg.get("max_wall_seconds")
    max_wall_seconds = float(raw_wall_limit) if raw_wall_limit not in {None, "", 0, "0"} else 0.0

    bundle = load_matched_datasets(config, include_external=True, verify_catree_artifacts=True)
    label_maps = bundle["label_maps"]
    parent_child_maps = bundle["parent_child_maps"]
    splits = bundle["splits"]
    audit = bundle["audit"]

    train_sp = splits["train"]
    val_sp = splits["val"]

    label_lengths = [len(label_maps[lv]) for lv in LEVELS]
    total_classes = int(sum(label_lengths))
    level_slices: dict[str, tuple[int, int]] = {}
    off = 0
    for lv, length in zip(LEVELS, label_lengths):
        level_slices[lv] = (off, off + int(length))
        off += int(length)

    input_mode = str(model_cfg.get("input_mode", "seq")).strip().lower()
    esm_dim = int(model_cfg.get("esm_dim", 1536))
    max_seq_len = int(model_cfg.get("max_seq_len", DEFAULT_MAX_SEQ_LEN))
    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 100))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 4))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.02))
    batch_size = int(train_cfg.get("batch_size", 32))
    eval_batch_size = int(train_cfg.get("eval_batch_size", 128))
    num_workers = int(train_cfg.get("num_workers", 2 if input_mode == "esm3" else 0))
    lr = float(train_cfg.get("learning_rate", 1.0e-3))
    wd = float(train_cfg.get("weight_decay", 1.0e-4))
    grad_clip = float(train_cfg.get("gradient_clip_norm", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 20))
    seed = int(train_cfg.get("seed", 42))
    focal_gamma = float(loss_cfg.get("focal_gamma", 1.0))
    level_weights = dict(loss_cfg.get("ec_level_weights") or {"ec1": 0.5, "ec2": 0.8, "ec3": 1.0, "ec4": 1.3})

    if dry_run:
        summary = {
            "status": "dry_run",
            "model": "DeepECtransformer",
            "input_mode": input_mode,
            "esm_dim": esm_dim if input_mode == "esm3" else None,
            "hidden_size": int(model_cfg.get("hidden_size", 128)),
            "num_layers": int(model_cfg.get("num_layers", 2)),
            "num_heads": int(model_cfg.get("num_heads", 8)),
            "intermediate_size": int(model_cfg.get("intermediate_size", 256)),
            "max_seq_len": max_seq_len,
            "focal_gamma": focal_gamma,
            "total_classes": total_classes,
            "epochs": epochs,
            "batch_size_per_gpu": batch_size,
            "patience": patience,
            "seed": seed,
            "checkpoint_dir": str(storage_cfg["checkpoint_dir"]),
            "audit": audit,
        }
        logging.info("[DeepECtransformer] TRAIN DRY RUN PASSED:\n%s", json.dumps(summary, indent=2, ensure_ascii=False))
        return summary

    rank, local_rank, world_size, device = _init_distributed(train_cfg)
    _seed_everything(seed + rank)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_enabled = bool(train_cfg.get("amp", True)) and device.type == "cuda"

    if rank == 0:
        ensure_output_dirs(config)
    _barrier(world_size, local_rank)

    tr_encoded: list[np.ndarray] = []
    tr_lengths = np.empty(0, dtype=np.int32)
    val_encoded: list[np.ndarray] = []
    tr_loader: DataLoader | None = None
    tr_sampler = None
    if input_mode == "esm3":
        tr_ds = DeepECTransformerESM3Dataset(train_sp.graph_paths, max_seq_len=max_seq_len)
        tr_sampler = (
            torch.utils.data.distributed.DistributedSampler(tr_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
            if world_size > 1
            else None
        )
        tr_loader = DataLoader(
            tr_ds,
            batch_size=batch_size,
            shuffle=(tr_sampler is None),
            sampler=tr_sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
            prefetch_factor=2 if num_workers > 0 else None,
            collate_fn=partial(collate_esm3_batch, max_seq_len=max_seq_len),
            worker_init_fn=_worker_init_fn if num_workers > 0 else None,
        )
        n_train = len(train_sp.graph_paths)
    else:
        tr_encoded = encode_sequences(train_sp.sequences, max_seq_len=max_seq_len)
        tr_lengths = np.asarray([len(a) for a in tr_encoded], dtype=np.int32)
        val_encoded = encode_sequences(val_sp.sequences, max_seq_len=max_seq_len)
        n_train = len(tr_encoded)

    base_model = build_deepectransformer_model(model_cfg, num_classes=total_classes).to(device)
    model: nn.Module = (
        DDP(base_model, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
        if world_size > 1
        else base_model
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = _build_warmup_cosine(optimizer, epochs=epochs, warmup_epochs=warmup_epochs, min_lr_ratio=min_lr_ratio)

    ckpt_dir = Path(storage_cfg["checkpoint_dir"])
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"
    thr_steps = int(metrics_cfg.get("threshold_steps", 196))
    thr_min = float(metrics_cfg.get("threshold_min", 0.02))
    thr_max = float(metrics_cfg.get("threshold_max", 0.995))

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, Any]] = []
    start_epoch = 1
    t_start = time.time()

    resume_path: Path | None = None
    if resume_checkpoint:
        cand = last_path if str(resume_checkpoint).strip().lower() == "last" else Path(str(resume_checkpoint))
        if cand.is_file():
            resume_path = cand
    if resume_path is not None:
        r_ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        base_model.load_state_dict(r_ckpt["model_state_dict"])
        if "optimizer_state_dict" in r_ckpt:
            optimizer.load_state_dict(r_ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in r_ckpt:
            scheduler.load_state_dict(r_ckpt["scheduler_state_dict"])
        completed_ep = int(r_ckpt.get("epoch", 0))
        start_epoch = completed_ep + 1
        best_score = float(r_ckpt.get("best_score", -1.0))
        best_epoch = int(r_ckpt.get("best_epoch", 0))
        no_improve = int(r_ckpt.get("no_improve", 0))
        if isinstance(r_ckpt.get("history"), list):
            history = list(r_ckpt["history"])
        if rank == 0:
            logging.info(
                "[DeepECtransformer] Resumed from %s | mode=%s completed=%d next=%d best=%.4f@%03d no_improve=%d",
                resume_path, input_mode, completed_ep, start_epoch, best_score, best_epoch, no_improve,
            )

    if rank == 0:
        n_params = sum(p.numel() for p in base_model.parameters())
        logging.info(
            "[DeepECtransformer] Start training | mode=%s world_size=%d device=%s params=%d train=%d val=%d "
            "classes=%d batch/gpu=%d epochs=%d(start=%d) patience=%d heads=%d intermediate=%d gamma=%.1f wall_limit=%.0fs",
            input_mode, world_size, device, n_params, n_train, val_sp.num_samples, total_classes, batch_size,
            epochs, start_epoch, patience, int(model_cfg.get("num_heads", 8)),
            int(model_cfg.get("intermediate_size", 256)), focal_gamma, max_wall_seconds,
        )

    time_limit_reached = False
    last_completed_epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        ep_loss = 0.0
        steps = 0
        t_ep = time.time()

        if input_mode == "esm3":
            assert tr_loader is not None
            if tr_sampler is not None:
                tr_sampler.set_epoch(epoch)
            for feats, attn_mask, idx in tr_loader:
                feats = feats.to(device, non_blocking=True)
                attn_mask = attn_mask.to(device, non_blocking=True)
                yb = {
                    lv: torch.from_numpy(train_sp.targets[lv][idx].astype(np.float32, copy=False)).to(
                        device, non_blocking=True
                    )
                    for lv in LEVELS
                }
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    logits = model(feats, attn_mask)
                    loss = compute_multilevel_focal_loss(
                        logits, yb, level_slices, level_weights, gamma=focal_gamma
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite DeepECtransformer(ESM-3) loss at epoch={epoch}")
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                ep_loss += float(loss.item())
                steps += 1
        else:
            rng = np.random.default_rng(seed + epoch)
            all_idx = np.arange(n_train, dtype=np.int64)
            batches = make_length_bucketed_batches(tr_lengths, all_idx, batch_size, rng)
            n_batches = (len(batches) // world_size) * world_size
            local_batches = batches[rank:n_batches:world_size]
            for idx in local_batches:
                input_ids, attn_mask = collate_tokens(tr_encoded, idx, device, max_seq_len=max_seq_len)
                yb = {
                    lv: torch.from_numpy(train_sp.targets[lv][idx].astype(np.float32, copy=False)).to(
                        device, non_blocking=True
                    )
                    for lv in LEVELS
                }
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    logits = model(input_ids, attn_mask)
                    loss = compute_multilevel_focal_loss(
                        logits, yb, level_slices, level_weights, gamma=focal_gamma
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite DeepECtransformer loss at epoch={epoch}")
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                ep_loss += float(loss.item())
                steps += 1
        scheduler.step()

        stop_flag = 0
        if rank == 0:
            if input_mode == "esm3":
                val_probs = predict_deepectransformer_esm3_probs(
                    base_model,
                    val_sp.graph_paths,
                    label_lengths,
                    device,
                    batch_size=eval_batch_size,
                    max_seq_len=max_seq_len,
                    num_workers=num_workers,
                    amp_enabled=amp_enabled,
                )
            else:
                val_probs = predict_deepectransformer_probs(
                    base_model,
                    val_encoded,
                    label_lengths,
                    device,
                    batch_size=eval_batch_size,
                    max_seq_len=max_seq_len,
                    amp_enabled=amp_enabled,
                )
            val_thr = calibrate_global_micro_f1_thresholds(
                val_sp.targets, val_probs, steps=thr_steps, min_threshold=thr_min, max_threshold=thr_max
            )
            val_preds = decode_with_calibrated_thresholds(val_probs, val_thr, parent_child_maps, top_down=False)
            val_metrics, _ = compute_catree_micro_metrics(
                val_sp.targets, val_probs, val_preds, parent_child_maps, metric_prefix="val", thresholds=val_thr
            )
            val_ec4_f1 = float(val_metrics["val_ec4_f1_micro"])
            val_mean_f1 = float(val_metrics["val_mean_f1_micro"])
            val_overall_f1 = float(val_metrics["val_overall_f1_micro"])
            avg_loss = ep_loss / max(1, steps)
            cur_lr = float(optimizer.param_groups[0]["lr"])

            if val_ec4_f1 > best_score + 1e-6:
                best_score = val_ec4_f1
                best_epoch = epoch
                no_improve = 0
                torch.save(
                    {
                        "model_name": "DeepECtransformer",
                        "input_mode": input_mode,
                        "esm_dim": esm_dim if input_mode == "esm3" else None,
                        "epoch": epoch,
                        "label_lengths": label_lengths,
                        "label_maps": label_maps,
                        "model_state_dict": base_model.state_dict(),
                        "val_ec4_f1_micro": val_ec4_f1,
                        "val_mean_f1_micro": val_mean_f1,
                        "val_overall_f1_micro": val_overall_f1,
                        "val_thresholds": val_thr,
                        "config": config,
                    },
                    best_path,
                )
            else:
                no_improve += 1

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": avg_loss,
                    "lr": cur_lr,
                    "val_ec4_f1_micro": val_ec4_f1,
                    "val_mean_f1_micro": val_mean_f1,
                    "val_overall_f1_micro": val_overall_f1,
                    "val_hierarchy_violation_rate": float(val_metrics["val_hierarchy_violation_rate"]),
                    "elapsed_sec": round(time.time() - t_ep, 2),
                }
            )
            logging.info(
                "[DeepECtransformer:%s] Epoch %03d/%03d | loss=%.5f lr=%.2e | val_ec4_f1=%.4f "
                "val_mean_f1=%.4f val_overall_f1=%.4f | best=%.4f@%03d | %.1fs",
                input_mode, epoch, epochs, avg_loss, cur_lr, val_ec4_f1, val_mean_f1, val_overall_f1,
                best_score, best_epoch, time.time() - t_ep,
            )
            torch.save(
                {
                    "model_name": "DeepECtransformer",
                    "input_mode": input_mode,
                    "esm_dim": esm_dim if input_mode == "esm3" else None,
                    "epoch": epoch,
                    "label_lengths": label_lengths,
                    "label_maps": label_maps,
                    "model_state_dict": base_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "no_improve": no_improve,
                    "history": history,
                    "config": config,
                },
                last_path,
            )
            if no_improve >= patience:
                stop_flag = 1
                logging.info(
                    "[DeepECtransformer:%s] Early stopping at epoch %d (best=%d, val_ec4_f1=%.4f)",
                    input_mode, epoch, best_epoch, best_score,
                )

        last_completed_epoch = epoch
        if world_size > 1:
            t_stop = torch.tensor([stop_flag], dtype=torch.long, device=device)
            dist.broadcast(t_stop, src=0)
            stop_flag = int(t_stop.item())
        if stop_flag == 1:
            break

        wall_flag = 0
        if rank == 0 and epoch < epochs and max_wall_seconds > 0.0:
            elapsed_wall = time.monotonic() - train_start_wall
            if elapsed_wall >= max_wall_seconds:
                wall_flag = 1
                logging.info(
                    "[DeepECtransformer:%s] Soft wall-time budget reached at epoch %03d/%03d (%.1fs >= %.1fs); exiting 75 for seamless resume.",
                    input_mode, epoch, epochs, elapsed_wall, max_wall_seconds,
                )
        if world_size > 1:
            t_wall = torch.tensor([wall_flag], dtype=torch.long, device=device)
            dist.broadcast(t_wall, src=0)
            wall_flag = int(t_wall.item())
        if wall_flag == 1:
            time_limit_reached = True
            break

    if rank == 0:
        torch.save(
            {
                "model_name": "DeepECtransformer",
                "input_mode": input_mode,
                "esm_dim": esm_dim if input_mode == "esm3" else None,
                "epoch": last_completed_epoch,
                "label_lengths": label_lengths,
                "label_maps": label_maps,
                "model_state_dict": base_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "no_improve": no_improve,
                "history": history,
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
        "status": "time_limit_reached" if time_limit_reached else "completed",
        "input_mode": input_mode,
        "last_completed_epoch": last_completed_epoch,
        "target_epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_ec4_f1_micro": best_score,
        "checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
