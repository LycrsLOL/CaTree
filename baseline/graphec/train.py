from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader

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
from catree.dataloader.label_repair import normalize_split_name, read_csv_rows  # noqa: E402

from .model import build_graphec_stage1, build_graphec_stage2


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init_fn(_worker_id: int) -> None:
    torch.set_num_threads(1)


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


def parse_active_site_positions(raw: Any) -> list[int]:
    """Parse 1-indexed active-site annotations (e.g. '118;209') into sorted 0-indexed positions."""
    if raw is None:
        return []
    text = str(raw).strip()
    if not text:
        return []
    out: list[int] = []
    for tok in re.split(r"[;,\s]+", text):
        if tok.isdigit():
            pos = int(tok) - 1
            if pos >= 0:
                out.append(pos)
    return sorted(set(out))


def load_train_active_sites_map(train_csv: str | Path, split_column: str = "split") -> dict[str, list[int]]:
    """Extract active-site residue indices strictly from the training split (zero val/test leakage!)."""
    rows = read_csv_rows(str(train_csv))
    out: dict[str, list[int]] = {}
    for row in rows:
        sp = normalize_split_name(row.get(split_column) or row.get("split") or row.get("Split"))
        if sp != "train":
            continue
        uid = str(row.get("uniprot_id") or row.get("ID") or "").strip()
        raw_as = row.get("Active Sites") or row.get("active_sites") or ""
        positions = parse_active_site_positions(raw_as)
        if uid and positions:
            out[uid] = positions
    return out


class GraphECDataset(Dataset):
    def __init__(
        self,
        graph_paths: Sequence[str],
        identifiers: Sequence[str],
        *,
        indices: Sequence[int] | None = None,
        active_sites_by_id: Mapping[str, list[int]] | None = None,
    ) -> None:
        self.graph_paths = list(graph_paths)
        self.identifiers = list(identifiers)
        self.indices = list(indices) if indices is not None else list(range(len(graph_paths)))
        self.active_sites_by_id = active_sites_by_id

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Data:
        idx = self.indices[i]
        d = torch.load(self.graph_paths[idx], map_location="cpu", weights_only=False)
        n = int(d.x.size(0))
        out = Data(
            x=d.x,  # float16 until GPU transfer
            edge_index=d.edge_index.long(),
            edge_attr=d.edge_attr,
            seq_pos=torch.arange(n, dtype=torch.long),
            sample_idx=torch.tensor(idx, dtype=torch.long),
        )
        if self.active_sites_by_id is not None:
            uid = self.identifiers[idx]
            y_as = torch.zeros(n, dtype=torch.float32)
            for pos in self.active_sites_by_id.get(uid, ()):
                if 0 <= pos < n:
                    y_as[pos] = 1.0
            out.y_as = y_as
        return out


def compute_multilevel_bce_loss(
    logits: torch.Tensor,
    targets_by_lv: Mapping[str, torch.Tensor],
    level_slices: Mapping[str, tuple[int, int]],
    level_weights: Mapping[str, float],
) -> torch.Tensor:
    """Paper-faithful multi-label Binary Cross-Entropy across EC1-EC4 (matching GraphEC BCE + CaTree level weights)."""
    total = logits.new_tensor(0.0, dtype=torch.float32)
    logits_f = logits.float()
    for lv in LEVELS:
        a, b = level_slices[lv]
        y = targets_by_lv[lv]
        bce = F.binary_cross_entropy_with_logits(logits_f[:, a:b], y, reduction="none")
        if lv != "ec1":
            has_pos = (y.sum(dim=1, keepdim=True) > 0).to(dtype=torch.float32)
            denom = (has_pos.sum() * float(b - a)).clamp_min(1.0)
            lv_loss = (bce * has_pos).sum() / denom
        else:
            lv_loss = bce.mean()
        total = total + float(level_weights.get(lv, 1.0)) * lv_loss
    return total


@torch.no_grad()
def predict_graphec_probs(
    model: nn.Module,
    graph_paths: Sequence[str],
    identifiers: Sequence[str],
    label_lengths: Sequence[int],
    device: torch.device,
    *,
    batch_size: int = 64,
    num_workers: int = 4,
    amp_enabled: bool = True,
) -> dict[str, np.ndarray]:
    was_training = model.training
    model.eval()
    ds = GraphECDataset(graph_paths, identifiers)
    loader = PyGDataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=(device.type == "cuda"),
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
    )
    n = len(graph_paths)
    out_all = np.empty((n, int(sum(label_lengths))), dtype=np.float32)
    use_amp = amp_enabled and device.type == "cuda"
    for batch in loader:
        idx = batch.sample_idx.numpy()
        batch = batch.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(batch).float()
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


def _train_stage1_active_site(
    train_paths: Sequence[str],
    train_ids: Sequence[str],
    active_sites_by_id: Mapping[str, list[int]],
    model_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    ckpt_path: Path,
    *,
    esm_dim: int,
    seed: int,
    rank: int,
    local_rank: int,
    world_size: int,
    device: torch.device,
) -> Path:
    if ckpt_path.is_file() and not bool(train_cfg.get("force_retrain_stage1", False)):
        if rank == 0:
            logging.info("[GraphEC Stage 1] Reusing existing active-site checkpoint: %s", ckpt_path)
        _barrier(world_size, local_rank)
        return ckpt_path

    site_indices = [i for i, uid in enumerate(train_ids) if uid in active_sites_by_id]
    if len(site_indices) < 20:
        raise RuntimeError(f"Insufficient training active-site annotations for GraphEC Stage 1: {len(site_indices)}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(site_indices)
    n_val = max(100, int(0.1 * len(perm)))
    val_idx = perm[:n_val].tolist()
    tr_idx = perm[n_val:].tolist()

    batch_size = int(train_cfg.get("stage1_batch_size", train_cfg.get("batch_size", 32)))
    eval_batch_size = int(train_cfg.get("eval_batch_size", 64))
    num_workers = int(train_cfg.get("num_workers", 4))
    s1_epochs = int(train_cfg.get("stage1_epochs", 20))
    s1_patience = int(train_cfg.get("stage1_patience", 6))
    s1_lr = float(train_cfg.get("stage1_learning_rate", 1.0e-3))
    s1_wd = float(train_cfg.get("weight_decay", 1.0e-4))
    pos_weight_val = float(train_cfg.get("stage1_pos_weight", 15.0))
    grad_clip = float(train_cfg.get("gradient_clip_norm", 1.0))
    amp_enabled = bool(train_cfg.get("amp", True)) and device.type == "cuda"

    if rank == 0:
        logging.info(
            "[GraphEC Stage 1] Training GraphEC_AS strictly on train active-site cohort: "
            "tr=%d, val=%d, epochs=%d, patience=%d, batch/gpu=%d",
            len(tr_idx), len(val_idx), s1_epochs, s1_patience, batch_size,
        )

    tr_ds = GraphECDataset(train_paths, train_ids, indices=tr_idx, active_sites_by_id=active_sites_by_id)
    val_ds = GraphECDataset(train_paths, train_ids, indices=val_idx, active_sites_by_id=active_sites_by_id)
    tr_sampler = (
        torch.utils.data.distributed.DistributedSampler(tr_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
        if world_size > 1
        else None
    )
    tr_loader = PyGDataLoader(
        tr_ds,
        batch_size=batch_size,
        shuffle=(tr_sampler is None),
        sampler=tr_sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
    )
    val_loader = PyGDataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
    )

    base_as = build_graphec_stage1(model_cfg, esm_dim=esm_dim).to(device)
    as_model: nn.Module = (
        DDP(base_as, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
        if world_size > 1
        else base_as
    )
    opt = torch.optim.AdamW(as_model.parameters(), lr=s1_lr, weight_decay=s1_wd)
    sched = _build_warmup_cosine(opt, epochs=s1_epochs, warmup_epochs=2, min_lr_ratio=0.05)
    pos_w = torch.tensor([pos_weight_val], device=device, dtype=torch.float32)

    best_auc = -1.0
    best_ep = 0
    no_improve = 0
    t0 = time.time()

    for ep in range(1, s1_epochs + 1):
        if tr_sampler is not None:
            tr_sampler.set_epoch(ep)
        as_model.train()
        ep_loss = 0.0
        steps = 0
        for batch in tr_loader:
            batch = batch.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                logits = as_model(batch)
                loss = F.binary_cross_entropy_with_logits(logits.float(), batch.y_as.float(), pos_weight=pos_w)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite Stage 1 active-site loss at epoch={ep}")
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(as_model.parameters(), grad_clip)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        sched.step()

        stop_flag = 0
        if rank == 0:
            base_as.eval()
            ys_all: list[np.ndarray] = []
            ps_all: list[np.ndarray] = []
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        p = torch.sigmoid(base_as(batch).float()).cpu().numpy()
                    ys_all.append(batch.y_as.cpu().numpy())
                    ps_all.append(p)
            y_cat = np.concatenate(ys_all)
            p_cat = np.concatenate(ps_all)
            auc = float(roc_auc_score(y_cat, p_cat)) if len(np.unique(y_cat)) > 1 else 0.5
            if auc > best_auc + 1e-5:
                best_auc = auc
                best_ep = ep
                no_improve = 0
                torch.save(
                    {"epoch": ep, "val_site_auroc": auc, "model_state_dict": base_as.state_dict()},
                    ckpt_path,
                )
            else:
                no_improve += 1
            logging.info(
                "[GraphEC Stage 1] ep=%02d/%02d | loss=%.4f | val_site_AUROC=%.4f | best=%.4f@%02d | %.1fs",
                ep, s1_epochs, ep_loss / max(1, steps), auc, best_auc, best_ep, time.time() - t0,
            )
            if no_improve >= s1_patience:
                stop_flag = 1
                logging.info("[GraphEC Stage 1] Early stopped at epoch %d (best=%d, AUROC=%.4f)", ep, best_ep, best_auc)

        if world_size > 1:
            t_stop = torch.tensor([stop_flag], dtype=torch.long, device=device)
            dist.broadcast(t_stop, src=0)
            stop_flag = int(t_stop.item())
        if stop_flag == 1:
            break

    _barrier(world_size, local_rank)
    return ckpt_path


def run_train(
    config: dict[str, Any],
    *,
    dry_run: bool = False,
    epochs_override: int | None = None,
    resume_checkpoint: str | None = None,
) -> dict[str, Any]:
    """Train representation-matched GraphEC (Stage 1 GraphEC-AS + Stage 2 GraphEC) strictly matched to CaTree."""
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
    train_csv = config["datasets"]["train"]["csv"]
    split_col = str(train_cfg.get("split_column", "split"))
    active_sites_by_id = load_train_active_sites_map(train_csv, split_column=split_col)

    esm_dim = int(model_cfg.get("esm_dim", 1536))
    label_lengths = [len(label_maps[lv]) for lv in LEVELS]
    total_classes = int(sum(label_lengths))
    level_slices: dict[str, tuple[int, int]] = {}
    off = 0
    for lv, length in zip(LEVELS, label_lengths):
        level_slices[lv] = (off, off + int(length))
        off += int(length)

    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 100))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 4))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.02))
    batch_size = int(train_cfg.get("batch_size", 32))
    eval_batch_size = int(train_cfg.get("eval_batch_size", 64))
    num_workers = int(train_cfg.get("num_workers", 4))
    lr = float(train_cfg.get("learning_rate", 5.0e-4))
    wd = float(train_cfg.get("weight_decay", 1.0e-4))
    grad_clip = float(train_cfg.get("gradient_clip_norm", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 20))
    seed = int(train_cfg.get("seed", 42))
    level_weights = dict(loss_cfg.get("ec_level_weights") or {"ec1": 0.5, "ec2": 0.8, "ec3": 1.0, "ec4": 1.3})

    if dry_run:
        matched_as = sum(1 for uid in train_sp.identifiers if uid in active_sites_by_id)
        summary = {
            "status": "dry_run",
            "model": "GraphEC",
            "esm_dim": esm_dim,
            "total_classes": total_classes,
            "stage1_train_active_site_proteins": matched_as,
            "stage1_epochs": int(train_cfg.get("stage1_epochs", 20)),
            "stage2_epochs": epochs,
            "batch_size_per_gpu": batch_size,
            "patience": patience,
            "seed": seed,
            "checkpoint_dir": str(storage_cfg["checkpoint_dir"]),
            "audit": audit,
        }
        logging.info("[GraphEC] TRAIN DRY RUN PASSED:\n%s", json.dumps(summary, indent=2, ensure_ascii=False))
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

    ckpt_dir = Path(storage_cfg["checkpoint_dir"])
    as_ckpt_path = ckpt_dir / "stage1_graphec_as.pt"
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"
    t_start = time.time()

    # Stage 1: Train GraphEC_AS strictly on train active sites
    _train_stage1_active_site(
        train_sp.graph_paths,
        train_sp.identifiers,
        active_sites_by_id,
        model_cfg,
        train_cfg,
        as_ckpt_path,
        esm_dim=esm_dim,
        seed=seed,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
    )

    as_model = build_graphec_stage1(model_cfg, esm_dim=esm_dim).to(device)
    as_ckpt = torch.load(as_ckpt_path, map_location=device, weights_only=False)
    as_model.load_state_dict(as_ckpt["model_state_dict"])
    as_model.eval()

    # Stage 2: Train GraphEC EC predictor
    base_model = build_graphec_stage2(as_model, model_cfg, num_classes=total_classes, esm_dim=esm_dim).to(device)
    model: nn.Module = (
        DDP(base_model, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
        if world_size > 1
        else base_model
    )

    tr_ds = GraphECDataset(train_sp.graph_paths, train_sp.identifiers)
    tr_sampler = (
        torch.utils.data.distributed.DistributedSampler(tr_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
        if world_size > 1
        else None
    )
    tr_loader = PyGDataLoader(
        tr_ds,
        batch_size=batch_size,
        shuffle=(tr_sampler is None),
        sampler=tr_sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd)
    scheduler = _build_warmup_cosine(optimizer, epochs=epochs, warmup_epochs=warmup_epochs, min_lr_ratio=min_lr_ratio)

    thr_steps = int(metrics_cfg.get("threshold_steps", 181))
    thr_min = float(metrics_cfg.get("threshold_min", 0.05))
    thr_max = float(metrics_cfg.get("threshold_max", 0.95))

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, Any]] = []
    start_epoch = 1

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
                "[GraphEC Stage 2] Resumed from %s | completed=%d next=%d best=%.4f@%03d no_improve=%d",
                resume_path, completed_ep, start_epoch, best_score, best_epoch, no_improve,
            )

    if rank == 0:
        n_train_params = sum(p.numel() for p in trainable_params)
        logging.info(
            "[GraphEC Stage 2] Start training | world_size=%d device=%s trainable_params=%d "
            "train=%d val=%d classes=%d batch/gpu=%d epochs=%d(start=%d) patience=%d stage1_auroc=%.4f wall_limit=%.0fs",
            world_size, device, n_train_params, train_sp.num_samples, val_sp.num_samples,
            total_classes, batch_size, epochs, start_epoch, patience,
            float(as_ckpt.get("val_site_auroc", 0.0)), max_wall_seconds,
        )

    time_limit_reached = False
    last_completed_epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        if tr_sampler is not None:
            tr_sampler.set_epoch(epoch)
        model.train()
        base_model.as_model.eval()
        ep_loss = 0.0
        steps = 0
        t_ep = time.time()

        for batch in tr_loader:
            idx = batch.sample_idx.numpy()
            yb = {
                lv: torch.from_numpy(train_sp.targets[lv][idx].astype(np.float32, copy=False)).to(
                    device, non_blocking=True
                )
                for lv in LEVELS
            }
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                logits = model(batch)
                loss = compute_multilevel_bce_loss(logits, yb, level_slices, level_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite GraphEC Stage 2 loss at epoch={epoch} step={steps}")
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            optimizer.step()
            ep_loss += float(loss.item())
            steps += 1
        scheduler.step()

        stop_flag = 0
        if rank == 0:
            val_probs = predict_graphec_probs(
                base_model,
                val_sp.graph_paths,
                val_sp.identifiers,
                label_lengths,
                device,
                batch_size=eval_batch_size,
                num_workers=num_workers,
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
                        "model_name": "GraphEC",
                        "epoch": epoch,
                        "esm_dim": esm_dim,
                        "label_lengths": label_lengths,
                        "label_maps": label_maps,
                        "model_state_dict": base_model.state_dict(),
                        "stage1_site_auroc": float(as_ckpt.get("val_site_auroc", 0.0)),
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
                "[GraphEC Stage 2] Epoch %03d/%03d | loss=%.5f lr=%.2e | val_ec4_f1=%.4f "
                "val_mean_f1=%.4f val_overall_f1=%.4f | best=%.4f@%03d | %.1fs",
                epoch, epochs, avg_loss, cur_lr, val_ec4_f1, val_mean_f1, val_overall_f1,
                best_score, best_epoch, time.time() - t_ep,
            )
            torch.save(
                {
                    "model_name": "GraphEC",
                    "epoch": epoch,
                    "esm_dim": esm_dim,
                    "label_lengths": label_lengths,
                    "label_maps": label_maps,
                    "model_state_dict": base_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "no_improve": no_improve,
                    "history": history,
                    "stage1_site_auroc": float(as_ckpt.get("val_site_auroc", 0.0)),
                    "config": config,
                },
                last_path,
            )
            if no_improve >= patience:
                stop_flag = 1
                logging.info("[GraphEC Stage 2] Early stopping at epoch %d (best=%d, val_ec4_f1=%.4f)", epoch, best_epoch, best_score)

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
                    "[GraphEC Stage 2] Soft wall-time budget reached at epoch %03d/%03d (%.1fs >= %.1fs); exiting 75 for seamless resume.",
                    epoch, epochs, elapsed_wall, max_wall_seconds,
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
                "model_name": "GraphEC",
                "epoch": last_completed_epoch,
                "esm_dim": esm_dim,
                "label_lengths": label_lengths,
                "label_maps": label_maps,
                "model_state_dict": base_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "no_improve": no_improve,
                "history": history,
                "stage1_site_auroc": float(as_ckpt.get("val_site_auroc", 0.0)),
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
        "last_completed_epoch": last_completed_epoch,
        "target_epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_ec4_f1_micro": best_score,
        "checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
