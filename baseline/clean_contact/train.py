from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml

from .config import ensure_output_dirs, validate_storage_paths
from .data import load_matched_datasets
from .decoding import (
    calibrate_global_micro_f1_thresholds,
    decode_clean_max_separation,
    decode_with_calibrated_thresholds,
)
from .features import build_singleton_mutants, load_concat_modalities
from .metrics import compute_catree_micro_metrics
from .model import (
    FeatureStandardizer,
    build_clean_contact_model,
    compute_distances_np,
    compute_ec_centers,
    compute_hard_negatives,
    compute_initial_raw_centers,
    project_features,
    sample_clean_triplets,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from catree.dataloader.ec_labels import LEVELS  # noqa: E402


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return int(val)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _init_distributed(train_cfg: dict[str, Any], distributed_override: bool | None) -> tuple[bool, int, int, int]:
    if distributed_override is not None:
        want_ddp = bool(distributed_override)
    else:
        cfg_dist = train_cfg.get("distributed", "auto")
        if isinstance(cfg_dist, str) and cfg_dist.lower() == "auto":
            want_ddp = _env_int("WORLD_SIZE", 1) > 1
        else:
            want_ddp = bool(cfg_dist)
    if not want_ddp:
        return False, 0, 0, 1

    rank = _env_int("RANK", 0)
    local_rank = _env_int("LOCAL_RANK", rank)
    world_size = _env_int("WORLD_SIZE", 1)
    backend = str(train_cfg.get("dist_backend") or ("nccl" if torch.cuda.is_available() else "gloo"))
    if backend == "nccl" and not torch.cuda.is_available():
        backend = "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        timeout_sec = int(train_cfg.get("dist_timeout_seconds", 7200))
        dist.init_process_group(
            backend=backend,
            init_method=str(train_cfg.get("dist_url", "env://")),
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=timeout_sec),
        )
    return True, dist.get_rank(), local_rank, dist.get_world_size()


def _barrier(ddp_enabled: bool, local_rank: int) -> None:
    if ddp_enabled and dist.is_initialized():
        if torch.cuda.is_available() and dist.get_backend() == "nccl":
            dist.barrier(device_ids=[local_rank])
        else:
            dist.barrier()


def _cleanup_distributed(ddp_enabled: bool) -> None:
    if ddp_enabled and dist.is_initialized():
        dist.destroy_process_group()


def _resolve_device(train_cfg: dict[str, Any], device_override: str | None, ddp_enabled: bool, local_rank: int) -> torch.device:
    req = str(device_override or train_cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")).strip()
    if ddp_enabled and torch.cuda.is_available() and req.startswith("cuda"):
        return torch.device(f"cuda:{local_rank}")
    return torch.device(req)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _atomic_write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _make_optimizer(model: nn.Module, train_cfg: dict[str, Any]) -> torch.optim.Optimizer:
    opt_name = str(train_cfg.get("optimizer", "adam")).strip().lower()
    lr = float(train_cfg.get("learning_rate", 5e-4))
    wd = float(train_cfg.get("weight_decay", 0.0))
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=wd)
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=wd)
    raise ValueError(f"Unsupported train.optimizer: {opt_name!r}")


def _cross_fitted_val_calibrated_f1(
    val_targets: dict[str, np.ndarray],
    val_scores: dict[str, np.ndarray],
    parent_child_maps: dict[str, list[tuple[int, int]]],
    *,
    folds: int = 3,
    seed: int = 42,
    steps: int = 181,
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
) -> dict[str, float]:
    """Zero-leakage K-fold OOF validation Micro-F1 under CaTree's global_micro_f1 threshold grid."""
    n = int(val_targets["ec4"].shape[0])
    if n < 2 or folds < 2:
        thrs = calibrate_global_micro_f1_thresholds(
            val_targets, val_scores, steps=steps, min_threshold=min_threshold, max_threshold=max_threshold
        )
        preds = decode_with_calibrated_thresholds(val_scores, thrs, parent_child_maps, top_down=False)
        metrics, _ = compute_catree_micro_metrics(
            val_targets, val_scores, preds, parent_child_maps, metric_prefix="val", thresholds=thrs
        )
        return metrics

    rng = np.random.default_rng(int(seed))
    shuffled = rng.permutation(np.arange(n, dtype=np.int64))
    oof_preds = {lv: np.zeros_like(val_targets[lv], dtype=np.uint8) for lv in LEVELS}
    fold_thrs: dict[str, list[float]] = {lv: [] for lv in LEVELS}

    for eval_idx in np.array_split(shuffled, min(int(folds), n)):
        cal_mask = np.ones(n, dtype=bool)
        cal_mask[eval_idx] = False
        cal_t = {lv: val_targets[lv][cal_mask] for lv in LEVELS}
        cal_s = {lv: val_scores[lv][cal_mask] for lv in LEVELS}
        thrs = calibrate_global_micro_f1_thresholds(
            cal_t, cal_s, steps=steps, min_threshold=min_threshold, max_threshold=max_threshold
        )
        for lv in LEVELS:
            fold_thrs[lv].append(thrs[lv])
            oof_preds[lv][eval_idx] = (val_scores[lv][eval_idx] >= thrs[lv]).astype(np.uint8)

    mean_thrs = {lv: float(np.mean(fold_thrs[lv])) for lv in LEVELS}
    metrics, _ = compute_catree_micro_metrics(
        val_targets, val_scores, oof_preds, parent_child_maps, metric_prefix="val", thresholds=mean_thrs
    )
    return metrics


def prepare_all_features(
    config: dict[str, Any],
    *,
    device_override: str | None = None,
    distributed_override: bool | None = None,
) -> dict[str, Any]:
    """Pre-extract and cache features for all splits/datasets in config without training."""
    validate_storage_paths(config)
    ensure_output_dirs(config)
    train_cfg = config.get("train") or {}
    ddp_enabled, rank, local_rank, world_size = _init_distributed(train_cfg, distributed_override)
    try:
        device = _resolve_device(train_cfg, device_override, ddp_enabled, local_rank)
        bundle = load_matched_datasets(config, include_external=True, verify_catree_artifacts=True)
        splits = bundle["splits"]

        all_seqs: list[str] = []
        all_paths: list[str] = []
        for sp_name, sp in splits.items():
            all_seqs.extend(sp.sequences)
            all_paths.extend(sp.graph_paths)

        _, seq_dim, struct_dim = load_concat_modalities(
            sequences=all_seqs,
            graph_paths=all_paths,
            config=config,
            device=device,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
        )
        summary = {
            "status": "prepared",
            "seq_encoder": (config.get("features") or {}).get("seq_encoder", "esm3"),
            "seq_dim": seq_dim,
            "struct_dim": struct_dim,
            "cache_dir": config["storage"]["cache_dir"],
            "audit": bundle["audit"],
        }
        if rank == 0:
            logging.info("[CLEAN-Contact] Feature preparation complete: %s", json.dumps(summary["audit"]["split_counts"]))
        return summary
    finally:
        _cleanup_distributed(ddp_enabled)


def run_train(
    config: dict[str, Any],
    *,
    dry_run: bool = False,
    prepare_only: bool = False,
    epochs_override: int | None = None,
    device_override: str | None = None,
    distributed_override: bool | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Train CLEAN-Contact under CaTree's exact 3-seed split & validation protocol."""
    validate_storage_paths(config)
    train_cfg = dict(config.get("train") or {})
    model_cfg = dict(config.get("model") or {})
    features_cfg = dict(config.get("features") or {})
    metrics_cfg = dict(config.get("metrics") or {})
    storage_cfg = dict(config.get("storage") or {})

    seed = int(train_cfg.get("seed", 42))
    seq_encoder = str(features_cfg.get("seq_encoder", "esm3")).strip().lower()
    seq_dim = int(features_cfg.get("esm3_dim", 1536)) if seq_encoder == "esm3" else 1280
    struct_dim = 2048

    if dry_run:
        bundle = load_matched_datasets(config, include_external=True, verify_catree_artifacts=True)
        model = build_clean_contact_model(model_cfg, seq_dim=seq_dim, struct_dim=struct_dim)
        num_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        result = {
            "status": "dry_run",
            "seed": seed,
            "seq_encoder": seq_encoder,
            "seq_dim": seq_dim,
            "struct_dim": struct_dim,
            "fusion_mode": str(model_cfg.get("fusion_mode", "addition")),
            "feature_norm": str(model_cfg.get("feature_norm", "none")),
            "hidden_dim": int(model_cfg.get("hidden_dim", 512)),
            "out_dim": int(model_cfg.get("out_dim", 256)),
            "num_parameters": num_params,
            "trainable_parameters": trainable_params,
            "epochs": int(epochs_override or train_cfg.get("epochs", 100)),
            "triplet_steps_per_epoch": int(train_cfg.get("triplet_steps_per_epoch", 70)),
            "total_triplet_steps": int(epochs_override or train_cfg.get("epochs", 100)) * int(train_cfg.get("triplet_steps_per_epoch", 70)),
            "adaptive_rate_steps": int(train_cfg.get("adaptive_rate_steps", 100)),
            "early_stopping_patience": int(train_cfg.get("early_stopping_patience", 20)),
            "monitor_metric": str(train_cfg.get("monitor_metric", "val_ec4_f1_micro")),
            "selection_decoder": str(train_cfg.get("selection_decoder", "max_separation")),
            "exclude_multiec_false_negatives": bool(train_cfg.get("exclude_multiec_false_negatives", True)),
            "storage": {
                "cache_dir": storage_cfg.get("cache_dir"),
                "pretrained_dir": storage_cfg.get("pretrained_dir"),
                "checkpoint_dir": storage_cfg.get("checkpoint_dir"),
                "metrics_dir": storage_cfg.get("metrics_dir"),
                "predictions_dir": storage_cfg.get("predictions_dir"),
            },
            "audit": bundle["audit"],
        }
        logging.info("[CLEAN-Contact] DRY RUN PASSED:\n%s", json.dumps(result, indent=2, ensure_ascii=False))
        return result

    if prepare_only:
        return prepare_all_features(
            config,
            device_override=device_override,
            distributed_override=distributed_override,
        )

    ensure_output_dirs(config)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ddp_enabled, rank, local_rank, world_size = _init_distributed(train_cfg, distributed_override)
    try:
        device = _resolve_device(train_cfg, device_override, ddp_enabled, local_rank)
        _seed_everything(seed)

        bundle = load_matched_datasets(config, include_external=True, verify_catree_artifacts=True)
        label_maps = bundle["label_maps"]
        parent_child_maps = bundle["parent_child_maps"]
        splits = bundle["splits"]
        audit = bundle["audit"]

        ec4_map = label_maps["ec4"]
        ec_order = [ec for ec, _ in sorted(ec4_map.items(), key=lambda kv: kv[1])]
        n_ec4 = len(ec_order)

        # Extract or load cached features for train & val (external datasets cached too if desired)
        train_sp = splits["train"]
        val_sp = splits["val"]
        x_train_raw, seq_dim, struct_dim = load_concat_modalities(
            sequences=train_sp.sequences,
            graph_paths=train_sp.graph_paths,
            config=config,
            device=device,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
        )
        x_val_raw, _, _ = load_concat_modalities(
            sequences=val_sp.sequences,
            graph_paths=val_sp.graph_paths,
            config=config,
            device=device,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
        )

        # Build EC4 training membership lists strictly from train split
        tr_ec4 = train_sp.targets["ec4"]  # [N_train, n_ec4] uint8
        ec_members_raw: list[list[int]] = []
        singleton_seq_set: set[int] = set()
        for c in range(n_ec4):
            rows = np.flatnonzero(tr_ec4[:, c] > 0).tolist()
            if not rows:
                raise RuntimeError(f"EC4 class {ec_order[c]} has 0 training samples!")
            ec_members_raw.append(rows)
            if len(rows) == 1:
                singleton_seq_set.add(rows[0])
        singleton_indices = sorted(singleton_seq_set)

        # Optional singleton dual-modality augmentation (faithful to upstream CLEAN-Contact; 0 on Seed41/42/43)
        n_mutants = int(train_cfg.get("singleton_mutants", 10))
        if rank == 0:
            mut_seq, mut_struct, mut_owners = build_singleton_mutants(
                singleton_indices,
                sequences=train_sp.sequences,
                graph_paths=train_sp.graph_paths,
                seq_encoder=seq_encoder,
                cache_dir=Path(storage_cfg["cache_dir"]),
                esm2_model_dir=Path(features_cfg["esm2_model_dir"]),
                resnet_weights_path=Path(features_cfg["resnet50_weights_path"]),
                torch_home_dir=Path(features_cfg["torch_home_dir"]),
                device=device,
                contact_cutoff_angstrom=float(features_cfg.get("contact_cutoff_angstrom", 8.0)),
                max_native_len=int(features_cfg.get("max_native_len", 2048)),
                esm2_max_length=int(features_cfg.get("esm2_max_length", 2048)),
                imagenet_norm=bool(features_cfg.get("contact_imagenet_norm", False)),
                n_mutants=n_mutants,
                seed=seed,
            )
        _barrier(ddp_enabled, local_rank)
        if rank != 0:
            mut_seq, mut_struct, mut_owners = build_singleton_mutants(
                singleton_indices,
                sequences=train_sp.sequences,
                graph_paths=train_sp.graph_paths,
                seq_encoder=seq_encoder,
                cache_dir=Path(storage_cfg["cache_dir"]),
                esm2_model_dir=Path(features_cfg["esm2_model_dir"]),
                resnet_weights_path=Path(features_cfg["resnet50_weights_path"]),
                torch_home_dir=Path(features_cfg["torch_home_dir"]),
                device=device,
                contact_cutoff_angstrom=float(features_cfg.get("contact_cutoff_angstrom", 8.0)),
                max_native_len=int(features_cfg.get("max_native_len", 2048)),
                esm2_max_length=int(features_cfg.get("esm2_max_length", 2048)),
                imagenet_norm=bool(features_cfg.get("contact_imagenet_norm", False)),
                n_mutants=n_mutants,
                seed=seed,
            )

        # Fit FeatureStandardizer strictly on original training split (zero leakage!)
        feature_norm_mode = str(model_cfg.get("feature_norm", "none")).strip().lower()
        standardizer = FeatureStandardizer(
            mode=feature_norm_mode,
            seq_dim=seq_dim,
            struct_dim=struct_dim,
        ).fit(x_train_raw)

        x_train_std = standardizer.transform(x_train_raw)
        x_val_std = standardizer.transform(x_val_raw)

        base_n = x_train_std.shape[0]
        if mut_owners:
            mut_raw = np.concatenate([mut_seq, mut_struct], axis=1).astype(np.float32)
            mut_std = standardizer.transform(mut_raw)
            x_all_np = np.concatenate([x_train_std, mut_std], axis=0)
            # Extend multi-EC membership matrix to mutants (inheriting owner's labels)
            mut_ec4 = tr_ec4[np.asarray(mut_owners, dtype=np.int64)]
            all_ec4_membership = np.concatenate([tr_ec4, mut_ec4], axis=0)
            owner_to_mut: dict[int, list[int]] = {}
            for offset, owner in enumerate(mut_owners):
                owner_to_mut.setdefault(owner, []).append(base_n + offset)
            for c in range(n_ec4):
                if len(ec_members_raw[c]) == 1 and ec_members_raw[c][0] in owner_to_mut:
                    ec_members_raw[c] = ec_members_raw[c] + owner_to_mut[ec_members_raw[c][0]]
        else:
            x_all_np = x_train_std
            all_ec4_membership = tr_ec4

        # Move compact feature matrices to GPU VRAM for blazing-fast contrastive training
        x_all_gpu = torch.from_numpy(x_all_np).to(device=device, dtype=torch.float32)
        x_val_gpu = torch.from_numpy(x_val_std).to(device=device, dtype=torch.float32)
        ec_member_tensors = [torch.tensor(m, dtype=torch.long, device=device) for m in ec_members_raw]
        member_counts = torch.tensor([len(m) for m in ec_members_raw], dtype=torch.long, device=device)
        member_offsets = torch.zeros(n_ec4, dtype=torch.long, device=device)
        if n_ec4 > 1:
            member_offsets[1:] = torch.cumsum(member_counts[:-1], dim=0)
        member_flat = torch.cat(ec_member_tensors, dim=0)

        exclude_fn = bool(train_cfg.get("exclude_multiec_false_negatives", True))
        protein_has_ec = (
            torch.from_numpy(all_ec4_membership > 0).to(device=device, dtype=torch.bool)
            if exclude_fn
            else None
        )

        # Build model (exact LayerNormNet1 addition fusion by default)
        _seed_everything(seed)
        base_model = build_clean_contact_model(model_cfg, seq_dim=seq_dim, struct_dim=struct_dim).to(device)
        out_dim = int(model_cfg.get("out_dim", 256))
        model: nn.Module = DDP(base_model, device_ids=[local_rank]) if ddp_enabled else base_model

        epochs = int(epochs_override or train_cfg.get("epochs", 100))
        triplet_steps_per_epoch = int(train_cfg.get("triplet_steps_per_epoch", 70))
        adaptive_rate_steps = int(train_cfg.get("adaptive_rate_steps", 100))
        reset_optimizer_on_refresh = bool(train_cfg.get("reset_optimizer_on_refresh", True))
        hard_neg_k = int(train_cfg.get("hard_neg_k", 30))
        triplets_per_ec = int(train_cfg.get("triplets_per_ec", 4))
        margin = float(train_cfg.get("triplet_margin", 1.0))
        grad_clip = float(train_cfg.get("gradient_clip_norm", 1.0))
        patience = int(train_cfg.get("early_stopping_patience", 20))
        monitor_metric = str(train_cfg.get("monitor_metric", "val_ec4_f1_micro"))
        selection_decoder = str(train_cfg.get("selection_decoder", "max_separation")).strip().lower()
        top_k_maxsep = int(metrics_cfg.get("maxsep_top_k", 10))
        val_cv_folds = int(metrics_cfg.get("core_threshold_cv_folds", 3))
        thr_steps = int(metrics_cfg.get("threshold_steps", 181))
        thr_min = float(metrics_cfg.get("threshold_min", 0.05))
        thr_max = float(metrics_cfg.get("threshold_max", 0.95))
        thr_seed = int(metrics_cfg.get("threshold_calibration_seed", seed))

        criterion = nn.TripletMarginLoss(margin=margin, p=2.0, reduction="mean")
        optimizer = _make_optimizer(model, train_cfg)

        checkpoint_dir = Path(storage_cfg["checkpoint_dir"])
        metrics_dir = Path(storage_cfg["metrics_dir"])
        manifest_dir = Path(storage_cfg["manifest_dir"])
        repro_dir = Path(storage_cfg["reproducibility_dir"])
        best_path = checkpoint_dir / "best.pt"
        last_path = checkpoint_dir / "last.pt"
        history_path = metrics_dir / "history.jsonl"

        start_epoch = 1
        global_triplet_step = 0
        best_monitor = -1.0
        best_epoch = 0
        no_improve_epochs = 0

        if resume and last_path.is_file():
            ckpt = torch.load(last_path, map_location=device, weights_only=False)
            base_model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = int(ckpt["epoch"]) + 1
            global_triplet_step = int(ckpt.get("global_triplet_step", (start_epoch - 1) * triplet_steps_per_epoch))
            best_monitor = float(ckpt.get("best_monitor_value", -1.0))
            best_epoch = int(ckpt.get("best_epoch", 0))
            no_improve_epochs = int(ckpt.get("no_improve_epochs", 0))
            if rank == 0:
                logging.info(
                    "[CLEAN-Contact] Resumed from %s at epoch=%d (best_%s=%.4f@%d)",
                    last_path,
                    start_epoch,
                    monitor_metric,
                    best_monitor,
                    best_epoch,
                )
        elif rank == 0:
            # Write resolved config and reproducibility manifests on fresh start
            (repro_dir / "config_resolved.yaml").write_text(
                yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
            )
            _atomic_write_json(audit, manifest_dir / "data_fairness_audit.json")
            _atomic_write_json(label_maps, manifest_dir / "ec_label_maps.json")
            _atomic_write_json(parent_child_maps, manifest_dir / "parent_child_maps.json")
            if history_path.exists():
                history_path.unlink()

        # Initialize hard negatives
        if global_triplet_step == 0:
            raw_centers = compute_initial_raw_centers(
                x_all_gpu,
                ec_member_tensors,
                seq_dim=seq_dim,
                normalize_modalities=bool(model_cfg.get("init_normalize_modalities", True)),
            )
            hard_neg_idx, hard_neg_probs = compute_hard_negatives(raw_centers, top_k=hard_neg_k)
            del raw_centers
        else:
            proj_tr = project_features(base_model, x_all_gpu, out_dim=out_dim)
            centers = compute_ec_centers(proj_tr, ec_member_tensors)
            hard_neg_idx, hard_neg_probs = compute_hard_negatives(centers, top_k=hard_neg_k)

        # Distinct per-rank RNG stream for triplet sampling while keeping model init identical across ranks
        torch.manual_seed(seed * 1009 + rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed * 1009 + rank)

        local_ecs = torch.arange(rank, n_ec4, world_size, device=device, dtype=torch.long)
        local_ecs_rep = local_ecs.repeat(triplets_per_ec)

        t_start = time.time()
        if rank == 0:
            logging.info(
                "[CLEAN-Contact] Start training | variant=%s seed=%d world_size=%d "
                "seq_encoder=%s(%d-d) struct=ResNet50(%d-d) feature_norm=%s fusion=%s "
                "epochs=%d x %d triplet_steps (total=%d) adaptive_rate=%d patience=%d "
                "n_ec4=%d singletons=%d exclude_multiec_fn=%s",
                config.get("run", {}).get("name", "clean_contact"),
                seed,
                world_size,
                seq_encoder,
                seq_dim,
                struct_dim,
                feature_norm_mode,
                model_cfg.get("fusion_mode", "addition"),
                epochs,
                triplet_steps_per_epoch,
                epochs * triplet_steps_per_epoch,
                adaptive_rate_steps,
                patience,
                n_ec4,
                len(singleton_indices),
                exclude_fn,
            )

        for epoch in range(start_epoch, epochs + 1):
            epoch_loss_sum = 0.0
            for _ in range(triplet_steps_per_epoch):
                if global_triplet_step > 0 and global_triplet_step % adaptive_rate_steps == 0:
                    if reset_optimizer_on_refresh:
                        optimizer = _make_optimizer(model, train_cfg)
                    proj_tr = project_features(base_model, x_all_gpu, out_dim=out_dim)
                    centers = compute_ec_centers(proj_tr, ec_member_tensors)
                    hard_neg_idx, hard_neg_probs = compute_hard_negatives(centers, top_k=hard_neg_k)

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
                xa = x_all_gpu[anc_idx]
                xp = x_all_gpu[pos_idx]
                xn = x_all_gpu[neg_idx]

                optimizer.zero_grad(set_to_none=True)
                cat = torch.cat([xa, xp, xn], dim=0)
                out = model(cat)
                bsz = xa.shape[0]
                ea, ep_vec, en = out[:bsz], out[bsz : 2 * bsz], out[2 * bsz :]
                loss = criterion(ea, ep_vec, en)
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

                epoch_loss_sum += float(loss.item())
                global_triplet_step += 1

            train_loss = epoch_loss_sum / max(1, triplet_steps_per_epoch)

            stop_flag = torch.zeros(1, dtype=torch.int64, device=device)
            if rank == 0:
                proj_tr = project_features(base_model, x_all_gpu, out_dim=out_dim)
                centers = compute_ec_centers(proj_tr, ec_member_tensors)
                proj_val = project_features(base_model, x_val_gpu, out_dim=out_dim)
                val_dists = compute_distances_np(proj_val, centers)

                val_preds_ms, val_scores = decode_clean_max_separation(
                    val_dists, ec_order, ec4_map, label_maps, top_k=top_k_maxsep
                )
                val_metrics_ms, _ = compute_catree_micro_metrics(
                    val_sp.targets,
                    val_scores,
                    val_preds_ms,
                    parent_child_maps,
                    metric_prefix="val",
                )
                val_metrics_cal = _cross_fitted_val_calibrated_f1(
                    val_sp.targets,
                    val_scores,
                    parent_child_maps,
                    folds=val_cv_folds,
                    seed=thr_seed,
                    steps=thr_steps,
                    min_threshold=thr_min,
                    max_threshold=thr_max,
                )

                active_val_metrics = (
                    val_metrics_cal if selection_decoder in {"calibrated", "global_micro_f1"} else val_metrics_ms
                )
                mon_val = float(active_val_metrics.get(monitor_metric, active_val_metrics["val_ec4_f1_micro"]))
                improved = mon_val > best_monitor
                if improved:
                    best_monitor = mon_val
                    best_epoch = epoch
                    no_improve_epochs = 0
                else:
                    no_improve_epochs += 1

                ckpt_payload = {
                    "epoch": epoch,
                    "global_triplet_step": global_triplet_step,
                    "model_state_dict": base_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "standardizer_state_dict": standardizer.state_dict(),
                    "ec_order": ec_order,
                    "ec_centers": centers.detach().cpu(),
                    "label_maps": label_maps,
                    "parent_child_maps": parent_child_maps,
                    "config": config,
                    "data_audit": audit,
                    "seq_encoder": seq_encoder,
                    "seq_dim": seq_dim,
                    "struct_dim": struct_dim,
                    "hidden_dim": int(model_cfg.get("hidden_dim", 512)),
                    "out_dim": out_dim,
                    "best_monitor_metric": monitor_metric,
                    "best_monitor_value": best_monitor,
                    "best_epoch": best_epoch,
                    "no_improve_epochs": no_improve_epochs,
                    "val_metrics_max_separation": val_metrics_ms,
                    "val_metrics_calibrated_oof": val_metrics_cal,
                }
                _atomic_torch_save(ckpt_payload, last_path)
                if improved:
                    _atomic_torch_save(ckpt_payload, best_path)

                history_row = {
                    "epoch": epoch,
                    "global_triplet_step": global_triplet_step,
                    "train_loss": train_loss,
                    "monitor_metric": monitor_metric,
                    "monitor_value": mon_val,
                    "best_monitor_value": best_monitor,
                    "best_epoch": best_epoch,
                    "val_ec1_f1_micro": val_metrics_ms["val_ec1_f1_micro"],
                    "val_ec2_f1_micro": val_metrics_ms["val_ec2_f1_micro"],
                    "val_ec3_f1_micro": val_metrics_ms["val_ec3_f1_micro"],
                    "val_ec4_f1_micro": val_metrics_ms["val_ec4_f1_micro"],
                    "val_mean_f1_micro": val_metrics_ms["val_mean_f1_micro"],
                    "val_overall_f1_micro": val_metrics_ms["val_overall_f1_micro"],
                    "val_ec4_f1_micro_calibrated_oof": val_metrics_cal["val_ec4_f1_micro"],
                    "val_hierarchy_consistency": val_metrics_ms["val_hierarchy_consistency"],
                    "elapsed_seconds": round(time.time() - t_start, 2),
                }
                with history_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(history_row, ensure_ascii=False) + "\n")

                logging.info(
                    "Epoch %03d/%03d (step %04d) | loss=%.5f | "
                    "val_maxsep EC1=%.4f EC2=%.4f EC3=%.4f EC4=%.4f (P=%.4f R=%.4f) | "
                    "val_cal_oof EC4=%.4f | best=%.4f@%03d | patience=%d/%d (%.1fs)",
                    epoch,
                    epochs,
                    global_triplet_step,
                    train_loss,
                    val_metrics_ms["val_ec1_f1_micro"],
                    val_metrics_ms["val_ec2_f1_micro"],
                    val_metrics_ms["val_ec3_f1_micro"],
                    val_metrics_ms["val_ec4_f1_micro"],
                    val_metrics_ms["val_ec4_precision_micro"],
                    val_metrics_ms["val_ec4_recall_micro"],
                    val_metrics_cal["val_ec4_f1_micro"],
                    best_monitor,
                    best_epoch,
                    no_improve_epochs,
                    patience,
                    time.time() - t_start,
                )

                if patience > 0 and no_improve_epochs >= patience:
                    logging.info(
                        "[CLEAN-Contact] Early stopping triggered at epoch %d (best %s=%.4f at epoch %d).",
                        epoch,
                        monitor_metric,
                        best_monitor,
                        best_epoch,
                    )
                    stop_flag.fill_(1)

            if ddp_enabled and dist.is_initialized():
                dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                break

        _barrier(ddp_enabled, local_rank)
        summary = {
            "status": "completed",
            "seed": seed,
            "seq_encoder": seq_encoder,
            "best_epoch": best_epoch,
            "best_monitor_metric": monitor_metric,
            "best_monitor_value": best_monitor,
            "best_checkpoint": str(best_path),
            "last_checkpoint": str(last_path),
            "training_seconds": round(time.time() - t_start, 2),
        }
        if rank == 0:
            _atomic_write_json(summary, metrics_dir / "train_summary.json")
            logging.info("[CLEAN-Contact] Training finished: %s", json.dumps(summary, ensure_ascii=False))
        return summary
    finally:
        _cleanup_distributed(ddp_enabled)
