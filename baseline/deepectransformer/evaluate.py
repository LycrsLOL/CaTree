from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from baseline.clean_contact.config import ensure_output_dirs, validate_storage_paths  # noqa: E402
from baseline.clean_contact.data import load_matched_datasets  # noqa: E402
from baseline.clean_contact.decoding import (  # noqa: E402
    calibrate_global_micro_f1_thresholds,
    decode_with_calibrated_thresholds,
)
from baseline.clean_contact.evaluate import (  # noqa: E402
    _expected_count_for_dataset,
    _output_filename_for_dataset,
    _validate_checkpoint_compatibility,
)
from baseline.clean_contact.metrics import (  # noqa: E402
    compute_extended_jcim_metrics,
    compute_catree_micro_metrics,
    format_evaluation_result,
)
from catree.dataloader.ec_labels import LEVELS  # noqa: E402

from .model import DEFAULT_MAX_SEQ_LEN, build_deepectransformer_model, encode_sequences
from .train import predict_deepectransformer_esm3_probs, predict_deepectransformer_probs


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_evaluate(
    config: dict[str, Any],
    *,
    checkpoint: str | None = None,
    benchmarks: Sequence[str] = ("test", "ext2025", "ext2026"),
    device_override: str | None = None,
    output_dir: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, dict[str, Any]]:
    """Evaluate DeepECtransformer on test, ext2025, ext2026 with val-calibrated flat & top-down decoding."""
    validate_storage_paths(config)
    storage_cfg = config.get("storage") or {}
    train_cfg = config.get("train") or {}
    metrics_cfg = config.get("metrics") or {}
    ckpt_path = Path(checkpoint or (Path(storage_cfg["checkpoint_dir"]) / "best.pt"))

    bundle = load_matched_datasets(config, include_external=True, verify_catree_artifacts=True)
    label_maps = bundle["label_maps"]
    parent_child_maps = bundle["parent_child_maps"]
    splits = bundle["splits"]

    bench_list = [str(b) for b in benchmarks]
    for b in bench_list:
        if b not in splits:
            raise KeyError(f"Unknown benchmark {b!r}. Available: {sorted(splits.keys())}")
        exp_n = _expected_count_for_dataset(b)
        if exp_n is not None and splits[b].num_samples != exp_n:
            raise RuntimeError(f"Benchmark {b!r} size mismatch: expected {exp_n}, found {splits[b].num_samples}")

    if dry_run:
        results = {
            b: {
                "status": "dry_run",
                "model": "DeepECtransformer",
                "dataset": b,
                "checkpoint": str(ckpt_path),
                "checkpoint_exists": ckpt_path.is_file(),
                "num_graphs": splits[b].num_samples,
                "num_classes": {lv: len(label_maps[lv]) for lv in LEVELS},
                "split_path_sha256": splits[b].split_path_sha256,
            }
            for b in bench_list
        }
        logging.info("[DeepECtransformer] EVAL DRY RUN PASSED:\n%s", json.dumps(results, indent=2, ensure_ascii=False))
        return results

    ensure_output_dirs(config)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    dev_str = str(device_override or train_cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev_str.startswith("cuda") and not torch.cuda.is_available():
        dev_str = "cpu"
    device = torch.device(dev_str)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    _validate_checkpoint_compatibility(config, ckpt, label_maps)

    ckpt_cfg = ckpt.get("config") if isinstance(ckpt.get("config"), dict) else config
    model_cfg = ckpt_cfg.get("model") or config.get("model") or {}
    input_mode = str(ckpt.get("input_mode") or model_cfg.get("input_mode") or "seq").strip().lower()
    model_cfg = dict(model_cfg)
    model_cfg["input_mode"] = input_mode
    max_seq_len = int(model_cfg.get("max_seq_len", DEFAULT_MAX_SEQ_LEN))
    label_lengths = [int(x) for x in ckpt.get("label_lengths", [len(label_maps[lv]) for lv in LEVELS])]
    total_classes = int(sum(label_lengths))

    model = build_deepectransformer_model(model_cfg, num_classes=total_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    eval_batch_size = int(train_cfg.get("eval_batch_size", 128))
    num_workers = int(train_cfg.get("num_workers", 2 if input_mode == "esm3" else 0))
    amp_enabled = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    thr_steps = int(metrics_cfg.get("threshold_steps", 196))
    thr_min = float(metrics_cfg.get("threshold_min", 0.02))
    thr_max = float(metrics_cfg.get("threshold_max", 0.995))
    seed = int(train_cfg.get("seed", 42))
    ckpt_sha = _sha256_file(ckpt_path)

    val_sp = splits["val"]
    if input_mode == "esm3":
        val_probs = predict_deepectransformer_esm3_probs(
            model,
            val_sp.graph_paths,
            label_lengths,
            device,
            batch_size=eval_batch_size,
            max_seq_len=max_seq_len,
            num_workers=num_workers,
            amp_enabled=amp_enabled,
        )
    else:
        val_encoded = encode_sequences(val_sp.sequences, max_seq_len=max_seq_len)
        val_probs = predict_deepectransformer_probs(
            model, val_encoded, label_lengths, device, batch_size=eval_batch_size, max_seq_len=max_seq_len, amp_enabled=amp_enabled
        )
    val_thresholds = calibrate_global_micro_f1_thresholds(
        val_sp.targets, val_probs, steps=thr_steps, min_threshold=thr_min, max_threshold=thr_max
    )
    logging.info(
        "[DeepECtransformer] Calibrated validation global_micro_f1 thresholds (n=%d): %s",
        val_sp.num_samples,
        {lv: round(val_thresholds[lv], 4) for lv in LEVELS},
    )

    metrics_dir = Path(output_dir) if output_dir is not None else Path(storage_cfg["metrics_dir"])
    metrics_td_dir = metrics_dir.parent / "metrics_topdown"
    preds_dir = Path(storage_cfg["predictions_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_td_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    for b in bench_list:
        sp = splits[b]
        if b == "val":
            probs = val_probs
        elif input_mode == "esm3":
            probs = predict_deepectransformer_esm3_probs(
                model,
                sp.graph_paths,
                label_lengths,
                device,
                batch_size=eval_batch_size,
                max_seq_len=max_seq_len,
                num_workers=num_workers,
                amp_enabled=amp_enabled,
            )
        else:
            enc = encode_sequences(sp.sequences, max_seq_len=max_seq_len)
            probs = predict_deepectransformer_probs(
                model, enc, label_lengths, device, batch_size=eval_batch_size, max_seq_len=max_seq_len, amp_enabled=amp_enabled
            )
        preds_flat = decode_with_calibrated_thresholds(probs, val_thresholds, parent_child_maps, top_down=False)
        preds_td = decode_with_calibrated_thresholds(probs, val_thresholds, parent_child_maps, top_down=True)

        metric_prefix = b if b != "val" else "val"
        metrics_flat, micro_flat = compute_catree_micro_metrics(
            sp.targets, probs, preds_flat, parent_child_maps, metric_prefix=metric_prefix, thresholds=val_thresholds
        )
        metrics_td, micro_td = compute_catree_micro_metrics(
            sp.targets, probs, preds_td, parent_child_maps, metric_prefix=metric_prefix, thresholds=val_thresholds
        )
        extended_flat = compute_extended_jcim_metrics(sp.targets, probs, preds_flat)
        extended_td = compute_extended_jcim_metrics(sp.targets, probs, preds_td)

        np.savez_compressed(
            preds_dir / f"predictions_{b}.npz",
            identifiers=np.asarray(sp.identifiers, dtype=str),
            graph_paths=np.asarray(sp.graph_paths, dtype=str),
            **{f"prob_{lv}": probs[lv].astype(np.float32) for lv in LEVELS},
            **{f"pred_calibrated_{lv}": preds_flat[lv].astype(np.uint8) for lv in LEVELS},
            **{f"pred_topdown_{lv}": preds_td[lv].astype(np.uint8) for lv in LEVELS},
            **{f"target_{lv}": sp.targets[lv].astype(np.uint8) for lv in LEVELS},
        )

        out_fname = _output_filename_for_dataset(b)
        out_path_flat = metrics_dir / out_fname
        out_path_td = metrics_td_dir / out_fname
        common_base = {
            "status": "completed",
            "model": "DeepECtransformer (ESM-3)" if input_mode == "esm3" else "DeepECtransformer",
            "input_mode": input_mode,
            "seq_encoder": "esm3" if input_mode == "esm3" else "protbert_aa_tokens",
            "dataset": b,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "checkpoint_epoch": int(ckpt.get("epoch", 0)),
            "num_graphs": sp.num_samples,
            "num_classes": {lv: len(label_maps[lv]) for lv in LEVELS},
            "label_coverage": sp.label_coverage,
            "metric_prefix": metric_prefix,
            "split_path_sha256": sp.split_path_sha256,
        }
        payload_flat = {
            **common_base,
            "protocol": {
                "name": f"deepectransformer_calibrated_{b}",
                "evaluation_standard": ["micro_precision", "micro_recall", "micro_f1"],
                "expected_num_graphs": _expected_count_for_dataset(b),
                "threshold_source": "validation" if b != "val" else "evaluation_dataset",
                "threshold_mode": "global_micro_f1",
                "hierarchy_postprocess": "none",
                "model_selection_source": "validation",
                "test_used_for_model_selection": False,
                "seed": seed,
                "validation_split_path_sha256": val_sp.split_path_sha256,
            },
            "micro_summary": micro_flat,
            "metrics": metrics_flat,
            "extended_jcim_metrics": extended_flat,
            "decoding_comparison": {
                "val_calibrated_global_micro_f1": micro_flat,
                "val_calibrated_top_down": micro_td,
                "val_calibrated_thresholds": val_thresholds,
            },
            "output_path": str(out_path_flat),
        }
        out_path_flat.write_text(json.dumps(payload_flat, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

        payload_td = {
            **common_base,
            "protocol": {
                "name": f"deepectransformer_topdown_{b}",
                "evaluation_standard": ["micro_precision", "micro_recall", "micro_f1"],
                "expected_num_graphs": _expected_count_for_dataset(b),
                "threshold_source": "validation" if b != "val" else "evaluation_dataset",
                "threshold_mode": "global_micro_f1",
                "hierarchy_postprocess": "top_down_threshold",
                "model_selection_source": "validation",
                "test_used_for_model_selection": False,
                "seed": seed,
                "validation_split_path_sha256": val_sp.split_path_sha256,
            },
            "micro_summary": micro_td,
            "metrics": metrics_td,
            "extended_jcim_metrics": extended_td,
            "output_path": str(out_path_td),
        }
        out_path_td.write_text(json.dumps(payload_td, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

        logging.info("[DeepECtransformer | Flat val_calibrated]\n%s", format_evaluation_result(payload_flat))
        logging.info("[DeepECtransformer | Top-Down val_calibrated]\n%s", format_evaluation_result(payload_td))
        results[b] = payload_flat

    return results
