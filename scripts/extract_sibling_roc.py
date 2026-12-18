#!/usr/bin/env python3
"""Extract exact 3-seed empirical ROC curves (FPR, TPR) for intra-parent Sibling Margin
(Delta z_sib) and Marginal Probability P(c4) error detection across Seeds 41, 42, and 43."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from catree.config import load_config
from catree.dataloader.ec_labels import LEVELS
from catree.training.metrics import apply_top_down_threshold_decode
from catree.training.train import _load_label_maps
from run_catree_interpretability import forward_single_detailed, load_catree_model, load_seed_records


def extract_seed(seed: int, config_path: Path, outputs_root: Path, device: torch.device, fpr_grid: np.ndarray) -> dict:
    t0 = time.time()
    seed_tag = f"seed{seed}"
    cfg = load_config(config_path, profile=seed_tag)
    label_maps, parent_child_maps = _load_label_maps(cfg)

    ec3_to_ec4: dict[int, list[int]] = defaultdict(list)
    ec4_to_ec3: dict[int, int] = {}
    for p_i, c_i in parent_child_maps.get("ec3_to_ec4", []):
        ec3_to_ec4[int(p_i)].append(int(c_i))
        ec4_to_ec3[int(c_i)] = int(p_i)

    eval_p = outputs_root / f"full/{seed_tag}/metrics_full/evaluation_test_best.json"
    if not eval_p.exists():
        eval_p = outputs_root / f"full/{seed_tag}/metrics/evaluation_test_best.json"
    eval_payload = json.loads(eval_p.read_text(encoding="utf-8"))
    thrs = {lv: float(eval_payload["metrics"][f"test_{lv}_threshold_mean"]) for lv in LEVELS}

    test_recs = load_seed_records(cfg, seed, label_maps, "test")
    ext_recs = load_seed_records(cfg, seed, label_maps, "ext2025") + load_seed_records(cfg, seed, label_maps, "ext2026")
    model = load_catree_model(
        cfg, outputs_root / f"full/{seed_tag}/checkpoints/best.pt", label_maps, parent_child_maps, device
    )

    def eval_split(recs):
        probs_all = {lv: np.zeros((len(recs), len(label_maps[lv])), dtype=np.float32) for lv in LEVELS}
        cond_all = {lv: np.zeros((len(recs), len(label_maps[lv])), dtype=np.float32) for lv in LEVELS}
        with torch.no_grad():
            for i, rec in enumerate(recs):
                out = forward_single_detailed(
                    model, rec.x.to(device), rec.edge_index.to(device), rec.edge_attr.to(device)
                )
                for lv in LEVELS:
                    probs_all[lv][i] = out["probs"][lv].cpu().numpy()
                    cond_all[lv][i] = out["cond_logits"][lv].cpu().numpy()
        preds = apply_top_down_threshold_decode(
            probs_all,
            thrs,
            parent_child_maps,
            fallback_top1_ec1=False,
            fallback_margin_ratio=2.0,
            fallback_min_prob=0.15,
            fallback_min_prob_ratio=0.55,
        )
        y_corr, s_margin, s_prob, m_corr, m_err, m_oov = [], [], [], [], [], []
        for i, rec in enumerate(recs):
            pred_c4s = np.where(preds["ec4"][i] > 0)[0].tolist()
            top_c4 = (
                int(np.argmax(probs_all["ec4"][i]))
                if not pred_c4s
                else max(pred_c4s, key=lambda c: float(probs_all["ec4"][i, c]))
            )
            parent_c3 = ec4_to_ec3.get(top_c4, -1)
            sibs = [s for s in ec3_to_ec4.get(parent_c3, []) if s != top_c4]
            if not sibs:
                continue
            delta_sib = float(cond_all["ec4"][i, top_c4] - np.max(cond_all["ec4"][i, sibs]))
            p_top = float(probs_all["ec4"][i, top_c4])
            gt4 = set(rec.ec_indices["ec4"])
            if not gt4:
                m_oov.append(delta_sib)
                continue
            ic = 1 if (top_c4 in gt4) else 0
            y_corr.append(ic)
            s_margin.append(delta_sib)
            s_prob.append(p_top)
            (m_corr if ic else m_err).append(delta_sib)

        fpr_m, tpr_m, _ = roc_curve(y_corr, s_margin)
        fpr_p, tpr_p, _ = roc_curve(y_corr, s_prob)

        def interp_roc(fpr, tpr):
            t = np.interp(fpr_grid, fpr, tpr)
            t[0] = 0.0
            t[-1] = 1.0
            return t.tolist()

        def qstats(arr):
            if not arr:
                return {}
            a = np.asarray(arr, dtype=np.float64)
            return {
                "n": int(a.size),
                "mean": float(a.mean()),
                "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
                "q10": float(np.quantile(a, 0.10)),
                "q25": float(np.quantile(a, 0.25)),
                "median": float(np.median(a)),
                "q75": float(np.quantile(a, 0.75)),
                "q90": float(np.quantile(a, 0.90)),
            }

        return {
            "n_eval": len(y_corr),
            "n_correct": len(m_corr),
            "n_error": len(m_err),
            "n_oov": len(m_oov),
            "auroc_margin": float(roc_auc_score(y_corr, s_margin)),
            "auroc_prob": float(roc_auc_score(y_corr, s_prob)),
            "tpr_margin_grid": interp_roc(fpr_m, tpr_m),
            "tpr_prob_grid": interp_roc(fpr_p, tpr_p),
            "margin_correct_stats": qstats(m_corr),
            "margin_error_stats": qstats(m_err),
            "margin_oov_stats": qstats(m_oov),
        }

    test_out = eval_split(test_recs)
    ext_out = eval_split(ext_recs)
    print(
        f"[SEED {seed}] Done in {time.time() - t0:.1f}s | "
        f"Test AUROC={test_out['auroc_margin']:.6f} | Ext AUROC={ext_out['auroc_margin']:.6f}",
        flush=True,
    )
    return {"test": test_out, "ext": ext_out}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 3-seed empirical ROC curves for CaTree sibling margin.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/catree.yaml")
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs/catree"))
    parser.add_argument("--out-json", type=Path, default=Path("outputs/catree/interpretability/sibling_roc_3seed.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    fpr_grid = np.linspace(0.0, 1.0, 201)
    payload = {"device": str(device), "fpr_grid": fpr_grid.tolist(), "seeds": {}}
    for s in args.seeds:
        payload["seeds"][str(s)] = extract_seed(s, args.config, args.outputs_root, device, fpr_grid)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved exact ROC curves -> {args.out_json}")


if __name__ == "__main__":
    main()
