# CLEAN-Contact Fair Baseline Reproduction for CaTree (JCIM Standard)

Faithful, zero-leakage, publication-grade reproduction of **CLEAN-Contact** (Yang et al., *Communications Biology* 2024; `PNNL-CompBio/CLEAN-Contact`) tailored for **strictly fair comparison against CaTree** under *Journal of Chemical Information and Modeling (JCIM)* benchmarking standards.

---

## 1. JCIM Fairness Protocol & Modifications vs. Upstream CLEAN-Contact

Every modification relative to upstream `PNNL-CompBio/CLEAN-Contact` is explicitly documented and scientifically motivated to eliminate confounding variables (neither unfairly handicapping CLEAN-Contact nor leaking evaluation information):

| Dimension | CaTree Protocol | CLEAN-Contact Fair Reproduction | Fairness Justification |
|---|---|---|---|
| **3-Seed Splits & Benchmarks** | `Seed41/42/43.csv` (`22,400 train / 2,800 val / 2,800 test`; `EC1=7, EC2=62, EC3=179, EC4=974`) + `ext2025.csv` (`143`) + `ext2026.csv` (`295`); 3-seed `mean ± std` | Exact same 5 CSVs loaded via `catree.dataloader.label_repair.read_csv_rows`, exact same `Split` column & dynamic `label_maps`, matching RNG seeds (`41/42/43`), hard assertions enforcing zero train/val/test/external overlap and SHA-256 split parity with CaTree | Identical supervision, homology isolation, and evaluation samples |
| **3D Structure Input** | Uncompleted residue graphs from `data/graphs` (`100%` coverage, no structure completion) | Binary symmetric 3D contact maps (`d < 8.0 Å`, diagonal=1.0) constructed directly from the **exact same `.pt` graphs** (`edge_index`, `edge_attr[:, 0]`), encoded by frozen ResNet-50 (`IMAGENET1K_V2`, 2048-d) via exact-length bucketing (`max_native_len=2048`, zero padding distortion & zero downsampling up to 1,998 aa) | Exact same experimental/AlphaFold structures; avoids cropping/padding degradation |
| **Pretrained Sequence Backbone (Dual-Track!)** | Frozen **ESM-3** (`esm3_sm_open_v1`, 1536-d in `graph.x`) | **Track A (`esm3`, Primary JCIM Fair Baseline)**: Frozen **ESM-3** residue-mean (`1536-d`) directly from CaTree's exact `graph.x`, plus **train-only per-channel z-score standardization** (`FeatureStandardizer`, fitted strictly on `train` split).<br>**Track B (`esm2`, Canonical Published Backbone)**: Frozen **ESM-2 650M** (`1280-d`, full-length RoPE `max_length=2048` instead of legacy 1022-aa truncation!). | Track A eliminates PLM backbone confounding so architectural differences are isolated; Track B preserves the exact published CLEAN-Contact encoder while removing artificial 1022-aa truncation on long enzymes (~6% of dataset) |
| **ESM-3 Outlier Scale Balancing** | Pre-Norm `LayerNorm` on `input_proj` & `global_esm_proj` | Raw ESM-3 has transformer outlier channels (`ch 1361 ≈ -7231`, `ch 1489 ≈ -3192`, `L2 norm ≈ 7,000`) vs ResNet-50 (`std ≈ 0.02`, `L2 norm ≈ 10`). For `esm3`, train-only `FeatureStandardizer(mode="train_zscore")` scales every channel to `0 ± 1` (saved in `best.pt`), ensuring both modalities contribute equally to `fc1_1(struct) + fc1_2(seq)` and initial centroid mining with zero val/test leakage. For `esm2`, `feature_norm=none` preserves verbatim upstream behavior. | Prevents raw ESM-3 outliers from drowning out the 3D contact-map branch in `LayerNormNet1` |
| **Contrastive Architecture & Multi-EC Handling** | Multi-label ASL + hierarchical conditioning across 2,250+ multi-EC enzymes | Exact upstream **`LayerNormNet1`** addition fusion (`fc1_1(2048→512) + fc1_2(seq_dim→512) → LN → Drop(0.1) → ReLU → fc2(512→512) → LN → Drop(0.1) → ReLU → fc3(512→256)`), `TripletMarginLoss(margin=1.0)`, top-30 hard-negative mining, periodic Adam reset + hard-negative refresh (`adaptive_rate_steps=100`), plus **multi-EC false-negative exclusion** (`protein_has_ec` GPU mask prevents sampling a negative protein that also carries the anchor EC4). Singleton dual-modality augmentation is preserved automatically if any custom dataset has singletons. | Faithful to CLEAN-Contact's core contrastive design while fixing false-negative contradiction on multi-functional enzymes |
| **Training Budget & Model Selection** | `epochs=100`, `monitor_metric=val_ec4_f1_micro` (`max`), `early_stopping_patience=20`, `gradient_clip_norm=1.0`, validation-only selection | Aligned to `epochs=100` outer epochs × `70` triplet iterations (`= 7,000` upstream CLEAN-Contact triplet epochs, ensuring full convergence without starvation), `monitor_metric=val_ec4_f1_micro` (`max`), `early_stopping_patience=20` outer epochs (`1,400` triplet steps = 14 refresh cycles), `gradient_clip_norm=1.0`, `ec_centers` computed **strictly from `train` split only**. | Fair convergence budget + identical validation-only early stopping & checkpoint selection |
| **Evaluation & Dual Decoding** | Validation-calibrated `global_micro_f1` (`grid 0.05..0.95, 181 steps`); primary metrics: Micro P / Micro R / Micro F1 on EC1–EC4, MEAN, OVERALL, HIERARCHY (`catree.training.metrics`) | Directly calls `catree.training.metrics` and `catree.training.evaluate` on identical eligible sample sets (`test: 2800`, `ext2025: 143/143/141/87`, `ext2026: 295/295/273/88`). Reports **BOTH**: (1) **Native CLEAN-Contact `max_separation`** (+ ancestor union → 0% hierarchy violation) in `metrics/evaluation_*.json`, AND (2) **CaTree-matched validation-calibrated `global_micro_f1`** in `metrics_calibrated/evaluation_*.json` (+ `top_down`, AUPRC, AUROC, Fmax, Single-Label Acc/Macro-F1, and per-protein `.npz` predictions for paired statistical testing). | Guarantees identical metric definitions and eliminates decoding-rule bias |

---

## 2. Storage Layout (Strict Code vs. Large-File Separation)

- **Code, configs, scripts, and tests** live under `./baseline/clean_contact/`:
  - `configs/base.yaml`, `train_esm3.yaml`, `train_esm3_seed{41,42,43}.yaml`, `train_esm2.yaml`, `train_esm2_seed{41,42,43}.yaml`
  - `scripts/{prepare_features,train_clean_contact,train_all_seeds,eval_clean_contact,eval_all_seeds}.sh`
  - `tests/test_clean_contact_fairness.py`
- **All large files** (pretrained weight links, feature caches, checkpoints, `.npz` predictions, metrics, manifests, logs, summaries) live strictly under `data/` (enforced at runtime by `assert_outside_home`):
  - `baselines/clean_contact/pretrained/` (`resnet50-11ad3fa6.pth`, `esm2_t33_650M_UR50D/`)
  - `baselines/clean_contact/cache/` (`esm3_mean_d1536/`, `esm2_650m_max2048/`, `resnet50_contact_c8.0A_raw_max2048/`)
  - `outputs/clean_contact_esm3/seed{41,42,43}/{checkpoints,metrics,metrics_calibrated,predictions,manifests,reproducibility,logs}/`
  - `outputs/clean_contact_esm2/seed{41,42,43}/{checkpoints,metrics,metrics_calibrated,predictions,manifests,reproducibility,logs}/`
  - `outputs/clean_contact_{esm3,esm2}/seed_summary.{json,md}` & `seed_summary_calibrated.{json,md}`

---

## 3. Usage (Run from `.`)

### Dry-Run Verification (No Training, No Feature Extraction)

```bash
bash baseline/clean_contact/scripts/train_all_seeds.sh 0 esm3 --dry-run
bash baseline/clean_contact/scripts/train_all_seeds.sh 0 esm2 --dry-run
```

### Step 1 (Optional): Pre-extract Frozen Feature Caches Across All 3 Seeds + External Sets

```bash
# Representation-matched ESM-3 + ResNet-50 8A Contact Maps
bash baseline/clean_contact/scripts/prepare_features.sh 0,1,2,3 esm3

# Canonical ESM-2 650M (RoPE 2048) + ResNet-50 8A Contact Maps
bash baseline/clean_contact/scripts/prepare_features.sh 0,1,2,3 esm2
```

### Step 2: Training (Single Seed or All 3 Seeds)

```bash
# Train representation-matched CLEAN-Contact (ESM-3) across all 3 seeds
bash baseline/clean_contact/scripts/train_all_seeds.sh 0,1,2,3 esm3

# Train canonical CLEAN-Contact (ESM-2 650M) across all 3 seeds
bash baseline/clean_contact/scripts/train_all_seeds.sh 0,1,2,3 esm2

# Or train a single seed (multi-GPU DDP or single-GPU)
bash baseline/clean_contact/scripts/train_clean_contact.sh 0,1,2,3 esm3 seed41
bash baseline/clean_contact/scripts/train_clean_contact.sh 0 esm2 seed42
```

### Step 3: Evaluation (`test`, `ext2025`, `ext2026`) & 3-Seed Aggregation

```bash
# Evaluate all 3 seeds and generate mean +/- std summaries (both native max-sep & calibrated)
bash baseline/clean_contact/scripts/eval_all_seeds.sh 0 esm3
bash baseline/clean_contact/scripts/eval_all_seeds.sh 0 esm2

# Also 100% compatible with CaTree's own summarize-seeds CLI:
python -m catree.cli summarize-seeds \
  --output-root outputs/baselines/clean_contact_esm3 \
  --seeds seed41 seed42 seed43 \
  --benchmarks test ext2025 ext2026
```
