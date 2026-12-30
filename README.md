# CaTree

**CaTree: Coupling 3D Catalytic Microenvironments with EC Prefix-Tree Propagation for Hierarchical Enzyme Functional Annotation**

Official implementation of **CaTree**, a compact end-to-end 3D geometric residue graph attention and hard-product conditional EC hierarchy framework (**7,178,643** trainable parameters, $\approx 7.18\,\mathrm{M}$), evaluated under MMseqs2 **full-chain homology isolation** (`<30%` sequence identity at `>=80%` bidirectional coverage across `Seed41`, `Seed42`, `Seed43`) and strictly audited post-ESM-3 prospective temporal out-of-distribution benchmarks (`ext2025`, $n=142$; `ext2026`, $n=164$), requiring **no catalytic active-site supervision** and strictly guaranteeing **0.00% hierarchy violations**.

---

## Architecture Overview

CaTree couples three biochemically grounded stages:

1. **Sequence Conservation and Pocket-Structure Encoding** (`catree/dataloader/esm3_extractor.py`, `catree/models/edge_encoder.py`, `catree/models/hierarchical_model.py`):
   - Frozen 1,536-dimensional per-residue embeddings extracted from **`esm3-sm-open-v1`** (1.4B open-weights checkpoint, conditioned strictly on the **1D amino acid sequence track** with 3D structure and function tracks masked).
   - Online per-residue FP32 Pre-Norm `LayerNorm(1536)` to suppress high-magnitude outlier channels without dataset-level statistics, followed by projection to `D = 512` (`Linear -> LayerNorm -> PReLU -> Dropout(0.10)`).
   - Online 4D biophysical residue contact-burial degree encoding (total spatial neighborhood $\le 10.0\,\text{Å}$, close non-local core $<6.0\,\text{Å}$ with $|i-j|>2$, long-range tertiary $|i-j|\ge 12$, and mean inverse distance) injected via a gated residual (`init = 0.1`).
   - 28D $\to$ 64D multiscale 3D geometric edge encoder combining 16D cosine-cutoff Gaussian RBFs (`0–10.0 Å`), inverse distance, peptide-bond flag, and 10D scale-invariant relative sequence separation features.
2. **Catalytic Microenvironment Aggregation** (`catree/models/backbone.py`, `catree/models/pooling.py`):
   - 4-layer, 8-head edge-conditioned Post-LN + ReLU residual `GATv2` backbone (`D = 512`, self-loops disabled, `Dropout = 0.25`) capturing four-hop 3D catalytic microenvironments, regularized with backbone-preserving non-covalent `EdgeDrop (0.10)`, graph-level `DropPath (0 -> 0.10)`, residue feature masking, decoupled weight decay (`0.03`), and EMA (`0.997`).
   - Mean-anchored 8-head attention pooling fused via a low-init learnable residual gate (`0.05`) with a gated global ESM-3 residual bypass and a 256D $L_2$-normalized hierarchical contrastive projection head.
3. **Reaction-to-Substrate EC Tree** (`catree/models/hierarchical_model.py`, `catree/training/losses.py`, `catree/training/metrics.py`):
   - Dual-prototype ($M = 2$) cosine query matching over 1,222 independent 256D EC1–EC4 label embeddings (`7 / 62 / 179 / 974`) with smooth `logsumexp` aggregation (`temperature = 8.0`), supporting multifunctional enzymes.
   - Numerically exact FP32 log-space hard-product conditional probability propagation ($P(c) = \sigma(z_c^{\text{cond}}) \cdot P(p(c))$) supervised by a 6-term multi-objective loss (Standard BCE, single-label EC4 CE, Teacher-Forcing conditional BCE, within-parent sibling margin-ZLPR, hierarchical SupCon, and length-normalized attention entropy regularization) with inverse-power homology-cluster sampling (`-0.25`).
   - Validation-calibrated 2-round joint coordinate threshold optimization (`[0.02, 0.995]`, 196 steps), strict top-down tree gating (`0.00%` hierarchy violations), and threshold-scaled margin-ratio fallback (`margin = 2.0`, floor `max(0.15, 0.55 * tau_l)`).

---

## Repository Structure

```text
CaTree/
├── catree/
│   ├── cli.py                  # Unified CLI: train, evaluate, and end-to-end `predict`
│   ├── inference.py            # Raw FASTA + PDB/mmCIF inference pipeline (single or 3-seed ensemble)
│   ├── dataloader/             # Sequence-only esm3-sm-open-v1 extractor, 10.0 Å Cα graph builder, EC tree maps
│   ├── models/                 # Modules 1–3: edge_encoder, backbone, pooling, hierarchical_model
│   └── training/               # Multi-objective losses, zero-violation top-down decoding, train & eval loops
├── examples/                   # Minimal runnable raw-input prediction example (FASTA + PDB + offline demo script)
├── configs/
│   ├── catree.yaml             # Finalized CaTree (7.18M) config with seed41 / seed42 / seed43 profiles
│   ├── ablations/              # 7 controlled single-factor retrained ablations (a01..a07, Table 4)
│   └── eval/                   # Primary + 4 decoding-protocol ablations (Table 4)
├── baseline/                   # Fair 4-baseline reproduction suite (CLEAN, CLEAN-Contact, GraphEC, DeepECtransformer)
├── scripts/                    # Graph builder, training/eval launchers, 5-pillar interpretability & ROC scripts
├── tests/                      # Unit tests covering `catree predict` CLI, architecture, tree coupling, and splits
└── data/                       # Expected CSV manifests & 3D contact graph layout (see data/README.md)
```

---

## 3-Seed Benchmark Results (`Seed41 / 42 / 43`, Mean ± SD, `ddof = 1`)

Evaluated under full-chain homology isolation (`<30%` identity at `>=80%` bidirectional coverage on `Test`, $n = 2{,}800$) and strictly audited post-ESM-3 temporal external cohorts (`ext2025`, $n = 142$, EC4 $n = 75$; `ext2026`, $n = 164$, EC4 $n = 31$; `<50%` unidirectional local Train identity, 0 internal 100% subsequence duplicates, 100% AlphaFoldDB):

| Model / Track | Test EC4 F1 (%) | Test Mean F1 (%) | HVR (Test / 25 / 26) | ext2025 EC4 F1 (%) | ext2025 Mean F1 (%) | ext2026 EC4 F1 (%) | ext2026 Mean F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DeepECtransformer (Seq, Flat) | 20.02 ± 1.24 | 34.62 ± 0.70 | 24.55 / 38.99 / 42.59% | 7.09 ± 2.43 | 18.29 ± 0.72 | 3.18 ± 2.75 | 10.37 ± 1.15 |
| DeepECtransformer (Seq, TD) | 17.80 ± 1.05 | 33.66 ± 0.93 | 0.00 / 0.00 / 0.00% | 4.54 ± 0.93 | 17.05 ± 1.85 | 0.00 ± 0.00 | 9.29 ± 0.82 |
| CLEAN-Contact (ESM-3) | 58.33 ± 0.60 | 72.50 ± 0.21 | 0.00 / 0.00 / 0.00% | 45.16 ± 4.19 | 51.05 ± 2.29 | 51.27 ± 7.68 | 37.25 ± 3.63 |
| CLEAN (ESM-3) | 61.43 ± 0.46 | 75.40 ± 0.60 | 0.00 / 0.00 / 0.00% | 43.85 ± 3.67 | 52.29 ± 2.45 | 56.00 ± 9.92 | 42.39 ± 3.59 |
| DeepECtransformer (ESM-3, Flat / TD) | 65.74 / 65.08 | 79.53 / 79.33 | 4.74–17.39% / 0.00% | 49.82 / 49.09 | 57.04 / 56.37 | 60.25 / 57.36 | 48.90 / 47.90 |
| GraphEC (ESM-3, Flat / TD) | 69.43 / 68.43 | 81.11 / 80.73 | 4.34–14.30% / 0.00% | 54.30 / 53.22 | 58.16 / 57.72 | 70.10 / 65.64 | 49.79 / 48.10 |
| **CaTree (Primary, Scaled Fallback `r=0.55`)** | **72.84 ± 0.43** | **83.48 ± 0.31** | **0.00 / 0.00 / 0.00%** | **59.04 ± 2.71** | **62.29 ± 0.62** | **72.50 ± 2.61** | **55.42 ± 1.30** |

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# Optional: install EvolutionaryScale ESM-3 SDK for raw FASTA -> esm3-sm-open-v1 embedding extraction
pip install -e ".[esm3]"
```

Pretrained **Seed 41–43 CaTree checkpoints** (`catree_seed41.pt`–`catree_seed43.pt`), **validation-calibrated threshold files** (`thresholds_seed41.json`–`thresholds_seed43.json`), and curated internal/external benchmark CSVs are archived on Zenodo:
`https://doi.org/10.5281/zenodo.23005329`

---

## Quickstart: Out-of-the-Box Inference from Raw FASTA + PDB/mmCIF

### 0. Minimal Offline Verification Demo (No GPU / No ESM-3 Download Needed)
```bash
python examples/run_predict_demo.py
```

### 1. Predict EC1–EC4 for New Proteins from Raw FASTA + PDB/mmCIF
```bash
# Single-seed prediction (auto-extracts sequence-only esm3-sm-open-v1 embeddings & builds 10.0 Å Cα graph)
python -m catree.cli predict \
  --fasta query.fasta \
  --pdb query.cif \
  --checkpoint checkpoints/catree_seed42.pt \
  --thresholds checkpoints/thresholds_seed42.json \
  --device cuda \
  --output-json predictions.json \
  --output-tsv predictions.tsv

# 3-seed ensemble prediction (recommended for highest accuracy and calibration)
python -m catree.cli predict \
  --fasta batch_queries.fasta \
  --pdb-dir structures/ \
  --checkpoint checkpoints/catree_seed41.pt checkpoints/catree_seed42.pt checkpoints/catree_seed43.pt \
  --thresholds checkpoints/thresholds_seed41.json checkpoints/thresholds_seed42.json checkpoints/thresholds_seed43.json \
  --device cuda \
  --output-json predictions_ensemble.json \
  --output-tsv predictions_ensemble.tsv
```

> **Offline HPC usage:** Pass `--esm3-weights /path/to/esm3_sm_open_v1.pth` to load local weights with zero internet access (only the 1D sequence tokenizer is initialized; structure and function tracks remain strictly masked). Precomputed 1,536D residue tensors can also be supplied via `--embeddings-pt`.

---

## Reproducing Benchmarks, Ablations, and Interpretability

### 1. Train CaTree (Single Seed or All 3 Seeds)
```bash
# Single seed (seed41 / seed42 / seed43)
python -m catree.cli train --config configs/catree.yaml --profile seed42 --device cuda

# All three full-chain homology-isolated seeds
bash scripts/train_catree.sh cuda seed41 seed42 seed43
```

### 2. Evaluate on Test, ext2025, and ext2026 (Including All 5 Decoding Protocols)
```bash
# Primary zero-violation top-down + scaled margin fallback
bash scripts/eval_catree.sh seed42 configs/eval/eval_primary_scaled_fallback.yaml cuda

# Decoding ablations (Table 4 Group 2):
#   configs/eval/eval_std_fallback.yaml
#   configs/eval/eval_no_fallback.yaml
#   configs/eval/eval_indep_threshold.yaml
#   configs/eval/eval_flat_no_topdown.yaml
```

### 3. Controlled Univariate Ablations (Table 4 Group 1)
```bash
bash scripts/run_ablations.sh seed42 cuda
```

### 4. Fair Baseline Reproductions (Table 3)
```bash
python -m baseline.clean.cli train --config baseline/clean/configs/train_esm3.yaml --profile seed42
python -m baseline.clean_contact.cli train --config baseline/clean_contact/configs/train_esm3.yaml --profile seed42
python -m baseline.graphec.cli train --config baseline/graphec/configs/train_esm3.yaml --profile seed42
python -m baseline.deepectransformer.cli train --config baseline/deepectransformer/configs/train_esm3.yaml --profile seed42
python -m baseline.deepectransformer.cli train --config baseline/deepectransformer/configs/train_seq.yaml --profile seed42
```

### 5. Five-Pillar Mechanistic Interpretability & Sibling-Margin ROC Audit (Table 5 & Figure 4)
```bash
python scripts/run_catree_interpretability.py \
  --seeds 41 42 43 \
  --outputs-root outputs/catree \
  --out-dir outputs/catree/interpretability \
  --ig-steps 20

python scripts/extract_sibling_roc.py \
  --config configs/catree.yaml \
  --outputs-root outputs/catree \
  --out-json outputs/catree/interpretability/sibling_roc_3seed.json
```

### 6. Run Unit Tests
```bash
pytest tests/ baseline/tests/ baseline/clean_contact/tests/
```

---

## License

MIT License (see `LICENSE`).
