# CaTree

**CaTree: Coupling 3D Catalytic Microenvironments with Conditional EC Hierarchy for Enzyme Functional Annotation**

Official implementation of **CaTree**, a streamlined end-to-end 3D geometric residue graph attention and hard-product conditional EC hierarchy framework (**7,178,643** trainable parameters, $\approx 7.18\,\mathrm{M}$), evaluated under strict $<30\%$ sequence-identity homology isolation (`Seed41`, `Seed42`, `Seed43`) and prospective temporal out-of-distribution benchmarks (`ext2025`, `ext2026`), requiring **no catalytic active-site supervision** and guaranteeing **0.00% hierarchy violation**.

---

## Architecture Overview

CaTree is organized into three tightly coupled stages:

1. **3D Folding & Cleft-Burial Encoding** (`catree/models/edge_encoder.py`, `catree/models/hierarchical_model.py`):
   - Online per-residue FP32 Pre-Norm `LayerNorm(1536)` on frozen ESM-3 residue embeddings to suppress high-magnitude outlier channels without dataset-level statistics, followed by projection to `D = 512` (`Linear -> LayerNorm -> PReLU -> Dropout(0.10)`).
   - Online 4D biophysical residue contact-burial degree encoding (total spatial neighborhood $\le 10\,\text{Å}$, close non-local core $<6\,\text{Å}$ with $|i-j|>2$, long-range tertiary $|i-j|\ge 12$, and mean inverse distance) injected via a gated residual (`init = 0.1`).
   - 28D $\to$ 64D multiscale 3D geometric edge encoder combining 16D cosine-cutoff Gaussian RBFs (`0–10 Å`), inverse distance, peptide-bond flag, and 10D scale-invariant relative sequence separation features.
2. **Catalytic Microenvironment Aggregation** (`catree/models/backbone.py`, `catree/models/pooling.py`):
   - 4-layer, 8-head edge-conditioned Post-LN + ReLU residual `GATv2` backbone (`D = 512`, self-loops disabled, `Dropout = 0.25`) capturing four-hop 3D catalytic microenvironments, regularized with backbone-preserving non-covalent `EdgeDrop (0.10)`, graph-level `DropPath (0 -> 0.10)`, residue feature masking, decoupled weight decay (`0.03`), and EMA (`0.997`).
   - Mean-anchored 8-head attention pooling fused via a low-init learnable residual gate (`0.05`) with a gated global ESM-3 residual highway and a 256D $L_2$-normalized hierarchical contrastive projection head.
3. **Cascaded EC Specificity Tree** (`catree/models/hierarchical_model.py`, `catree/training/losses.py`, `catree/training/metrics.py`):
   - Dual-prototype ($M = 2$) cosine query matching over 1,222 independent 256D EC1–EC4 label embeddings (`7 / 62 / 179 / 974`) with smooth `logsumexp` aggregation (`temperature = 8.0`), naturally supporting multi-functional enzymes.
   - Numerically exact FP32 log-space hard-product conditional probability propagation ($P(c) = \sigma(z_c^{\text{cond}}) \cdot P(p(c))$) supervised by a 6-term multi-objective loss (Standard BCE, single-label EC4 CE, Teacher-Forcing conditional BCE, within-parent sibling margin-ZLPR, hierarchical SupCon, and length-normalized attention entropy regularization) with homology-cluster inverse-power sampling (`-0.25`).
   - Validation-calibrated 2-round joint coordinate threshold optimization (`[0.02, 0.995]`, 196 steps), strict top-down tree gating (`0.00%` hierarchy violation), and threshold-scaled margin-ratio fallback (`margin = 2.0`, floor `max(0.15, 0.55 * tau_l)`).

---

## Repository Structure

```text
CaTree/
├── catree/                     # Core CaTree model, dataloader, training, and zero-violation decoding
│   ├── dataloader/             # 3D contact-graph construction, EC hierarchy maps, structure quality policy
│   ├── models/                 # Modules 1–3: edge_encoder, backbone, pooling, hierarchical_model
│   └── training/               # Multi-objective losses, top-down metrics/decoding, train & evaluate loops
├── configs/
│   ├── catree.yaml             # Finalized CaTree (7.18M) config with seed41 / seed42 / seed43 profiles
│   ├── ablations/              # 7 controlled single-factor retrained ablations (a01..a07, Table 4 C6–C12)
│   └── eval/                   # Primary + 4 decoding-protocol ablations (Table 4 Primary & C13–C16)
├── baseline/                   # Fair 4-baseline reproduction suite (CLEAN, CLEAN-Contact, GraphEC, DeepECtransformer)
├── scripts/                    # Graph builder, training/eval launchers, 5-pillar interpretability & ROC scripts
├── tests/                      # Unit tests covering architecture, tree coupling, splits, and fairness
└── data/                       # Expected CSV manifests & 3D contact graph layout (see data/README.md)
```

---

## 3-Seed Benchmark Results (`Seed41 / 42 / 43`, Mean ± SD, `ddof = 1`)

| Model / Track | Test EC4 Micro-F1 | Test Overall Micro-F1 | Hierarchy Violation | ext2025 EC4 Micro-F1 | ext2026 EC4 Micro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DeepECtransformer (Seq, Flat) | 0.2002 ± 0.0124 | 0.3576 ± 0.0090 | 24.55% | 0.0977 ± 0.0311 | 0.0717 ± 0.0060 |
| CLEAN-Contact (ESM-3 + 3D) | 0.5838 ± 0.0066 | 0.7246 ± 0.0040 | 0.00% | 0.5793 ± 0.0351 | 0.5125 ± 0.0325 |
| CLEAN (ESM-3) | 0.6194 ± 0.0135 | 0.7561 ± 0.0110 | 0.00% | 0.6455 ± 0.0361 | 0.5807 ± 0.0437 |
| DeepECtransformer (ESM-3, Flat / TD) | 0.6574 / 0.6508 | 0.7983 / 0.7977 | 4.74% / 0.00% | 0.6809 / 0.6603 | 0.6039 / 0.5983 |
| GraphEC (ESM-3 + 3D + AS, Flat / TD) | 0.6943 / 0.6843 | 0.8126 / 0.8100 | 4.34% / 0.00% | 0.6713 / 0.6605 | 0.6512 / 0.6368 |
| **CaTree (Primary, Scaled Fallback `r=0.55`)** | **0.7284 ± 0.0043** | **0.8365 ± 0.0039** | **0.00%** | **0.7632 ± 0.0095** | **0.7188 ± 0.0249** |

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

---

## Quickstart & Reproduction

### 1. Train CaTree (Single Seed or All 3 Seeds)
```bash
# Single seed (seed41 / seed42 / seed43)
python -m catree.cli train --config configs/catree.yaml --profile seed42 --device cuda

# All three homology-isolated seeds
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
python scripts/run_catree_interpretability.py   --seeds 41 42 43   --outputs-root outputs/catree   --out-dir outputs/catree/interpretability   --ig-steps 20

python scripts/extract_sibling_roc.py   --config configs/catree.yaml   --outputs-root outputs/catree   --out-json outputs/catree/interpretability/sibling_roc_3seed.json
```

### 6. Run Unit Tests
```bash
pytest tests/ baseline/tests/ baseline/clean_contact/tests/
```

---

## License

MIT License (see `LICENSE`).
