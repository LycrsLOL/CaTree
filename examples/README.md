# CaTree End-to-End Inference Examples

This directory provides a minimal runnable example demonstrating CaTree's raw-input inference workflow (`FASTA + PDB/mmCIF -> frozen esm3-sm-open-v1 sequence-only embeddings -> 10.0 Å Cα contact graph -> zero-violation top-down EC1–EC4 prediction + sibling margin Δz_sib`).

## 1. Zero-Download Offline Smoke Test (CPU, < 2 seconds)

Run the self-contained demo script using the bundled 32-residue `sample_enzyme.fasta` and `sample_enzyme.pdb`:

```bash
python examples/run_predict_demo.py
```

## 2. Full End-to-End Prediction on Novel Enzymes (`esm3-sm-open-v1` + Pretrained Zenodo Checkpoints)

After downloading the released Seed 41–43 CaTree checkpoints (`catree_seed41.pt`, `catree_seed42.pt`, `catree_seed43.pt`) and calibrated threshold JSONs (`thresholds_seed41.json`..`thresholds_seed43.json`) from Zenodo, annotate a single enzyme or a multi-protein FASTA directory directly from raw sequence and PDB/mmCIF structures:

```bash
# Single protein (extracts frozen 1,536D esm3-sm-open-v1 sequence-track embeddings automatically)
python -m catree.cli predict \
  --fasta examples/sample_enzyme.fasta \
  --pdb examples/sample_enzyme.pdb \
  --checkpoint zenodo_checkpoints/catree_seed42.pt \
  --thresholds zenodo_checkpoints/thresholds_seed42.json \
  --device cuda \
  --output predictions.json \
  --output-tsv predictions.tsv

# Multi-protein FASTA + 3-seed ensemble averaging
python -m catree.cli predict \
  --fasta my_enzymes.fasta \
  --pdb-dir my_structures/ \
  --checkpoint zenodo_checkpoints/catree_seed41.pt zenodo_checkpoints/catree_seed42.pt zenodo_checkpoints/catree_seed43.pt \
  --thresholds zenodo_checkpoints/thresholds_seed41.json zenodo_checkpoints/thresholds_seed42.json zenodo_checkpoints/thresholds_seed43.json \
  --device cuda \
  --output ensemble_predictions.json \
  --output-tsv ensemble_predictions.tsv
```

For air-gapped / HPC environments without direct HuggingFace access, pass `--esm3-weights /path/to/esm3_sm_open_v1.pth`.
