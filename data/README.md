# Dataset Layout

Place the homology-isolated benchmark manifests and precomputed 3D residue contact graphs under `data/` using the following layout:

```text
data/
├── Seed41.csv            # Internal 8:1:1 homology-isolated split (22,400 train / 2,800 val / 2,800 test)
├── Seed42.csv            # Internal 8:1:1 homology-isolated split (Seed 42)
├── Seed43.csv            # Internal 8:1:1 homology-isolated split (Seed 43)
├── ext2025.csv           # Prospective external temporal OOD benchmark (2025, n = 142)
├── ext2026.csv           # Prospective external temporal OOD benchmark (2026, n = 164)
└── graphs/               # Precomputed 10.0 A C-alpha contact graphs (.pt) with frozen 1,536D esm3-sm-open-v1 (sequence-only) embeddings
```

Full sample manifests (`Seed41–43`, `ext2025`, `ext2026`) and dual-mode MMseqs2 full-chain homology isolation (`<30%` sequence identity at `>=80%` bidirectional coverage) audit tables are provided in Supporting Information Tables 1 and 2.

To build unmodified 10.0 Å Cα residue contact graphs from raw structures and frozen `esm3-sm-open-v1` sequence-only embeddings:

```bash
python scripts/build_all_dataset_graphs.py   --crystal-dir data/structures/crystal   --out-dir data/graphs
```
