"""Fair, JCIM-grade CLEAN-Contact baseline reproduction for CaTree.

Reproduces CLEAN-Contact (Yang et al., Communications Biology 2024;
PNNL-CompBio/CLEAN-Contact) under CaTree's exact 3-seed homology-isolated
split protocol (Seed41, Seed42, Seed43) and external temporal benchmarks
(ext2025, ext2026), with strictly matched 3D structures, dynamic EC1-EC4
label maps, zero data leakage, and CaTree-identical Micro P/R/F1 evaluation.
"""

from __future__ import annotations

__all__ = [
    "config",
    "data",
    "decoding",
    "evaluate",
    "features",
    "metrics",
    "model",
    "train",
]
