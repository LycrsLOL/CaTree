"""Fair, publication-grade DeepECtransformer baseline reproduction for CaTree.

Faithful reproduction of DeepECtransformer (Kim et al., Nature Communications 2023;
kaistsystemsbiology/DeepProZyme ProtBertConvEC) with exact published architecture
(2-layer BERT hidden=128, heads=8, intermediate=256 + 2x Conv2D + Masked MaxPool +
FocalLoss gamma=1.0), adapted to CaTree's exact homology-isolated splits, training
budget, and Micro-P/R/F1 evaluation protocol.
"""
