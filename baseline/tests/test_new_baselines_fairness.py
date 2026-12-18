from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from baseline.clean.model import LayerNormNet
from baseline.clean_contact.decoding import clean_maximum_separation, decode_clean_max_separation
from baseline.clean_contact.model import FeatureStandardizer, sample_clean_triplets
from baseline.deepectransformer.model import (
    DeepECTransformerModel,
    collate_esm3_batch,
    collate_tokens,
    encode_sequences,
)
from baseline.deepectransformer.train import compute_multilevel_focal_loss
from baseline.graphec.model import (
    GraphECActiveSite,
    GraphECModel,
    compute_graph_geo_features,
    scatter_add,
    scatter_mean,
    scatter_min,
)
from baseline.graphec.train import compute_multilevel_bce_loss, parse_active_site_positions


def test_clean_layernormnet_and_standardizer() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    x_tr = rng.normal(0.0, 1.0, size=(32, 1536)).astype(np.float32)
    x_tr[:, 1361] = -7231.0 + rng.normal(0.0, 50.0, size=(32,))
    x_val = rng.normal(0.0, 1.0, size=(8, 1536)).astype(np.float32)
    x_val[:, 1361] = -7231.0 + rng.normal(0.0, 50.0, size=(8,))

    std = FeatureStandardizer(mode="train_zscore", seq_dim=1536, struct_dim=0).fit(x_tr)
    x_tr_s = std.transform(x_tr)
    x_val_s = std.transform(x_val)
    assert abs(float(x_tr_s[:, 1361].mean())) < 1e-4
    assert abs(float(x_tr_s[:, 1361].std()) - 1.0) < 1e-2
    assert np.isfinite(x_val_s).all()

    net = LayerNormNet(in_dim=1536, hidden_dim=512, out_dim=128, drop_out=0.1)
    out = net(torch.from_numpy(x_tr_s))
    assert out.shape == (32, 128)
    assert torch.isfinite(out).all()


def test_clean_maxsep_and_multiec_exclusion() -> None:
    # Exact official CLEAN/evaluate.py maximum_separation
    d = np.array([0.1, 0.12, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1, 3.2], dtype=np.float64)
    assert clean_maximum_separation(d) == 1
    assert clean_maximum_separation(np.ones(10)) == 0

    # Bidirectional multi-EC collision exclusion
    n_prot, n_ec = 6, 4
    protein_has_ec = torch.zeros((n_prot, n_ec), dtype=torch.bool)
    protein_has_ec[0, 0] = True
    protein_has_ec[0, 1] = True
    protein_has_ec[1, 0] = True
    protein_has_ec[2, 1] = True
    protein_has_ec[3, 2] = True
    protein_has_ec[4, 2] = True
    protein_has_ec[5, 3] = True
    members = [[0, 1], [0, 2], [3, 4], [5]]
    counts = torch.tensor([len(m) for m in members], dtype=torch.long)
    offsets = torch.tensor([0, 2, 4, 6], dtype=torch.long)
    flat = torch.tensor([i for m in members for i in m], dtype=torch.long)
    hard_neg_idx = torch.tensor([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=torch.long)
    hard_neg_probs = torch.tensor([[0.98, 0.01, 0.01], [0.98, 0.01, 0.01], [0.5, 0.3, 0.2], [0.4, 0.4, 0.2]])
    ecs = torch.zeros(64, dtype=torch.long)
    anc, pos, neg = sample_clean_triplets(ecs, counts, offsets, flat, hard_neg_idx, hard_neg_probs, protein_has_ec=protein_has_ec)
    assert not bool(protein_has_ec[neg, 0].any())


def test_graphec_scatter_and_two_stage_with_esm3_outliers() -> None:
    # Isolated node 3 (no incoming edges) must not produce NaN/Inf in scatter_min or scatter_mean
    src = torch.tensor([2.0, 5.0, 1.5], dtype=torch.float32)
    idx = torch.tensor([0, 0, 2], dtype=torch.long)
    s_add = scatter_add(src, idx, 4)
    s_mean = scatter_mean(src, idx, 4)
    s_min = scatter_min(src, idx, 4, fill_value=10.0)
    assert torch.allclose(s_add, torch.tensor([7.0, 0.0, 1.5, 0.0]))
    assert torch.allclose(s_mean, torch.tensor([3.5, 0.0, 1.5, 0.0]))
    assert torch.allclose(s_min, torch.tensor([2.0, 10.0, 1.5, 10.0]))

    assert parse_active_site_positions("118;209; 118") == [117, 208]
    assert parse_active_site_positions("") == []

    # Build two synthetic graphs with ESM-3 outlier channels (~-7231) and int32 edge_index
    g1 = Data(
        x=torch.randn(16, 1536, dtype=torch.float16),
        edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.int32),
        edge_attr=torch.tensor([[3.8, 1.0], [5.2, 1.0], [7.9, 0.0], [9.1, 0.0]], dtype=torch.float32),
        seq_pos=torch.arange(16, dtype=torch.long),
    )
    g1.x[:, 1361] = -7231.0
    g2 = Data(
        x=torch.randn(10, 1536, dtype=torch.float16),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        edge_attr=torch.tensor([[3.8, 1.0], [3.8, 1.0]], dtype=torch.float32),
        seq_pos=torch.arange(10, dtype=torch.long),
    )
    g2.x[:, 1489] = -3192.0
    batch = Batch.from_data_list([g1, g2])

    hv, he = compute_graph_geo_features(batch.edge_index, batch.edge_attr, batch.seq_pos, batch.x.size(0), batch.batch)
    assert hv.shape == (26, 10) and he.shape == (6, 34)
    assert torch.isfinite(hv).all() and torch.isfinite(he).all()

    as_model = GraphECActiveSite(esm_dim=1536, hidden_dim=64, num_layers=2, dropout=0.1)
    as_logits = as_model(batch)
    assert as_logits.shape == (26,) and torch.isfinite(as_logits).all()

    ec_model = GraphECModel(as_model, num_classes=20, esm_dim=1536, hidden_dim=64, num_layers=2, dropout=0.1, attention_heads=8)
    assert all(not p.requires_grad for p in ec_model.as_model.parameters())
    logits = ec_model(batch)
    assert logits.shape == (2, 20) and torch.isfinite(logits).all()

    slices = {"ec1": (0, 2), "ec2": (2, 6), "ec3": (6, 12), "ec4": (12, 20)}
    targets = {lv: torch.zeros((2, b - a), dtype=torch.float32) for lv, (a, b) in slices.items()}
    for lv in targets:
        targets[lv][0, 0] = 1.0
    loss = compute_multilevel_bce_loss(logits, targets, slices, {"ec1": 0.5, "ec2": 0.8, "ec3": 1.0, "ec4": 1.3})
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in ec_model.as_model.parameters())


def test_deepectransformer_exact_paper_arch_and_padding_invariance() -> None:
    torch.manual_seed(42)
    seqs = ["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ", "ACDEFGHIKLMNPQRSTVWY"]
    enc = encode_sequences(seqs, max_seq_len=1000)
    assert enc[0][0] == 2 and enc[0][-1] == 3

    model = DeepECTransformerModel(
        num_classes=20,
        hidden_size=128,
        num_layers=2,
        num_heads=8,
        intermediate_size=256,
        dropout=0.0,
    ).eval()

    # Padding invariance: running seq[1] alone vs padded alongside longer seq[0] must yield identical logits!
    ids_pair, mask_pair = collate_tokens(enc, [0, 1], torch.device("cpu"))
    ids_solo, mask_solo = collate_tokens(enc, [1], torch.device("cpu"))
    with torch.no_grad():
        out_pair = model(ids_pair, mask_pair)
        out_solo = model(ids_solo, mask_solo)
    assert out_pair.shape == (2, 20)
    assert torch.allclose(out_pair[1], out_solo[0], atol=1e-4)

    # Backward check with FocalLoss(gamma=1.0)
    model.train()
    logits = model(ids_pair, mask_pair)
    slices = {"ec1": (0, 2), "ec2": (2, 6), "ec3": (6, 12), "ec4": (12, 20)}
    targets = {lv: torch.zeros((2, b - a), dtype=torch.float32) for lv, (a, b) in slices.items()}
    for lv in targets:
        targets[lv][0, 0] = 1.0
    loss = compute_multilevel_focal_loss(logits, targets, slices, {"ec1": 0.5, "ec2": 0.8, "ec3": 1.0, "ec4": 1.3}, gamma=1.0)
    loss.backward()
    assert torch.isfinite(loss)


def test_deepectransformer_esm3_mode_padding_invariance_and_outliers() -> None:
    from baseline.deepectransformer.cli import TIME_LIMIT_EXIT_CODE as DET_EXIT
    from baseline.graphec.cli import TIME_LIMIT_EXIT_CODE as GEC_EXIT

    assert DET_EXIT == 75 and GEC_EXIT == 75
    torch.manual_seed(7)
    x0 = torch.randn(36, 1536, dtype=torch.float16)
    x0[:, 1361] = -7231.0
    x1 = torch.randn(20, 1536, dtype=torch.float16)
    x1[:, 1489] = 6950.0

    model = DeepECTransformerModel(
        num_classes=20,
        hidden_size=128,
        num_layers=2,
        num_heads=8,
        intermediate_size=256,
        dropout=0.0,
        input_mode="esm3",
        esm_dim=1536,
    ).eval()

    f_pair, m_pair, idx_pair = collate_esm3_batch([(x0, 0), (x1, 1)], max_seq_len=1000)
    f_solo, m_solo, idx_solo = collate_esm3_batch([(x1, 1)], max_seq_len=1000)
    assert idx_pair.tolist() == [0, 1] and idx_solo.tolist() == [1]

    with torch.no_grad():
        out_pair = model(f_pair, m_pair)
        out_solo = model(f_solo, m_solo)
    assert out_pair.shape == (2, 20)
    assert torch.isfinite(out_pair).all()
    assert torch.allclose(out_pair[1], out_solo[0], atol=1e-4)

    model.train()
    logits = model(f_pair, m_pair)
    slices = {"ec1": (0, 2), "ec2": (2, 6), "ec3": (6, 12), "ec4": (12, 20)}
    targets = {lv: torch.zeros((2, b - a), dtype=torch.float32) for lv, (a, b) in slices.items()}
    for lv in targets:
        targets[lv][0, 0] = 1.0
    loss = compute_multilevel_focal_loss(logits, targets, slices, {"ec1": 0.5, "ec2": 0.8, "ec3": 1.0, "ec4": 1.3}, gamma=1.0)
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
