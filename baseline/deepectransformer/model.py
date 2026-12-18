from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Exact ProtBert-BFD amino-acid vocabulary (30 tokens; [UZOB] -> X)
AA_VOCAB: dict[str, int] = {
    "[PAD]": 0,
    "[UNK]": 1,
    "[CLS]": 2,
    "[SEP]": 3,
    "[MASK]": 4,
    "L": 5, "A": 6, "G": 7, "V": 8, "E": 9,
    "S": 10, "I": 11, "K": 12, "R": 13, "D": 14,
    "T": 15, "P": 16, "N": 17, "Q": 18, "F": 19,
    "Y": 20, "M": 21, "H": 22, "C": 23, "W": 24,
    "X": 25, "U": 25, "Z": 25, "O": 25, "B": 25,
}
DEFAULT_MAX_SEQ_LEN = 1000


def encode_sequences(seqs: Sequence[str], *, max_seq_len: int = DEFAULT_MAX_SEQ_LEN) -> list[np.ndarray]:
    """Encode raw amino-acid sequences with [CLS] ... [SEP] matching ProtBert-BFD tokenizer."""
    encoded: list[np.ndarray] = []
    max_aa = int(max_seq_len) - 2
    for s in seqs:
        s_clean = str(s).strip().upper()[:max_aa]
        arr = np.empty(len(s_clean) + 2, dtype=np.uint8)
        arr[0] = 2  # [CLS]
        for i, ch in enumerate(s_clean):
            arr[i + 1] = AA_VOCAB.get(ch, 25)
        arr[-1] = 3  # [SEP]
        encoded.append(arr)
    return encoded


def collate_tokens(
    encoded_seqs: Sequence[np.ndarray],
    idx: Sequence[int] | np.ndarray,
    device: torch.device,
    *,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad length-bucketed batch to multiple of 8 (min 8 so two kernel-4 convs have >=2 valid steps)."""
    max_len = max(8, max(len(encoded_seqs[int(i)]) for i in idx))
    max_len = ((max_len + 7) // 8) * 8
    max_len = min(max_len, int(max_seq_len))
    bs = len(idx)
    input_ids = np.zeros((bs, max_len), dtype=np.int64)
    attn_mask = np.zeros((bs, max_len), dtype=np.int64)
    for row, i in enumerate(idx):
        arr = encoded_seqs[int(i)]
        length = min(len(arr), max_len)
        input_ids[row, :length] = arr[:length]
        attn_mask[row, :length] = 1
    return (
        torch.from_numpy(input_ids).to(device, non_blocking=True),
        torch.from_numpy(attn_mask).to(device, non_blocking=True),
    )


from torch.utils.data import Dataset


class DeepECTransformerESM3Dataset(Dataset):
    """Loads CaTree per-residue ESM-3 embeddings (.pt graphs) for representation-matched DeepECtransformer."""

    def __init__(self, graph_paths: Sequence[str], *, max_seq_len: int = DEFAULT_MAX_SEQ_LEN) -> None:
        self.graph_paths = list(graph_paths)
        self.max_seq_len = int(max_seq_len)

    def __len__(self) -> int:
        return len(self.graph_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        d = torch.load(self.graph_paths[idx], map_location="cpu", weights_only=False)
        x = d.x[: self.max_seq_len].to(dtype=torch.float16).contiguous().clone()
        return x, int(idx)


def collate_esm3_batch(
    items: Sequence[tuple[torch.Tensor, int]],
    *,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Pad variable-length ESM-3 residue tensors to multiple of 8 (min 8 for two kernel-4 convs)."""
    bs = len(items)
    esm_dim = int(items[0][0].size(-1))
    max_len = max(8, max(int(x.size(0)) for x, _ in items))
    max_len = min(((max_len + 7) // 8) * 8, int(max_seq_len))
    feats = torch.zeros((bs, max_len, esm_dim), dtype=torch.float16)
    mask = torch.zeros((bs, max_len), dtype=torch.int64)
    idx_arr = np.empty(bs, dtype=np.int64)
    for row, (x, idx) in enumerate(items):
        length = min(int(x.size(0)), max_len)
        feats[row, :length] = x[:length]
        mask[row, :length] = 1
        idx_arr[row] = int(idx)
    return feats, mask, idx_arr


class PurePyTorchESM3Embeddings(nn.Module):
    """Representation-matched ESM-3 residue stem for DeepECtransformer (exact ProtBertConvEC backbone)."""

    def __init__(
        self,
        esm_dim: int = 1536,
        hidden_size: int = 128,
        max_position_embeddings: int = 1002,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.esm_dim = int(esm_dim)
        self.esm_norm = nn.LayerNorm(self.esm_dim, eps=1e-6)
        self.esm_proj = nn.Linear(self.esm_dim, int(hidden_size))
        self.position_embeddings = nn.Embedding(max_position_embeddings, int(hidden_size))
        self.LayerNorm = nn.LayerNorm(int(hidden_size), eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("position_ids", torch.arange(max_position_embeddings).unsqueeze(0), persistent=False)

    def forward(self, esm_feats: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        seq_len = esm_feats.size(1)
        pos_ids = self.position_ids[:, :seq_len]
        # FP32 LayerNorm protects against raw ESM-3 outlier channels (~±7000)
        h = self.esm_proj(self.esm_norm(esm_feats.float())).to(dtype=self.position_embeddings.weight.dtype)
        emb = h + self.position_embeddings(pos_ids)
        emb = self.dropout(self.LayerNorm(emb))
        return emb * attention_mask.unsqueeze(-1).to(emb.dtype)


class PurePyTorchBertEmbeddings(nn.Module):
    """Exact HuggingFace BertEmbeddings (zero external transformers dependency)."""

    def __init__(
        self,
        vocab_size: int = 30,
        hidden_size: int = 128,
        max_position_embeddings: int = 1002,
        dropout: float = 0.1,
        pad_token_id: int = 0,
    ) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.token_type_embeddings = nn.Embedding(2, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("position_ids", torch.arange(max_position_embeddings).unsqueeze(0), persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        pos_ids = self.position_ids[:, :seq_len]
        tok_type = torch.zeros_like(input_ids)
        emb = self.word_embeddings(input_ids) + self.position_embeddings(pos_ids) + self.token_type_embeddings(tok_type)
        return self.dropout(self.LayerNorm(emb))


class PurePyTorchBertLayer(nn.Module):
    """Exact HuggingFace BertLayer (Post-LN Multi-Head SDPA + GELU FFN)."""

    def __init__(
        self,
        hidden_size: int = 128,
        num_attention_heads: int = 8,
        intermediate_size: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})")
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_attention_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.attn_dropout = float(dropout)

        self.qkv = nn.Linear(self.hidden_size, 3 * self.hidden_size)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.attn_ln = nn.LayerNorm(self.hidden_size, eps=1e-12)
        self.ffn_in = nn.Linear(self.hidden_size, int(intermediate_size))
        self.ffn_out = nn.Linear(int(intermediate_size), self.hidden_size)
        self.ffn_ln = nn.LayerNorm(self.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bs, seq_len, _ = hidden_states.shape
        qkv = self.qkv(hidden_states).view(bs, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Boolean SDPA mask: True = attend, False = masked out
        sdpa_mask = attention_mask[:, None, None, :].to(torch.bool)
        drop_p = self.attn_dropout if self.training else 0.0
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=drop_p)
        ctx = ctx.transpose(1, 2).contiguous().view(bs, seq_len, self.hidden_size)
        h = self.attn_ln(hidden_states + self.dropout(self.out_proj(ctx)))

        ffn = self.ffn_out(F.gelu(self.ffn_in(h)))
        return self.ffn_ln(h + self.dropout(ffn))


class DeepECTransformerModel(nn.Module):
    """Exact ProtBertConvEC architecture (Kim et al., Nature Communications 2023; DeepProZyme).

    Published hyperparameters (Nature Communications 2023):
      - hidden_size = 128
      - num_hidden_layers = 2
      - num_attention_heads = 8
      - intermediate_size = 256
      - Conv2d(1, 128, (4, 128)) -> BN -> ReLU -> Dropout
      - Conv2d(128, 128, (4, 1)) -> BN -> ReLU -> Dropout
      - Masked global max-pooling over valid positions (exact equivalent of MaxPool2d on len-1000 padding)
      - Linear(128, num_classes)
    """

    def __init__(
        self,
        num_classes: int,
        *,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_heads: int = 8,
        intermediate_size: int = 256,
        dropout: float = 0.1,
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        vocab_size: int = 30,
        input_mode: str = "seq",
        esm_dim: int = 1536,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.input_mode = str(input_mode).strip().lower()
        if self.input_mode not in {"seq", "esm3"}:
            raise ValueError(f"Unsupported DeepECtransformer input_mode={input_mode!r}; expected 'seq' or 'esm3'.")
        self.esm_dim = int(esm_dim)
        if self.input_mode == "esm3":
            self.embeddings: nn.Module = PurePyTorchESM3Embeddings(
                esm_dim=self.esm_dim,
                hidden_size=self.hidden_size,
                max_position_embeddings=int(max_seq_len) + 2,
                dropout=dropout,
            )
        else:
            self.embeddings = PurePyTorchBertEmbeddings(
                vocab_size=vocab_size,
                hidden_size=self.hidden_size,
                max_position_embeddings=int(max_seq_len) + 2,
                dropout=dropout,
                pad_token_id=0,
            )
        self.encoder_layers = nn.ModuleList(
            [
                PurePyTorchBertLayer(
                    hidden_size=self.hidden_size,
                    num_attention_heads=int(num_heads),
                    intermediate_size=int(intermediate_size),
                    dropout=dropout,
                )
                for _ in range(int(num_layers))
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=self.hidden_size, kernel_size=(4, self.hidden_size))
        self.bn1 = nn.BatchNorm2d(num_features=self.hidden_size)
        self.conv2 = nn.Conv2d(in_channels=self.hidden_size, out_channels=self.hidden_size, kernel_size=(4, 1))
        self.bn2 = nn.BatchNorm2d(num_features=self.hidden_size)
        self.relu = nn.ReLU()
        self.classifier = nn.Linear(self.hidden_size, int(num_classes))

        # Exact DeepProZyme BERT normal(0, 0.02) + Xavier uniform on convs & classifier
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.padding_idx is not None:
                    mod.weight.data[mod.padding_idx].zero_()
        nn.init.xavier_uniform_(self.classifier.weight)
        self.classifier.bias.data.zero_()
        for conv in (self.conv1, self.conv2):
            nn.init.xavier_uniform_(conv.weight)
            conv.bias.data.zero_()

    def forward(self, inputs: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.input_mode == "esm3":
            x = self.embeddings(inputs, attention_mask)
        else:
            x = self.embeddings(inputs)
        for layer in self.encoder_layers:
            x = layer(x, attention_mask)
        # Zero out padding tokens strictly before Conv2D blocks
        x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        bs, seq_len, hidden = x.size()
        x = x.view(bs, 1, seq_len, hidden)
        x = self.dropout(self.relu(self.bn1(self.conv1(x))))  # [B, H, L-3, 1]
        x = self.dropout(self.relu(self.bn2(self.conv2(x))))  # [B, H, L-6, 1]
        x = x.squeeze(-1)  # [B, H, L-6]

        # Valid positions after two stride-1 kernel-4 convolutions: 0 .. (valid_len - 7)
        valid_lens = (attention_mask.sum(dim=1) - 6).clamp_min(1)
        pos_idx = torch.arange(x.size(2), device=x.device).unsqueeze(0)
        valid_mask = pos_idx < valid_lens.unsqueeze(1)
        x = x.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        pooled = x.max(dim=2).values  # [B, H]
        return self.classifier(pooled)


def build_deepectransformer_model(model_cfg: dict[str, Any], *, num_classes: int) -> DeepECTransformerModel:
    return DeepECTransformerModel(
        num_classes=int(num_classes),
        hidden_size=int(model_cfg.get("hidden_size", 128)),
        num_layers=int(model_cfg.get("num_layers", 2)),
        num_heads=int(model_cfg.get("num_heads", 8)),
        intermediate_size=int(model_cfg.get("intermediate_size", 256)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        max_seq_len=int(model_cfg.get("max_seq_len", DEFAULT_MAX_SEQ_LEN)),
        input_mode=str(model_cfg.get("input_mode", "seq")),
        esm_dim=int(model_cfg.get("esm_dim", 1536)),
    )
