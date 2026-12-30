"""Self-contained sequence-only ESM-3 (`esm3-sm-open-v1`) per-residue embedding extractor.

Extracts frozen 1,536-dimensional per-residue embeddings conditioned strictly on the
1D amino acid sequence track (3D structure, secondary structure, SASA, and function
tracks remain unconditioned/masked), supporting full-length enzymes (50-2,000+ aa)
without positional truncation.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable, Iterable

import torch


DEFAULT_ESM3_MODEL_NAME = "esm3_sm_open_v1"
ESM3_EMBEDDING_DIM = 1536


def _load_esm3_model(
    model_name: str = DEFAULT_ESM3_MODEL_NAME,
    *,
    weights_path: str | Path | None = None,
    device: str | torch.device = "cpu",
):
    """Load `esm3-sm-open-v1` via the official `esm` SDK (online or offline weights)."""
    try:
        from esm.models.esm3 import ESM3
    except ImportError as exc:
        raise ImportError(
            "The `esm` package is required for raw-sequence ESM-3 embedding extraction. "
            "Install it via `pip install esm` (or `pip install -e .[esm3]`), or pass "
            "precomputed residue embeddings via `--embeddings-pt`."
        ) from exc

    target_device = torch.device(device)
    if weights_path is not None:
        wpath = Path(weights_path).expanduser().resolve()
        if not wpath.is_file():
            raise FileNotFoundError(f"ESM-3 weights file not found: {wpath}")
        from dataclasses import dataclass
        from esm.models.esm3 import ESM3 as _ESM3
        from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

        @dataclass
        class _SequenceOnlyTokenizers:
            sequence: EsmSequenceTokenizer
            structure: object = None
            secondary_structure: object = None
            sasa: object = None
            function: object = None
            residue_annotations: object = None

        # Construct sequence-only tokenizers offline (avoids HuggingFace network calls on air-gapped nodes)
        tokenizers = _SequenceOnlyTokenizers(sequence=EsmSequenceTokenizer())

        model = _ESM3(
            d_model=1536,
            n_heads=24,
            v_heads=256,
            n_layers=48,
            structure_encoder_fn=lambda _dev: None,
            structure_decoder_fn=lambda _dev: None,
            function_decoder_fn=lambda _dev: None,
            tokenizers=tokenizers,
        )
        state_dict = torch.load(wpath, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            logging.debug("ESM-3 sequence-only offline load missing keys: %d", len(missing))
        if unexpected:
            logging.debug("ESM-3 sequence-only offline load ignored decoder keys: %d", len(unexpected))
        if target_device.type == "cuda":
            model = model.to(device=target_device, dtype=torch.bfloat16)
        else:
            model = model.to(device=target_device)
        model.eval()
        return model

    # Standard HuggingFace / Biohub download via `esm` SDK
    if os.environ.get("HF_ENDPOINT"):
        logging.info("Using HF_ENDPOINT=%s for ESM-3 weights", os.environ["HF_ENDPOINT"])
    model = ESM3.from_pretrained(model_name, device=target_device)
    model.eval()
    return model


class ESM3SequenceExtractor:
    """Reusable frozen `esm3-sm-open-v1` extractor (sequence track only)."""

    def __init__(
        self,
        model_name: str = DEFAULT_ESM3_MODEL_NAME,
        *,
        weights_path: str | Path | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.model_name = str(model_name)
        self.weights_path = None if weights_path is None else Path(weights_path)
        self.device = torch.device(device)
        self.dtype = dtype
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            self._model = _load_esm3_model(
                self.model_name,
                weights_path=self.weights_path,
                device=self.device,
            )
        return self._model

    @torch.inference_mode()
    def extract_one(self, sequence: str) -> torch.Tensor:
        """Return per-residue frozen ESM-3 embeddings of shape `[len(sequence), 1536]`."""
        seq = "".join(ch for ch in str(sequence or "").strip().upper() if "A" <= ch <= "Z")
        if not seq:
            raise ValueError("Cannot extract ESM-3 embeddings for an empty sequence")
        model = self._ensure_model()

        # Sequence-only forward pass: structure, secondary_structure, sasa, and function tracks
        # remain completely unconditioned/masked.
        seq_tok = model.tokenizers.sequence
        ids = seq_tok.encode(seq, add_special_tokens=True)
        seq_tokens = torch.tensor(ids, dtype=torch.long, device=self.device).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            out = model.forward(sequence_tokens=seq_tokens)
        emb = out.embeddings
        if emb is None:
            raise RuntimeError("ESM-3 logits output did not return `embeddings`")
        if emb.dim() == 3:
            emb = emb.squeeze(0)
        # Strip leading BOS and trailing EOS tokens -> exact length == len(seq)
        if int(emb.size(0)) == len(seq) + 2:
            emb = emb[1:-1]
        elif int(emb.size(0)) != len(seq):
            raise ValueError(
                f"Unexpected ESM-3 embedding length {int(emb.size(0))} for sequence of length {len(seq)}"
            )
        if int(emb.size(1)) != ESM3_EMBEDDING_DIM:
            raise ValueError(
                f"Expected {ESM3_EMBEDDING_DIM}D ESM-3 embeddings, got {int(emb.size(1))}D"
            )
        return emb.detach().cpu().to(dtype=self.dtype).contiguous()

    def extract_batch(self, sequences: Iterable[str]) -> list[torch.Tensor]:
        return [self.extract_one(seq) for seq in sequences]


def extract_esm3_sequence_embeddings(
    sequence: str,
    *,
    model_name: str = DEFAULT_ESM3_MODEL_NAME,
    weights_path: str | Path | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float16,
    extractor: ESM3SequenceExtractor | None = None,
    embedding_fn: Callable[[str], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Extract `[L, 1536]` sequence-only ESM-3 embeddings using an extractor or custom hook."""
    if embedding_fn is not None:
        tensor = embedding_fn(sequence)
        if not isinstance(tensor, torch.Tensor):
            tensor = torch.as_tensor(tensor)
        if tensor.dim() == 3 and tensor.size(0) == 1:
            tensor = tensor.squeeze(0)
        return tensor.detach().cpu().to(dtype=dtype).contiguous()
    runner = extractor or ESM3SequenceExtractor(
        model_name=model_name,
        weights_path=weights_path,
        device=device,
        dtype=dtype,
    )
    return runner.extract_one(sequence)
