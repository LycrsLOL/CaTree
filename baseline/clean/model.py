from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class LayerNormNet(nn.Module):
    """Exact upstream CLEAN projection network (Yu et al., Science 2023; CLEAN/model.py).

    Architecture (no output L2 normalization, exact match to tttianhao/CLEAN):
      h1 = ReLU(Dropout(LayerNorm(fc1(x))))
      h2 = ReLU(Dropout(LayerNorm(fc2(h1))))
      z  = fc3(h2)
    """

    def __init__(
        self,
        in_dim: int = 1536,
        hidden_dim: int = 512,
        out_dim: int = 128,
        drop_out: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim1 = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.drop_out = float(drop_out)

        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim1)
        self.ln1 = nn.LayerNorm(self.hidden_dim1)
        self.fc2 = nn.Linear(self.hidden_dim1, self.hidden_dim1)
        self.ln2 = nn.LayerNorm(self.hidden_dim1)
        self.fc3 = nn.Linear(self.hidden_dim1, self.out_dim)
        self.dropout = nn.Dropout(p=self.drop_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dropout(self.ln1(self.fc1(x)))
        h = torch.relu(h)
        h = self.dropout(self.ln2(self.fc2(h)))
        h = torch.relu(h)
        return self.fc3(h)


def build_clean_model(model_cfg: dict[str, Any], *, in_dim: int) -> LayerNormNet:
    return LayerNormNet(
        in_dim=int(in_dim),
        hidden_dim=int(model_cfg.get("hidden_dim", 512)),
        out_dim=int(model_cfg.get("out_dim", 128)),
        drop_out=float(model_cfg.get("dropout", 0.1)),
    )
