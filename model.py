import torch
from torch import nn
from torch.nn import functional as F


class InteractiveConvolutionBlock(nn.Module):
    def __init__(self, width: int, hidden_width: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.short = nn.Conv1d(width, hidden_width, kernel_size=1)
        self.wide = nn.Conv1d(width, hidden_width, kernel_size=3, padding=1)
        self.output = nn.Conv1d(hidden_width, width, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(-1, -2)
        s1 = self.short(h)
        s3 = self.wide(h)
        mixed = self.dropout(F.gelu(s1)) * s3 + self.dropout(F.gelu(s3)) * s1
        return self.output(mixed).transpose(-1, -2)


class TSDANet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        num_electrodes: int = 62,
        num_bands: int = 5,
        embed_dim: int = 64,
        icb_hidden_dim: int = 128,
        context_length: int = 17,
        dropout: float = 0.1,
        init_gate: float = 0.1,
        use_icb: bool = True,
    ):
        super().__init__()
        if context_length < 1 or context_length % 2 == 0:
            raise ValueError("context_length must be a positive odd integer")
        self.num_classes = num_classes
        self.context_length = context_length
        self.use_icb = use_icb

        self.coord_mlp = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(num_electrodes * num_bands, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.center_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )
        if use_icb:
            self.icb = InteractiveConvolutionBlock(embed_dim, icb_hidden_dim, dropout)
            self.residual_gate = nn.Parameter(torch.tensor(float(init_gate)))
        else:
            self.icb = None
            self.residual_gate = None

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, num_classes),
        )

    def encode_contexts(self, contexts: torch.Tensor) -> torch.Tensor:
        if contexts.ndim != 4 or contexts.shape[1] != self.context_length:
            raise ValueError(f"Expected contexts of shape [N, {self.context_length}, E, B]")
        n, t = contexts.shape[:2]
        embedded = self.coord_mlp(contexts.reshape(n * t, *contexts.shape[2:])).reshape(n, t, -1)
        center = t // 2
        base = self.center_proj(embedded[:, center])
        if not self.use_icb:
            return base
        delta = self.icb(embedded)[:, center]
        return base + self.residual_gate * delta

    def encode_indexed(
        self,
        windows: torch.Tensor,
        neighbors: torch.Tensor,
        centers: torch.Tensor,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        indices = neighbors[centers]
        unique_ids, inverse = torch.unique(indices.reshape(-1), sorted=True, return_inverse=True)
        selected = windows[unique_ids]
        if chunk_size > 0 and len(selected) > chunk_size:
            encoded = torch.cat([self.coord_mlp(part) for part in selected.split(chunk_size)], dim=0)
        else:
            encoded = self.coord_mlp(selected)
        embedded = encoded[inverse].reshape(len(centers), self.context_length, -1)
        center = self.context_length // 2
        base = self.center_proj(embedded[:, center])
        if not self.use_icb:
            return base
        delta = self.icb(embedded)[:, center]
        return base + self.residual_gate * delta

    def forward(self, contexts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encode_contexts(contexts)
        logits = self.classifier(features)
        return logits, features
