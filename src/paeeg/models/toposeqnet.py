"""TopoSeqNet architecture reported in Table 6."""

from __future__ import annotations

import torch
from torch import nn


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.net(x).view(x.shape[0], x.shape[1], 1, 1)
        return x * scale


class ConvSEBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, pool: bool) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            SqueezeExcitation(out_channels, reduction=4),
        ]
        if pool:
            layers.extend([nn.MaxPool2d(2), nn.Dropout2d(0.10)])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TopoSeqNet(nn.Module):
    """CNN frame encoder followed by a lightweight Transformer encoder."""

    def __init__(
        self,
        n_outputs: int,
        n_frames: int,
        embedding_dim: int = 64,
        transformer_layers: int = 2,
        attention_heads: int = 4,
        feedforward_dim: int = 128,
    ) -> None:
        super().__init__()
        self.frame_encoder = nn.Sequential(
            ConvSEBlock(1, 16, pool=True),
            ConvSEBlock(16, 32, pool=True),
            ConvSEBlock(32, 64, pool=False),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.projection = nn.Identity() if embedding_dim == 64 else nn.Linear(64, embedding_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.position = nn.Parameter(torch.zeros(1, n_frames + 1, embedding_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=attention_heads,
            dim_feedforward=feedforward_dim,
            dropout=0.20,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=transformer_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embedding_dim)
        self.classifier = nn.Sequential(nn.Dropout(0.30), nn.Linear(embedding_dim, n_outputs))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: batch x frames x 1 x 32 x 32
        batch, frames = x.shape[:2]
        encoded = self.frame_encoder(x.reshape(batch * frames, *x.shape[2:]))
        encoded = self.projection(encoded).reshape(batch, frames, -1)
        cls = self.cls_token.expand(batch, -1, -1)
        tokens = torch.cat([cls, encoded], dim=1)
        tokens = tokens + self.position[:, : tokens.shape[1]]
        tokens = self.transformer(tokens)
        return self.classifier(self.norm(tokens[:, 0]))
