from typing import Tuple

import torch
from torch import nn


class Conv3DBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: Tuple[int, int, int] = (1, 2, 2)) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B,C,T,H,W]
        return self.block(x)


class LipreadingCTC(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            Conv3DBlock(3, 64, stride=(1, 2, 2)),  # keep time, downsample spatial
            Conv3DBlock(64, 128, stride=(1, 2, 2)),
            Conv3DBlock(128, 256, stride=(1, 2, 2)),
        )
        self.spatial_pool = nn.AdaptiveAvgPool3d((None, 1, 1))  # keep T
        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
            bidirectional=True,
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,T,H,W]
        x = self.features(x)
        x = self.spatial_pool(x)  # [B, C, T, 1, 1]
        x = x.squeeze(-1).squeeze(-1).permute(0, 2, 1)  # [B, T, C]
        x, _ = self.rnn(x)
        logits = self.classifier(x)  # [B, T, num_classes]
        return logits


