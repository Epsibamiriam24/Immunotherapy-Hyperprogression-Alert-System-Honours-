from __future__ import annotations

import torch
import torch.nn as nn


class AttentionGate(nn.Module):
    def __init__(self, in_channels: int, gating_channels: int, inter_channels: int):
        super().__init__()
        self.W_x = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=True),
            nn.BatchNorm2d(inter_channels),
        )
        self.W_g = nn.Sequential(
            nn.Conv2d(gating_channels, inter_channels, kernel_size=1, bias=True),
            nn.BatchNorm2d(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, x, g):
        x1 = self.W_x(x)
        g1 = self.W_g(g)
        combined = torch.relu(x1 + g1)
        attention = self.psi(combined)
        return x * attention


class AttentionUNet(nn.Module):
    def __init__(self, in_channels: int = 9, out_channels: int = 1):
        super().__init__()
        self.encoder1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
        )
        self.pool1 = nn.MaxPool2d(2)

        self.encoder2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
        )
        self.pool2 = nn.MaxPool2d(2)

        self.encoder3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
        )
        self.pool3 = nn.MaxPool2d(2)

        self.encoder4 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
        )
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.Dropout2d(p=0.2),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
        )

        self.up4 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.att4 = AttentionGate(128, 128, 64)
        self.decoder4 = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
        )

        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.att3 = AttentionGate(64, 64, 32)
        self.decoder3 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
        )

        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.att2 = AttentionGate(32, 32, 16)
        self.decoder2 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
        )

        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.att1 = AttentionGate(16, 16, 8)
        self.decoder1 = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
        )

        self.final = nn.Conv2d(16, out_channels, 1)

    def forward(self, x):
        e1 = self.encoder1(x)
        p1 = self.pool1(e1)

        e2 = self.encoder2(p1)
        p2 = self.pool2(e2)

        e3 = self.encoder3(p2)
        p3 = self.pool3(e3)

        e4 = self.encoder4(p3)
        p4 = self.pool4(e4)

        b = self.bottleneck(p4)

        d4 = self.up4(b)
        a4 = self.att4(e4, d4)
        c4 = torch.cat([a4, d4], dim=1)
        d4 = self.decoder4(c4)

        d3 = self.up3(d4)
        a3 = self.att3(e3, d3)
        c3 = torch.cat([a3, d3], dim=1)
        d3 = self.decoder3(c3)

        d2 = self.up2(d3)
        a2 = self.att2(e2, d2)
        c2 = torch.cat([a2, d2], dim=1)
        d2 = self.decoder2(c2)

        d1 = self.up1(d2)
        a1 = self.att1(e1, d1)
        c1 = torch.cat([a1, d1], dim=1)
        d1 = self.decoder1(c1)

        return self.final(d1)


def build_attention_unet(in_channels: int = 9, out_channels: int = 1) -> nn.Module:
    return AttentionUNet(in_channels=in_channels, out_channels=out_channels)
