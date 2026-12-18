from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SharedSegmentationDecoder(nn.Module):
    """
    U-Net style decoder (Equation 8) taking fused map F [B, 512, 14, 14] and
    modality-weighted ResNet skip features [s0, s1, s2, s3] -> mask logits [B, 1, 224, 224].
    """
    def __init__(self, embed_dim: int = 512):
        super().__init__()
        # 14x14: F (512) + layer3 skip (1024)
        self.dec4 = ConvBlock(embed_dim + 1024, 512)
        # 28x28: up (512) + layer2 skip (512)
        self.dec3 = ConvBlock(512 + 512, 256)
        # 56x56: up (256) + layer1 skip (256)
        self.dec2 = ConvBlock(256 + 256, 128)
        # 112x112: up (128) + stem skip (64)
        self.dec1 = ConvBlock(128 + 64, 64)
        # 224x224: final refinement + 1x1 segmentation head
        self.final_conv = nn.Sequential(
            ConvBlock(64, 32),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(
        self, fused_map: torch.Tensor, skips: List[torch.Tensor]
    ) -> torch.Tensor:
        s0, s1, s2, s3 = skips  # [64@112, 256@56, 512@28, 1024@14]

        x = self.dec4(torch.cat([fused_map, s3], dim=1))
        x = F.interpolate(x, size=(28, 28), mode="bilinear", align_corners=False)

        x = self.dec3(torch.cat([x, s2], dim=1))
        x = F.interpolate(x, size=(56, 56), mode="bilinear", align_corners=False)

        x = self.dec2(torch.cat([x, s1], dim=1))
        x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)

        x = self.dec1(torch.cat([x, s0], dim=1))
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)

        return self.final_conv(x)  # raw logits [B, 1, 224, 224]