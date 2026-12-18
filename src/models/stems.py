from typing import List
import torch
import torch.nn as nn


class ModalityStems(nn.Module):
    """
    Per-modality 3x3 conv + normalization stem mapping a normalized 1-channel
    medical slice [B, 1, 224, 224] to the 3-channel input [B, 3, 224, 224]
    expected by ImageNet-pretrained backbones.
    """
    def __init__(self, modalities: List[str], in_channels: int = 1):
        super().__init__()
        self.stems = nn.ModuleDict({
            m: nn.Sequential(
                nn.Conv2d(in_channels, 3, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(3),
                nn.ReLU(inplace=True),
            )
            for m in modalities
        })

    def forward(self, modality: str, x: torch.Tensor) -> torch.Tensor:
        return self.stems[modality](x)