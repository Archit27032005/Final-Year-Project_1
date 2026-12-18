from typing import List, Tuple
import torch
import torch.nn as nn
import timm


class DualBranchBackbone(nn.Module):
    """
    Shared ResNet-50 (local texture + U-Net skip features) and ViT-Base/16
    (global patch tokens on a 14x14 grid).
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        # ResNet-50 multi-scale outputs for 224x224 input:
        # idx 0: [B,   64, 112, 112]
        # idx 1: [B,  256,  56,  56]
        # idx 2: [B,  512,  28,  28]
        # idx 3: [B, 1024,  14,  14]
        # idx 4: [B, 2048,   7,   7]
        self.resnet = timm.create_model(
            "resnet50",
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3, 4),
        )
        # ViT-Base/16 outputting patch tokens [B, 196, 768] (CLS token excluded)
        self.vit = timm.create_model(
            "vit_base_patch16_224",
            pretrained=pretrained,
            num_classes=0,
        )
        self.num_prefix_tokens = getattr(self.vit, "num_prefix_tokens", 1)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        res_feats = self.resnet(x)
        skips = res_feats[:4]     # stages 0..3 for U-Net decoder
        res_final = res_feats[4]  # [B, 2048, 7, 7]

        vit_all = self.vit.forward_features(x)  # [B, 197, 768]
        vit_patches = vit_all[:, self.num_prefix_tokens :, :]  # [B, 196, 768]

        return res_final, vit_patches, skips