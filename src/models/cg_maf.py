import math
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenLevelCGMAF(nn.Module):
    """
    Token-level Cross-Gated Multi-Path Attention Fusion (Equations 1-4).
    Operates on the 14x14 grid (N=196 locations) with shared embedding width d=512.
    """
    def __init__(self, resnet_dim: int = 2048, vit_dim: int = 768, embed_dim: int = 512):
        super().__init__()
        self.embed_dim = embed_dim
        self.scale = 1.0 / math.sqrt(embed_dim)

        # Eq. (1): Per-location linear projections
        self.proj_r = nn.Linear(resnet_dim, embed_dim)
        self.proj_v = nn.Linear(vit_dim, embed_dim)

        # Eq. (2)-(3): Cross-gating linear layers
        self.gate_rv = nn.Linear(embed_dim, embed_dim)
        self.gate_vr = nn.Linear(embed_dim, embed_dim)

    def forward(
        self, res_final: torch.Tensor, vit_patches: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        # Upsample ResNet [B, 2048, 7, 7] -> [B, 2048, 14, 14] -> [B, 196, 2048]
        res_up = F.interpolate(
            res_final, size=(14, 14), mode="bilinear", align_corners=False
        )
        res_tokens = res_up.flatten(2).transpose(1, 2)  # [B, 196, 2048]

        # Eq. (1)
        r_prime = self.proj_r(res_tokens)   # [B, 196, 512]
        v_prime = self.proj_v(vit_patches)  # [B, 196, 512]

        # Eq. (2): ResNet context read by ViT queries -> scales ViT features
        attn_r = F.softmax(
            torch.bmm(v_prime, r_prime.transpose(1, 2)) * self.scale, dim=-1
        )
        c_r = torch.bmm(attn_r, r_prime)
        g_r2v = torch.sigmoid(self.gate_rv(c_r))  # [B, 196, 512]

        # Eq. (3): ViT context read by ResNet queries -> scales ResNet features
        attn_v = F.softmax(
            torch.bmm(r_prime, v_prime.transpose(1, 2)) * self.scale, dim=-1
        )
        c_v = torch.bmm(attn_v, v_prime)
        g_v2r = torch.sigmoid(self.gate_vr(c_v))  # [B, 196, 512]

        # Eq. (4): Element-wise gated fusion
        vit_term = g_r2v * v_prime
        res_term = g_v2r * r_prime
        fused = vit_term + res_term  # [B, 196, 512]

        return {
            "fused": fused,
            "r_prime": r_prime,
            "v_prime": v_prime,
            "g_r2v": g_r2v,
            "g_v2r": g_v2r,
            "vit_term": vit_term,
            "res_term": res_term,
        }