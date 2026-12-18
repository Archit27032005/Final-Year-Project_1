from typing import Dict, List
import torch
import torch.nn as nn

from src.interfaces import DEFAULT_MODALITIES, ModelOutput
from src.models.stems import ModalityStems
from src.models.backbones import DualBranchBackbone
from src.models.cg_maf import TokenLevelCGMAF
from src.models.modality_gate import MaskedModalityGate, apply_modality_dropout
from src.models.decoder import SharedSegmentationDecoder


class UEGF(nn.Module):
    """
    Unified Explainable Gated-Fusion (UEGF) framework.
    Single source of truth: classification, segmentation, and explanation all
    derive from the shared fused representation F(u).
    """
    def __init__(
        self,
        modalities: List[str] = DEFAULT_MODALITIES,
        num_classes: int = 4,
        embed_dim: int = 512,
        in_channels: int = 1,
        modality_drop_prob: float = 0.25,
        pretrained: bool = True,
    ):
        super().__init__()
        self.modalities = list(modalities)
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.modality_drop_prob = modality_drop_prob

        self.stems = ModalityStems(self.modalities, in_channels=in_channels)
        self.backbone = DualBranchBackbone(pretrained=pretrained)
        self.cg_maf = TokenLevelCGMAF(embed_dim=embed_dim)
        self.modality_gate = MaskedModalityGate(embed_dim=embed_dim)
        self.decoder = SharedSegmentationDecoder(embed_dim=embed_dim)

        # Eq. (7): Linear main head (required for Proposition 3 exact decomposition)
        self.classifier = nn.Linear(embed_dim, num_classes)
        # Auxiliary linear heads for Gate-Consistency Loss
        self.aux_head_r = nn.Linear(embed_dim, num_classes)
        self.aux_head_v = nn.Linear(embed_dim, num_classes)

    def forward(
        self, scans: Dict[str, torch.Tensor], avail_mask: torch.Tensor
    ) -> ModelOutput:
        """
        Args:
            scans:      dict mapping modality name -> [B, 1, 224, 224]
            avail_mask: [B, M] binary availability mask aligned with self.modalities
        """
        device = avail_mask.device
        dtype = next(iter(scans.values())).dtype
        B, M = avail_mask.shape
        assert M == len(self.modalities), f"Expected {len(self.modalities)} modalities, got {M}"

        # Ensure any modality missing from `scans` dict is marked unavailable
        present_mask = avail_mask.clone().float()
        for idx, mod in enumerate(self.modalities):
            if mod not in scans:
                present_mask[:, idx] = 0.0

        # Apply modality dropout during training (Section III-D)
        eff_avail = apply_modality_dropout(
            present_mask, self.modality_drop_prob, self.training
        )
        if (eff_avail.sum(dim=1) == 0).any():
            raise ValueError("Every sample must have at least one available modality.")

        # Pre-allocate per-modality containers
        f_list, r_list, v_list = [], [], []
        g_r2v_means, g_v2r_means = [], []
        vit_terms, res_terms = [], []
        skip_shapes = [(64, 112, 112), (256, 56, 56), (512, 28, 28), (1024, 14, 14)]
        per_mod_skips: List[List[torch.Tensor]] = [[] for _ in range(4)]

        for idx, mod in enumerate(self.modalities):
            mod_avail = eff_avail[:, idx]  # [B]

            if (mod in scans) and (mod_avail.sum() > 0):
                # Zero absent rows BEFORE the stem so garbage/NaNs never propagate
                x_raw = scans[mod]
                x_safe = torch.where(
                    mod_avail.bool()[:, None, None, None],
                    x_raw,
                    torch.zeros_like(x_raw),
                )
                x_3ch = self.stems(mod, x_safe)
                res_final, vit_patches, skips = self.backbone(x_3ch)
                out = self.cg_maf(res_final, vit_patches)

                mask_tok = mod_avail[:, None, None].to(out["fused"].dtype)
                f_list.append(out["fused"] * mask_tok)
                r_list.append(out["r_prime"] * mask_tok)
                v_list.append(out["v_prime"] * mask_tok)
                vit_terms.append(out["vit_term"] * mask_tok)
                res_terms.append(out["res_term"] * mask_tok)
                g_r2v_means.append(out["g_r2v"].mean(dim=(1, 2)))  # [B]
                g_v2r_means.append(out["g_v2r"].mean(dim=(1, 2)))  # [B]

                for lvl, s_feat in enumerate(skips):
                    per_mod_skips[lvl].append(
                        s_feat * mod_avail[:, None, None, None].to(s_feat.dtype)
                    )
            else:
                # Modality completely absent for this batch -> skip backbone compute
                zeros_tok = torch.zeros((B, 196, self.embed_dim), device=device, dtype=dtype)
                f_list.append(zeros_tok)
                r_list.append(zeros_tok)
                v_list.append(zeros_tok)
                vit_terms.append(zeros_tok)
                res_terms.append(zeros_tok)
                g_r2v_means.append(torch.zeros(B, device=device, dtype=dtype))
                g_v2r_means.append(torch.zeros(B, device=device, dtype=dtype))
                for lvl, (c, h, w) in enumerate(skip_shapes):
                    per_mod_skips[lvl].append(
                        torch.zeros((B, c, h, w), device=device, dtype=dtype)
                    )

        # Stack along modality dim M
        f_stack = torch.stack(f_list, dim=1)          # [B, M, 196, 512]
        r_stack = torch.stack(r_list, dim=1)          # [B, M, 196, 512]
        v_stack = torch.stack(v_list, dim=1)          # [B, M, 196, 512]
        vit_stack = torch.stack(vit_terms, dim=1)     # [B, M, 196, 512]
        res_stack = torch.stack(res_terms, dim=1)     # [B, M, 196, 512]

        # Eq. (5)-(6): Masked modality gating
        fused_tokens, alpha = self.modality_gate(f_stack, eff_avail)  # [B, 196, 512], [B, M]
        fused_map = fused_tokens.transpose(1, 2).reshape(B, self.embed_dim, 14, 14)

        # Eq. (7): Main linear head + modality-weighted auxiliary branch heads
        f_pool = fused_tokens.mean(dim=1)  # [B, 512]
        logits = self.classifier(f_pool)

        r_pool = torch.einsum("bm,bmnd->bnd", alpha, r_stack).mean(dim=1)
        v_pool = torch.einsum("bm,bmnd->bnd", alpha, v_stack).mean(dim=1)
        aux_logits_r = self.aux_head_r(r_pool)
        aux_logits_v = self.aux_head_v(v_pool)

        # Mean gate scalars over available modalities, locations, and channels (Eq. 9)
        denom = eff_avail.sum(dim=1).clamp(min=1.0)
        mean_gate_r2v = (torch.stack(g_r2v_means, dim=1) * eff_avail).sum(dim=1) / denom
        mean_gate_v2r = (torch.stack(g_v2r_means, dim=1) * eff_avail).sum(dim=1) / denom

        # Eq. (8): Modality-weighted ResNet skip connections -> U-Net decoder
        weighted_skips = [
            torch.einsum("bm,bmchw->bchw", alpha, torch.stack(per_mod_skips[lvl], dim=1))
            for lvl in range(4)
        ]
        mask_logits = self.decoder(fused_map, weighted_skips)
        pred_mask = torch.sigmoid(mask_logits)

        return {
            "logits": logits,
            "aux_logits_r": aux_logits_r,
            "aux_logits_v": aux_logits_v,
            "fused_map": fused_map,
            "modality_weights": alpha,
            "mean_gate_r2v": mean_gate_r2v,
            "mean_gate_v2r": mean_gate_v2r,
            "mask_logits": mask_logits,
            "pred_mask": pred_mask,
            "branch_terms": {
                "vit_term": vit_stack,  # [B, M, 196, 512]
                "res_term": res_stack,  # [B, M, 196, 512]
            },
        }