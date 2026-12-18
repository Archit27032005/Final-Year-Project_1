from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_modality_dropout(
    avail_mask: torch.Tensor, drop_prob: float, training: bool
) -> torch.Tensor:
    """
    Independently drops each available modality with probability `drop_prob`.
    Guarantees at least one available modality remains per sample.
    """
    if (not training) or drop_prob <= 0.0:
        return avail_mask

    keep_draw = (torch.rand_like(avail_mask.float()) >= drop_prob).float()
    dropped = avail_mask.float() * keep_draw

    # If a sample had all modalities dropped, keep its original availability mask
    empty_rows = (dropped.sum(dim=1, keepdim=True) == 0)
    return torch.where(empty_rows, avail_mask.float(), dropped)


class MaskedModalityGate(nn.Module):
    """
    Masked softmax modality fusion (Equations 5-6, Proposition 1).
    """
    def __init__(self, embed_dim: int = 512):
        super().__init__()
        self.scorer = nn.Linear(embed_dim, 1, bias=False)  # learnable w_mu

    def forward(
        self, f_stack: torch.Tensor, avail_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            f_stack:    [B, M, N, d] per-modality CG-MAF token features
            avail_mask: [B, M] binary availability mask (at least one 1 per row)
        Returns:
            fused_tokens: [B, N, d] convex combination F(u)
            alpha:        [B, M] modality weights (strictly 0 for absent modalities)
        """
        avail_bool = avail_mask.bool()
        # Zero absent slots before pooling so absent inputs never leak
        safe_f = f_stack * avail_bool[:, :, None, None].to(f_stack.dtype)

        # Eq. (5): Spatial average pool -> linear score -> masked softmax
        f_bar = safe_f.mean(dim=2)                        # [B, M, d]
        scores = self.scorer(f_bar).squeeze(-1)           # [B, M]
        scores = scores.masked_fill(~avail_bool, float("-inf"))
        alpha = F.softmax(scores, dim=-1)                 # [B, M]
        alpha = alpha * avail_bool.to(alpha.dtype)        # enforce exact 0.0

        # Eq. (6): Convex combination
        fused_tokens = torch.einsum("bm,bmnd->bnd", alpha, safe_f)
        return fused_tokens, alpha