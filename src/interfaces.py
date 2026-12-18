"""
Shared Data <-> Model contract for UEGF.
Dev 1 (Data) must yield batches matching BatchContract.
Dev 2 (Training) & Dev 3 (XAI/Reporting) consume ModelOutput.
"""
from typing import Dict, List, TypedDict
import torch

CLASS_NAMES: List[str] = ["glioma", "meningioma", "pituitary", "no_tumor"]
DEFAULT_MODALITIES: List[str] = ["mri", "ct", "pet"]


class BatchContract(TypedDict):
    """Exact dictionary returned by Dev 1's DataLoader."""
    # Map from modality name (e.g. "mri") -> float32 tensor [B, 1, 224, 224]
    scans: Dict[str, torch.Tensor]
    # Binary availability vector [B, M] aligned with model.modalities (1=present, 0=absent)
    avail_mask: torch.Tensor
    # Integer class index [B] in {0, 1, 2, 3} following CLASS_NAMES
    label: torch.Tensor
    # Binary tumor mask [B, 1, 224, 224] with values in {0.0, 1.0} (all zeros if unavailable)
    seg_mask: torch.Tensor
    # Mask supervision flag s in {0, 1} of shape [B] (1=has ground-truth mask, 0=no mask)
    has_mask: torch.Tensor
    # Patient/subject ID strings of length B (used to verify zero data leakage)
    subject_id: List[str]


class ModelOutput(TypedDict):
    """Exact dictionary returned by UEGF.forward()."""
    logits: torch.Tensor            # [B, num_classes] main linear head z
    aux_logits_r: torch.Tensor      # [B, num_classes] ResNet branch aux head z_r
    aux_logits_v: torch.Tensor      # [B, num_classes] ViT branch aux head z_v
    fused_map: torch.Tensor         # [B, 512, 14, 14] shared fused spatial map F(u)
    modality_weights: torch.Tensor  # [B, M] masked softmax weights alpha_m
    mean_gate_r2v: torch.Tensor     # [B] per-sample mean of g^{r->v} over available modalities
    mean_gate_v2r: torch.Tensor     # [B] per-sample mean of g^{v->r} over available modalities
    mask_logits: torch.Tensor       # [B, 1, 224, 224] raw decoder logits (use with BCEWithLogits)
    pred_mask: torch.Tensor         # [B, 1, 224, 224] sigmoid(mask_logits) = M_hat
    # Cached branch terms for Proposition 3 exact decomposition (kept lightweight)
    branch_terms: Dict[str, torch.Tensor]