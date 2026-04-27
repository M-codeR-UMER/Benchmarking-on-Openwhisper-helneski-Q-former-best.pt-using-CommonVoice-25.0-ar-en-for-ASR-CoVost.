"""
Loss Functions — Final Training

Stage 1 losses (STC, STM, LM) are computed inside the model forward().
This module provides utility losses and metrics for monitoring.
"""

import torch
import torch.nn.functional as F
from typing import Dict


def compute_stc_loss(
    speech_feats: torch.Tensor,
    text_feat: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """
    Speech-Text Contrastive loss (InfoNCE with max-sim over queries).

    This is a standalone version; the main computation happens in the model
    forward. Provided here for reference and potential reuse.

    Args:
        speech_feats: [B, Q, D] normalised speech query features
        text_feat:    [B, D] normalised text CLS features
        temperature:  scalar (learnable)
    Returns:
        loss: scalar
    """
    B = speech_feats.size(0)
    device = speech_feats.device

    # Cross-batch similarity: [B_speech, B_text, Q]
    sim_q2t_all = torch.einsum("bqd,cd->bcq", speech_feats, text_feat)
    sim_s2t, _ = sim_q2t_all.max(dim=-1)  # [B, B]
    sim_s2t = sim_s2t / temperature

    sim_t2q_all = torch.einsum("cd,bqd->cbq", text_feat, speech_feats)
    sim_t2s, _ = sim_t2q_all.max(dim=-1)  # [B, B]
    sim_t2s = sim_t2s / temperature

    targets = torch.arange(B, device=device)
    loss = (
        F.cross_entropy(sim_s2t, targets, label_smoothing=0.1) +
        F.cross_entropy(sim_t2s, targets, label_smoothing=0.1)
    ) / 2
    return loss


def compute_stm_loss(
    stm_logits: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Speech-Text Matching loss (binary classification on triplets).

    Args:
        stm_logits: [3B, 2] — logits from stm_head
        batch_size:  B
        device:      torch device
    Returns:
        loss: scalar
    """
    labels = torch.cat([
        torch.ones(batch_size, dtype=torch.long, device=device),
        torch.zeros(2 * batch_size, dtype=torch.long, device=device),
    ])
    return F.cross_entropy(stm_logits, labels)


def compute_lm_loss(
    lm_output,
) -> torch.Tensor:
    """Extract LM loss from Q-Former decoder output (already computed by HF)."""
    return lm_output.loss


# ══════════════════════════════════════════════════════════════════════
# Monitoring Metrics
# ══════════════════════════════════════════════════════════════════════

def compute_alignment_metrics(
    speech_feats: torch.Tensor,
    text_feat: torch.Tensor,
) -> Dict[str, float]:
    """
    Compute speech-text alignment quality metrics for monitoring.

    Args:
        speech_feats: [B, Q, D] (normalised)
        text_feat:    [B, D] (normalised)
    Returns:
        dict of metric_name → float
    """
    # Cross-batch similarity via max-query
    sim_q2t_all = torch.einsum("bqd,cd->bcq", speech_feats, text_feat)
    sim_s2t, _ = sim_q2t_all.max(dim=-1)  # [B, B]

    diag = sim_s2t.diag()
    mask = ~torch.eye(sim_s2t.size(0), dtype=torch.bool, device=sim_s2t.device)
    off_diag = sim_s2t[mask]

    return {
        "match_sim_mean": diag.mean().item(),
        "match_sim_min": diag.min().item(),
        "mismatch_sim_mean": off_diag.mean().item(),
        "margin": (diag.mean() - off_diag.mean()).item(),
    }
