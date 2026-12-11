import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

class AdaptiveEvidenceFusion(nn.Module):
    """
    Adaptive Evidence-Fusion Forensics (AEFF) Core Module.
    
    Dynamically weights the evidence from 4 forensic branches:
      Branch 1: Spatial Analysis
      Branch 2: Frequency Analysis
      Branch 3: Texture/Residual Analysis
      Branch 4: Learned Deep Representation
      
    For each branch, it computes:
      - Prediction confidence (max softmax probability)
      - Prediction entropy (uncertainty of the branch)
      - Inter-branch disagreement (divergence from consensus)
      - Projected feature representation
      
    An MLP scores each branch's reliability and computes normalized weights:
      w_i = exp(s_i) / sum_j(exp(s_j))
      F_fused = sum_i(w_i * Proj_i(F_i))
    """

    def __init__(
        self,
        spatial_dim: int = 1280,
        freq_dim: int = 256,
        residual_dim: int = 256,
        repr_dim: int = 1280,
        fused_dim: int = 512,
        dropout_rate: float = 0.2
    ):
        super().__init__()
        self.fused_dim = fused_dim

        # Feature projection layers to common dimension
        self.proj_spatial = nn.Linear(spatial_dim, fused_dim)
        self.proj_freq = nn.Linear(freq_dim, fused_dim)
        self.proj_residual = nn.Linear(residual_dim, fused_dim)
        self.proj_repr = nn.Linear(repr_dim, fused_dim)

        # Meta-feature dimension per branch:
        # 1 (confidence) + 1 (entropy) + 1 (disagreement) = 3 scalars per branch
        # 4 branches * 3 = 12 meta-features
        # + compact pooled feature representation (4 * 64 = 256 or similar)
        self.branch_meta_dim = 3
        total_meta_dim = 4 * self.branch_meta_dim

        # Gating / Adaptive Weighting Network
        self.fusion_gate = nn.Sequential(
            nn.Linear(total_meta_dim + 4 * fused_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 4) # 4 branch logits s_1, s_2, s_3, s_4
        )

        # Final Fused Multi-Task Classification Heads
        self.head_auth = nn.Linear(fused_dim, 2)
        self.head_family = nn.Linear(fused_dim, 2)
        self.head_generator = nn.Linear(fused_dim, 7)

    @staticmethod
    def _compute_branch_meta(auth_logits: torch.Tensor, consensus_probs: torch.Tensor):
        """Calculates branch confidence, entropy, and disagreement."""
        probs = F.softmax(auth_logits, dim=-1) # (B, 2)
        # 1. Confidence: max probability
        confidence, _ = torch.max(probs, dim=-1, keepdim=True) # (B, 1)

        # 2. Entropy: -sum(p * log(p + eps))
        eps = 1e-8
        entropy = -torch.sum(probs * torch.log(probs + eps), dim=-1, keepdim=True) # (B, 1)

        # 3. Disagreement: L1 distance from mean ensemble probability
        disagreement = torch.abs(probs[:, 1:2] - consensus_probs[:, 1:2]) # (B, 1)

        return torch.cat([confidence, entropy, disagreement], dim=-1), probs

    def forward(
        self,
        spatial_feats: torch.Tensor,
        spatial_logits: torch.Tensor,
        freq_feats: torch.Tensor,
        freq_logits: torch.Tensor,
        resid_feats: torch.Tensor,
        resid_logits: torch.Tensor,
        repr_feats: torch.Tensor,
        repr_logits: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        
        # 1. Project features into shared subspace
        p_spatial = F.relu(self.proj_spatial(spatial_feats))   # (B, D)
        p_freq = F.relu(self.proj_freq(freq_feats))             # (B, D)
        p_resid = F.relu(self.proj_residual(resid_feats))       # (B, D)
        p_repr = F.relu(self.proj_repr(repr_feats))             # (B, D)

        # 2. Consensus probability across branches for disagreement scoring
        probs_spatial = F.softmax(spatial_logits, dim=-1)
        probs_freq = F.softmax(freq_logits, dim=-1)
        probs_resid = F.softmax(resid_logits, dim=-1)
        probs_repr = F.softmax(repr_logits, dim=-1)
        consensus_probs = (probs_spatial + probs_freq + probs_resid + probs_repr) / 4.0

        # 3. Compute evidence meta-features per branch
        meta_spatial, _ = self._compute_branch_meta(spatial_logits, consensus_probs)
        meta_freq, _    = self._compute_branch_meta(freq_logits, consensus_probs)
        meta_resid, _   = self._compute_branch_meta(resid_logits, consensus_probs)
        meta_repr, _    = self._compute_branch_meta(repr_logits, consensus_probs)

        # 4. Concatenate meta-evidence and projected features
        all_meta = torch.cat([meta_spatial, meta_freq, meta_resid, meta_repr], dim=-1)
        all_feats = torch.cat([p_spatial, p_freq, p_resid, p_repr], dim=-1)
        gate_input = torch.cat([all_meta, all_feats], dim=-1)

        # 5. Predict dynamic reliability scores and softmax weights
        gate_logits = self.fusion_gate(gate_input) # (B, 4)
        weights = F.softmax(gate_logits, dim=-1)    # (B, 4) where sum(w) = 1.0

        # 6. Weighted adaptive evidence fusion
        w_spatial = weights[:, 0:1] # (B, 1)
        w_freq    = weights[:, 1:2]
        w_resid   = weights[:, 2:3]
        w_repr    = weights[:, 3:4]

        fused_representation = (
            w_spatial * p_spatial +
            w_freq    * p_freq +
            w_resid   * p_resid +
            w_repr    * p_repr
        ) # (B, D)

        # 7. Final hierarchical multi-task classification
        auth_logits = self.head_auth(fused_representation)
        family_logits = self.head_family(fused_representation)
        generator_logits = self.head_generator(fused_representation)

        return {
            "fused_features": fused_representation,
            "branch_weights": weights,
            "auth_logits": auth_logits,
            "family_logits": family_logits,
            "generator_logits": generator_logits
        }

