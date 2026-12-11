import torch
import torch.nn.functional as F
from typing import Dict, Any, List

class UncertaintyCalibrator:
    """
    Forensic Confidence Calibration & Uncertainty Estimation.
    
    Combines:
      - Calibrated Softmax Probabilities (Temperature Scaling)
      - Predictive Shannon Entropy
      - Branch Disagreement Variance across the 4 forensic branches
    """

    def __init__(self, temperature: float = 1.25):
        self.temperature = max(0.1, temperature)

    def calibrate_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Applies temperature scaling to prevent overconfident neural network predictions."""
        return logits / self.temperature

    def estimate_uncertainty(
        self,
        auth_logits: torch.Tensor,
        branch_auth_probs: List[torch.Tensor]
    ) -> Dict[str, Any]:
        """
        Estimates total forensic uncertainty.
        
        Args:
            auth_logits: (B, 2) fused authenticity logits
            branch_auth_probs: List of 4 probability tensors (B, 2) from each branch
        """
        calibrated_logits = self.calibrate_logits(auth_logits)
        calibrated_probs = F.softmax(calibrated_logits, dim=-1) # (B, 2)

        p_synthetic = calibrated_probs[:, 1]
        p_real = calibrated_probs[:, 0]

        # 1. Predictive Entropy: H(p) = - sum(p * log(p))
        eps = 1e-8
        entropy = -(p_real * torch.log(p_real + eps) + p_synthetic * torch.log(p_synthetic + eps)) # (B,)
        norm_entropy = entropy / 0.693147 # Normalize by ln(2) so it's in [0, 1]

        # 2. Branch Disagreement Variance:
        # Variance of synthetic probabilities across the 4 branches
        stacked_probs = torch.stack([bp[:, 1] for bp in branch_auth_probs], dim=0) # (4, B)
        branch_variance = torch.var(stacked_probs, dim=0, unbiased=False) # (B,)
        # Max possible variance of 4 points in [0, 1] is 0.25 -> scale to [0, 1]
        norm_disagreement = torch.clamp(branch_variance / 0.25, 0.0, 1.0)

        # 3. Overall Uncertainty Score = 0.5 * entropy + 0.5 * branch_disagreement
        uncertainty_score = 0.5 * norm_entropy + 0.5 * norm_disagreement

        results = []
        for i in range(len(uncertainty_score)):
            u_val = float(uncertainty_score[i].item())
            if u_val < 0.25:
                level = "Low"
                desc = "High confidence – strong consensus among all forensic branches."
            elif u_val < 0.60:
                level = "Moderate"
                desc = "Moderate uncertainty – minor disagreement between forensic branches."
            else:
                level = "High"
                desc = "High uncertainty – severe branch divergence or borderline artifact traces."

            results.append({
                "uncertainty_score": round(u_val, 4),
                "uncertainty_level": level,
                "description": desc,
                "calibrated_p_real": round(float(p_real[i].item()), 4),
                "calibrated_p_synthetic": round(float(p_synthetic[i].item()), 4),
                "entropy": round(float(norm_entropy[i].item()), 4),
                "branch_disagreement": round(float(norm_disagreement[i].item()), 4)
            })

        return results[0] if len(results) == 1 else results

