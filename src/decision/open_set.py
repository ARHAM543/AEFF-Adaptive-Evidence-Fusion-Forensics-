import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional

GENERATOR_NAMES = ["ProGAN", "R3GAN", "StyleGAN-XL", "SD1.4", "FLUX", "Midjourney", "SD3"]

class OpenSetDetector:
    """
    Open-Set Forensic Generator Recognition.
    
    Identifies whether a synthetic image originates from one of the 7 known generators 
    or an unfamiliar/unseen generative architecture.
    
    Uses:
      1. Maximum Softmax Probability (MSP): low confidence suggests unknown origin.
      2. Prediction Entropy: high entropy indicates confusion across known generators.
      3. Prototype Cosine Distance: distance from known class centroid in embedding space.
    """

    def __init__(
        self,
        msp_threshold: float = 0.50,
        entropy_threshold: float = 1.30,
        distance_threshold: float = 0.65
    ):
        self.msp_threshold = msp_threshold
        self.entropy_threshold = entropy_threshold
        self.distance_threshold = distance_threshold
        self.class_prototypes = None # Shape: (7, D)

    def set_prototypes(self, prototypes: torch.Tensor):
        """Set normalized prototype embeddings for the 7 known generators."""
        self.class_prototypes = F.normalize(prototypes, p=2, dim=-1)

    def evaluate_sample(
        self,
        features: torch.Tensor,
        generator_logits: torch.Tensor
    ) -> Dict[str, Any]:
        """
        Evaluates a single sample or batch for open-set detection.
        
        Args:
            features: (D,) or (B, D) feature embeddings
            generator_logits: (7,) or (B, 7) generator classification logits
        """
        if generator_logits.dim() == 1:
            generator_logits = generator_logits.unsqueeze(0)
            features = features.unsqueeze(0)

        probs = F.softmax(generator_logits, dim=-1)
        max_prob, pred_idx = torch.max(probs, dim=-1)

        # Entropy: -sum(p * log(p + eps))
        eps = 1e-8
        entropy = -torch.sum(probs * torch.log(probs + eps), dim=-1)

        # Minimum Cosine Distance to known prototypes
        if self.class_prototypes is not None:
            norm_feats = F.normalize(features, p=2, dim=-1)
            # cosine similarity: (B, 7)
            cos_sim = torch.mm(norm_feats, self.class_prototypes.t())
            cos_dist = 1.0 - cos_sim
            min_dist, _ = torch.min(cos_dist, dim=-1)
        else:
            min_dist = torch.zeros_like(max_prob)

        # Open-set condition:
        # Low MSP OR high entropy OR large prototype distance
        is_unseen = (
            (max_prob < self.msp_threshold) |
            (entropy > self.entropy_threshold) |
            (min_dist > self.distance_threshold)
        )

        results = []
        for i in range(len(is_unseen)):
            pred_id = pred_idx[i].item()
            known_name = GENERATOR_NAMES[pred_id]
            unseen_flag = bool(is_unseen[i].item())

            results.append({
                "is_unseen": unseen_flag,
                "status": "Unseen generator suspected" if unseen_flag else "Known generator identified",
                "assigned_generator": "Unknown" if unseen_flag else known_name,
                "closest_generator": known_name,
                "msp_confidence": round(float(max_prob[i].item()), 4),
                "entropy": round(float(entropy[i].item()), 4),
                "prototype_distance": round(float(min_dist[i].item()), 4),
                "generator_probabilities": {
                    name: round(float(probs[i, idx].item()), 4)
                    for idx, name in enumerate(GENERATOR_NAMES)
                }
            })

        return results[0] if len(results) == 1 else results

