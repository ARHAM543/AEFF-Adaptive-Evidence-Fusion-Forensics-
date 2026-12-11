import torch
import torch.nn as nn
from typing import Dict, Tuple

class MultiTaskForensicHead(nn.Module):
    """
    Standardized multi-task forensic head for all AEFF branches.
    Provides:
      - Authenticity (Real vs Synthetic: 2 classes)
      - Family (GAN vs Diffusion: 2 classes)
      - Generator Attribution (ProGAN, R3GAN, StyleGAN-XL, SD1.4, FLUX, Midjourney, SD3: 7 classes)
    """

    def __init__(self, in_features: int, dropout_rate: float = 0.2):
        super().__init__()
        self.in_features = in_features
        
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc_auth = nn.Linear(in_features, 2)
        self.fc_family = nn.Linear(in_features, 2)
        self.fc_generator = nn.Linear(in_features, 7)

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.dropout(features)
        auth_logits = self.fc_auth(x)
        family_logits = self.fc_family(x)
        generator_logits = self.fc_generator(x)
        return auth_logits, family_logits, generator_logits


class MaskedMultiTaskLoss(nn.Module):
    """
    Multi-task loss function for AEFF branches:
      L = lambda_auth * L_auth + lambda_family * L_family + lambda_gen * L_gen
    
    Crucial Design Detail:
      Real images have label_idx = 0 and family_idx = -1, generator_idx = -1.
      CrossEntropyLoss with ignore_index=-1 automatically masks out family & generator 
      losses on real images, ensuring real images are never forced into a synthetic generator class.
    """

    def __init__(
        self,
        lambda_auth: float = 1.0,
        lambda_family: float = 0.5,
        lambda_generator: float = 0.5
    ):
        super().__init__()
        self.lambda_auth = lambda_auth
        self.lambda_family = lambda_family
        self.lambda_generator = lambda_generator

        self.auth_criterion = nn.CrossEntropyLoss()
        self.family_criterion = nn.CrossEntropyLoss(ignore_index=-1)
        self.gen_criterion = nn.CrossEntropyLoss(ignore_index=-1)

    def forward(
        self,
        auth_logits: torch.Tensor,
        family_logits: torch.Tensor,
        gen_logits: torch.Tensor,
        auth_targets: torch.Tensor,
        family_targets: torch.Tensor,
        gen_targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_auth = self.auth_criterion(auth_logits, auth_targets)
        
        # Calculate masked losses
        has_fakes = (auth_targets == 1).any()
        if has_fakes:
            loss_family = self.family_criterion(family_logits, family_targets)
            loss_gen = self.gen_criterion(gen_logits, gen_targets)
        else:
            loss_family = torch.tensor(0.0, device=auth_logits.device)
            loss_gen = torch.tensor(0.0, device=auth_logits.device)

        total_loss = (
            self.lambda_auth * loss_auth +
            self.lambda_family * loss_family +
            self.lambda_generator * loss_gen
        )

        loss_dict = {
            "loss_total": total_loss.item(),
            "loss_auth": loss_auth.item(),
            "loss_family": loss_family.item() if has_fakes else 0.0,
            "loss_generator": loss_gen.item() if has_fakes else 0.0
        }

        return total_loss, loss_dict

