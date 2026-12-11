import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from branches.base_head import MultiTaskForensicHead

class SpatialBranch(nn.Module):
    """
    Branch 1: Spatial Forensic Analysis
    Extracts structural, semantic, and spatial edge artifacts using EfficientNet-B0.
    Input: RGB Image Tensor (B, 3, 224, 224)
    Output: 1280-dim feature vector and multi-task prediction logits.
    """

    def __init__(self, pretrained: bool = True, feature_dim: int = 1280, dropout_rate: float = 0.2):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights)

        self.features = backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = feature_dim

        self.head = MultiTaskForensicHead(in_features=feature_dim, dropout_rate=dropout_rate)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.features(x)
        feat_vec = self.avgpool(feat_map)
        feat_vec = torch.flatten(feat_vec, 1)
        return feat_vec

    def forward(self, x: torch.Tensor):
        feats = self.extract_features(x)
        auth_logits, family_logits, gen_logits = self.head(feats)
        return {
            "features": feats,
            "auth_logits": auth_logits,
            "family_logits": family_logits,
            "generator_logits": gen_logits
        }

