import torch
import torch.nn as nn
from branches.base_head import MultiTaskForensicHead

class ResidualBranch(nn.Module):
    """
    Branch 3: Texture and Residual Forensic Analysis
    Examines sensor noise patterns, high-frequency residuals, and microscopic generative textures.
    Input: Spatial High-Pass / Laplacian Residual Map (B, 3, 224, 224)
    Output: 256-dim feature vector and multi-task prediction logits.
    """

    def __init__(self, in_channels: int = 3, feature_dim: int = 256, dropout_rate: float = 0.2):
        super().__init__()
        self.feature_dim = feature_dim

        self.conv_net = nn.Sequential(
            # Block 1: 224x224 -> 112x112
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2: 112x112 -> 56x56
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: 56x56 -> 28x28
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 4: 28x28 -> 14x14
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 5: 14x14 -> 1x1
            nn.Conv2d(256, feature_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(feature_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.head = MultiTaskForensicHead(in_features=feature_dim, dropout_rate=dropout_rate)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.conv_net(x)
        feat_vec = torch.flatten(feat_map, 1)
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

