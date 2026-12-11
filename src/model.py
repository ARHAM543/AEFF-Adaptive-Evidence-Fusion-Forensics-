import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


class DetectorModel(nn.Module):
    """
    EfficientNet-B0 backbone with custom binary classification head (Real vs Fake).
    Used identically for both GANDetector and DiffusionDetector.
    """
    def __init__(self, num_classes: int = 2, pretrained: bool = True, model_name: str = "Detector"):
        super().__init__()
        self.model_name = model_name
        
        # Load ImageNet pretrained backbone
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)
        
        # EfficientNet-B0 has 1280 in_features in classifier
        in_features = self.backbone.classifier[1].in_features
        
        # Replace classification head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def get_gan_detector(pretrained: bool = True) -> DetectorModel:
    return DetectorModel(num_classes=2, pretrained=pretrained, model_name="GANDetector")


def get_diffusion_detector(pretrained: bool = True) -> DetectorModel:
    return DetectorModel(num_classes=2, pretrained=pretrained, model_name="DiffusionDetector")
