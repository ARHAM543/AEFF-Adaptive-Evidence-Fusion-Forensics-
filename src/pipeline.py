import torch
import torch.nn as nn
from PIL import Image
from pathlib import Path
from typing import Dict, Any, Optional

from data.preprocessing import (
    load_image_rgb,
    get_base_transforms,
    normalize_spatial_tensor,
    compute_frequency_spectrum,
    compute_residual_map
)
from branches.spatial_branch import SpatialBranch
from branches.frequency_branch import FrequencyBranch
from branches.residual_branch import ResidualBranch
from branches.representation_branch import RepresentationBranch
from fusion.adaptive_fusion import AdaptiveEvidenceFusion
from decision.open_set import OpenSetDetector
from decision.uncertainty import UncertaintyCalibrator
from decision.hierarchical_engine import HierarchicalForensicEngine

class AEFFPipeline(nn.Module):
    """
    Unified Adaptive Evidence-Fusion Forensics (AEFF) Pipeline.
    
    Provides complete end-to-end inference from an uploaded image to the structured forensic report.
    """

    def __init__(
        self,
        checkpoint_dir: Optional[str] = None,
        device: Optional[torch.device] = None
    ):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Initialize the 4 Forensic Branches
        self.spatial_branch = SpatialBranch(pretrained=False).to(self.device)
        self.frequency_branch = FrequencyBranch().to(self.device)
        self.residual_branch = ResidualBranch().to(self.device)
        self.representation_branch = RepresentationBranch(pretrained=False).to(self.device)

        # Initialize Adaptive Evidence Fusion Network
        self.fusion_model = AdaptiveEvidenceFusion().to(self.device)

        # Initialize Decision Engine
        self.open_set_detector = OpenSetDetector()
        self.uncertainty_calibrator = UncertaintyCalibrator()
        self.decision_engine = HierarchicalForensicEngine(
            open_set_detector=self.open_set_detector,
            uncertainty_calibrator=self.uncertainty_calibrator
        )

        # Base preprocessing transforms
        self.base_transforms = get_base_transforms(is_train=False)

        if checkpoint_dir is not None:
            self.load_checkpoints(Path(checkpoint_dir))

        self.eval()

    def load_checkpoints(self, checkpoint_path: Path):
        """Loads trained model weights if available."""
        ckpt_spatial = checkpoint_path / "spatial_best.pth"
        if ckpt_spatial.exists():
            self.spatial_branch.load_state_dict(torch.load(ckpt_spatial, map_location=self.device))

        ckpt_freq = checkpoint_path / "frequency_best.pth"
        if ckpt_freq.exists():
            self.frequency_branch.load_state_dict(torch.load(ckpt_freq, map_location=self.device))

        ckpt_res = checkpoint_path / "residual_best.pth"
        if ckpt_res.exists():
            self.residual_branch.load_state_dict(torch.load(ckpt_res, map_location=self.device))

        ckpt_repr = checkpoint_path / "representation_best.pth"
        if ckpt_repr.exists():
            self.representation_branch.load_state_dict(torch.load(ckpt_repr, map_location=self.device))

        ckpt_fusion = checkpoint_path / "aeff_fusion_best.pth"
        if ckpt_fusion.exists():
            self.fusion_model.load_state_dict(torch.load(ckpt_fusion, map_location=self.device))

    @torch.no_grad()
    def analyze_image(self, image_input: Any) -> Dict[str, Any]:
        """
        Analyzes an input image (filepath or PIL Image) and returns the full structured forensic report.
        """
        if isinstance(image_input, (str, Path)):
            pil_img = load_image_rgb(str(image_input))
        elif isinstance(image_input, Image.Image):
            pil_img = image_input.convert("RGB")
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        # 1. Forensic Preprocessing
        unnorm_tensor = self.base_transforms(pil_img).to(self.device) # (3, 224, 224)
        spatial_tensor = normalize_spatial_tensor(unnorm_tensor).unsqueeze(0) # (1, 3, 224, 224)
        freq_tensor = compute_frequency_spectrum(unnorm_tensor).unsqueeze(0)   # (1, 1, 224, 224)
        resid_tensor = compute_residual_map(unnorm_tensor).unsqueeze(0)       # (1, 3, 224, 224)

        # 2. Branch Inferences
        out_spatial = self.spatial_branch(spatial_tensor)
        out_freq = self.frequency_branch(freq_tensor)
        out_resid = self.residual_branch(resid_tensor)
        out_repr = self.representation_branch(spatial_tensor)

        branch_preds = {
            "spatial": out_spatial,
            "frequency": out_freq,
            "residual": out_resid,
            "representation": out_repr
        }

        # 3. Adaptive Evidence Fusion
        fused_outputs = self.fusion_model(
            spatial_feats=out_spatial["features"],
            spatial_logits=out_spatial["auth_logits"],
            freq_feats=out_freq["features"],
            freq_logits=out_freq["auth_logits"],
            resid_feats=out_resid["features"],
            resid_logits=out_resid["auth_logits"],
            repr_feats=out_repr["features"],
            repr_logits=out_repr["auth_logits"]
        )

        # 4. Hierarchical Decision Assessment
        report = self.decision_engine.generate_forensic_report(fused_outputs, branch_preds)

        # Attach visual artifact representations
        report["visual_artifacts"] = {
            "pil_image": pil_img,
            "freq_spectrum": freq_tensor.squeeze().cpu().numpy(),
            "residual_map": resid_tensor.squeeze().permute(1, 2, 0).cpu().numpy()
        }

        return report

