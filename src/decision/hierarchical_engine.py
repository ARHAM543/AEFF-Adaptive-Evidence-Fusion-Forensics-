import torch
import torch.nn.functional as F
from typing import Dict, Any, List
from decision.open_set import OpenSetDetector, GENERATOR_NAMES
from decision.uncertainty import UncertaintyCalibrator

class HierarchicalForensicEngine:
    """
    AEFF 6-Stage Hierarchical Forensic Decision Pipeline.
    
    Transforms raw multi-branch fused neural predictions into a structured forensic assessment.
    """

    def __init__(
        self,
        open_set_detector: OpenSetDetector,
        uncertainty_calibrator: UncertaintyCalibrator
    ):
        self.open_set_detector = open_set_detector
        self.calibrator = uncertainty_calibrator

    def generate_forensic_report(
        self,
        fused_outputs: Dict[str, torch.Tensor],
        branch_predictions: Dict[str, Dict[str, torch.Tensor]]
    ) -> Dict[str, Any]:
        """
        Executes the hierarchical decision pipeline on fused outputs.
        """
        auth_logits = fused_outputs["auth_logits"]
        family_logits = fused_outputs["family_logits"]
        gen_logits = fused_outputs["generator_logits"]
        fused_feats = fused_outputs["fused_features"]
        branch_weights = fused_outputs["branch_weights"] # (1, 4)

        # Stage 5: Calibrated Probabilities & Uncertainty
        branch_auth_probs = [
            F.softmax(branch_predictions[b]["auth_logits"], dim=-1)
            for b in ["spatial", "frequency", "residual", "representation"]
        ]
        uncertainty_info = self.calibrator.estimate_uncertainty(auth_logits, branch_auth_probs)
        p_real = uncertainty_info["calibrated_p_real"]
        p_synth = uncertainty_info["calibrated_p_synthetic"]

        # Stage 1: Authenticity Detection
        is_synthetic = p_synth >= 0.50
        auth_verdict = "Synthetic" if is_synthetic else "Real"
        auth_confidence = p_synth if is_synthetic else p_real

        # Stage 2: Family Classification (only applicable if synthetic)
        family_verdict = "N/A (Real Image)"
        family_probs_dict = {}
        if is_synthetic:
            fam_probs = F.softmax(family_logits, dim=-1)
            p_gan = round(float(fam_probs[0, 0].item()), 4)
            p_diff = round(float(fam_probs[0, 1].item()), 4)
            family_probs_dict = {"GAN": p_gan, "Diffusion": p_diff}
            family_verdict = "GAN" if p_gan > p_diff else "Diffusion"

        # Stage 3 & 4: Generator Attribution & Open-Set Detection
        gen_verdict = "N/A (Real Image)"
        open_set_info = None
        if is_synthetic:
            open_set_info = self.open_set_detector.evaluate_sample(fused_feats, gen_logits)
            gen_verdict = open_set_info["assigned_generator"]

        # Branch-wise evidence breakdown
        branch_names = ["spatial", "frequency", "residual", "representation"]
        w_vals = branch_weights[0].tolist()
        branch_evidence = {}
        for idx, b in enumerate(branch_names):
            b_probs = branch_auth_probs[idx][0].tolist()
            b_synth_p = b_probs[1]
            b_verdict = "Synthetic" if b_synth_p >= 0.5 else "Real"
            branch_evidence[b] = {
                "verdict": b_verdict,
                "synthetic_probability": round(b_synth_p, 4),
                "learned_weight": round(w_vals[idx], 4)
            }

        # Final assessment narrative
        if not is_synthetic:
            final_assessment = (
                f"The image exhibits natural sensor noise, coherent spatial structures, "
                f"and absence of generative spectral fingerprints. Classified as REAL "
                f"with {round(auth_confidence * 100, 1)}% confidence."
            )
        else:
            if open_set_info and open_set_info["is_unseen"]:
                final_assessment = (
                    f"The image displays synthetic generative artifacts consistent with the {family_verdict} family. "
                    f"However, open-set analysis flags an UNFAMILIAR/UNSEEN generator "
                    f"(MSP: {open_set_info['msp_confidence']}, entropy: {open_set_info['entropy']}). "
                    f"Closest known profile resembles {open_set_info['closest_generator']}."
                )
            else:
                final_assessment = (
                    f"The image appears synthetic with high-confidence evidence from the {family_verdict} family. "
                    f"Forensic attribution links the synthesis signature to {gen_verdict}."
                )

        return {
            "authenticity": {
                "verdict": auth_verdict,
                "confidence": round(auth_confidence, 4),
                "p_real": p_real,
                "p_synthetic": p_synth
            },
            "family": {
                "verdict": family_verdict,
                "probabilities": family_probs_dict
            },
            "generator_attribution": {
                "verdict": gen_verdict,
                "open_set_details": open_set_info
            },
            "uncertainty": uncertainty_info,
            "branch_evidence": branch_evidence,
            "final_assessment": final_assessment
        }

