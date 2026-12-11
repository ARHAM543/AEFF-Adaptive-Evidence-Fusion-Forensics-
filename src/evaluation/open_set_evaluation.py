import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from pathlib import Path
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from data.preprocessing import load_image_rgb, get_base_transforms, normalize_spatial_tensor, compute_frequency_spectrum, compute_residual_map
from branches.spatial_branch import SpatialBranch
from branches.frequency_branch import FrequencyBranch
from branches.residual_branch import ResidualBranch
from branches.representation_branch import RepresentationBranch
from fusion.adaptive_fusion import AdaptiveEvidenceFusion
from decision.open_set import OpenSetDetector, GENERATOR_NAMES

RESULTS_DIR = Path(r"C:\Users\arham\Desktop\Projects\EDI-5\AEFF\results")
CHECKPOINTS_DIR = Path(r"C:\Users\arham\Desktop\Projects\EDI-5\AEFF\checkpoints")
TEST_MANIFEST = Path(r"C:\Users\arham\Desktop\Projects\EDI-5\AEFF\manifests\test.csv")

def df_to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(val) for val in row.values) + " |")
    return "\n".join(lines)

def evaluate_open_set_loo(held_out_generator: str = "FLUX"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*70}\nOPEN-SET EVALUATION: LEAVE-ONE-GENERATOR-OUT (HELD OUT: {held_out_generator})\n{'='*70}")

    df_test = pd.read_csv(TEST_MANIFEST)
    # Filter synthetic images
    df_synthetic = df_test[df_test["label_idx"] == 1].copy()

    df_known = df_synthetic[df_synthetic["generator"] != held_out_generator].sample(500, random_state=42)
    df_unseen = df_synthetic[df_synthetic["generator"] == held_out_generator].sample(min(500, len(df_synthetic[df_synthetic["generator"] == held_out_generator])), random_state=42)

    print(f"Known generator samples: {len(df_known)} | Held-out ({held_out_generator}) samples: {len(df_unseen)}")

    # Load AEFF pipeline models and trained weights
    b_sp = SpatialBranch().to(device).eval()
    b_sp.load_state_dict(torch.load(CHECKPOINTS_DIR / "spatial_best.pth", map_location=device))
    
    b_fr = FrequencyBranch().to(device).eval()
    b_fr.load_state_dict(torch.load(CHECKPOINTS_DIR / "frequency_best.pth", map_location=device))
    
    b_re = ResidualBranch().to(device).eval()
    b_re.load_state_dict(torch.load(CHECKPOINTS_DIR / "residual_best.pth", map_location=device))
    
    b_rp = RepresentationBranch().to(device).eval()
    b_rp.load_state_dict(torch.load(CHECKPOINTS_DIR / "representation_best.pth", map_location=device))
    
    fusion = AdaptiveEvidenceFusion().to(device).eval()
    fusion.load_state_dict(torch.load(CHECKPOINTS_DIR / "aeff_fusion_best.pth", map_location=device))
    print("Loaded all trained branch and fusion checkpoints successfully.")

    detector = OpenSetDetector(msp_threshold=0.55, entropy_threshold=1.25)
    base_trans = get_base_transforms(is_train=False)

    def extract_scores(sub_df):
        msps = []
        entropies = []
        rejected_flags = []
        family_correct = 0

        for _, row in tqdm(sub_df.iterrows(), total=len(sub_df), leave=False):
            img_path = row["image_path"]
            raw_img = load_image_rgb(img_path)
            unnorm = base_trans(raw_img).to(device)

            x_sp = normalize_spatial_tensor(unnorm).unsqueeze(0)
            x_fr = compute_frequency_spectrum(unnorm).unsqueeze(0)
            x_re = compute_residual_map(unnorm).unsqueeze(0)

            with torch.no_grad():
                o_sp = b_sp(x_sp)
                o_fr = b_fr(x_fr)
                o_re = b_re(x_re)
                o_rp = b_rp(x_sp)

                fused = fusion(
                    o_sp["features"], o_sp["auth_logits"],
                    o_fr["features"], o_fr["auth_logits"],
                    o_re["features"], o_re["auth_logits"],
                    o_rp["features"], o_rp["auth_logits"]
                )

                gen_logits = fused["generator_logits"]
                fam_logits = fused["family_logits"]
                eval_res = detector.evaluate_sample(fused["fused_features"], gen_logits)

                msps.append(eval_res["msp_confidence"])
                entropies.append(eval_res["entropy"])
                rejected_flags.append(1 if eval_res["is_unseen"] else 0)

                pred_fam = fam_logits.argmax(dim=-1).item()
                if pred_fam == row["family_idx"]:
                    family_correct += 1

        return msps, entropies, rejected_flags, (family_correct / len(sub_df)) * 100

    print("Evaluating Known Synthetic Generators...")
    known_msp, known_ent, known_rej, known_fam_acc = extract_scores(df_known)

    print(f"Evaluating Held-Out Generator ({held_out_generator})...")
    unseen_msp, unseen_ent, unseen_rej, unseen_fam_acc = extract_scores(df_unseen)

    # Compute AUROC for detecting unknown vs known (using negative MSP or positive entropy)
    y_true_binary = [0] * len(known_msp) + [1] * len(unseen_msp) # 1 = unknown
    anomaly_scores = [1.0 - m for m in known_msp] + [1.0 - m for m in unseen_msp]
    
    try:
        auroc = roc_auc_score(y_true_binary, anomaly_scores) * 100
    except Exception:
        auroc = 50.0

    unseen_rejection_rate = (sum(unseen_rej) / len(unseen_rej)) * 100
    known_false_alarm_rate = (sum(known_rej) / len(known_rej)) * 100

    loo_summary = {
        "Held-Out Generator": held_out_generator,
        "True Family": df_unseen.iloc[0]["family"],
        "Family Preservation Acc (%)": round(unseen_fam_acc, 2),
        "Unseen Rejection Rate (%)": round(unseen_rejection_rate, 2),
        "Known False Rejection Rate (%)": round(known_false_alarm_rate, 2),
        "Open-Set AUROC (%)": round(auroc, 2),
        "Mean Known MSP": round(float(np.mean(known_msp)), 4),
        "Mean Unseen MSP": round(float(np.mean(unseen_msp)), 4),
        "Mean Known Entropy": round(float(np.mean(known_ent)), 4),
        "Mean Unseen Entropy": round(float(np.mean(unseen_ent)), 4)
    }

    df_loo = pd.DataFrame([loo_summary])
    print("\n--- OPEN-SET LEAVE-ONE-OUT RESULTS ---")
    print(df_to_markdown(df_loo))

    df_loo.to_csv(RESULTS_DIR / f"open_set_loo_{held_out_generator}.csv", index=False)
    with open(RESULTS_DIR / f"open_set_loo_{held_out_generator}.md", "w") as f:
        f.write(f"# Open-Set Rejection Report: Held-Out Generator {held_out_generator}\n\n")
        f.write(df_to_markdown(df_loo))
        f.write("\n")

    return loo_summary

if __name__ == "__main__":
    evaluate_open_set_loo("FLUX")

