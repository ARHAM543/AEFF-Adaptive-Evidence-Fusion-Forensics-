import os
import sys
import argparse
import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from data.dataset_loader import get_dataloaders
from branches.spatial_branch import SpatialBranch
from branches.frequency_branch import FrequencyBranch
from branches.residual_branch import ResidualBranch
from branches.representation_branch import RepresentationBranch
from fusion.adaptive_fusion import AdaptiveEvidenceFusion
from branches.base_head import MaskedMultiTaskLoss
from evaluation.metrics import evaluate_authenticity, evaluate_family, evaluate_generator

CHECKPOINTS_DIR = Path(r"C:\Users\arham\Desktop\Projects\EDI-5\AEFF\checkpoints")
RESULTS_DIR = Path(r"C:\Users\arham\Desktop\Projects\EDI-5\AEFF\results")
LOGS_DIR = Path(r"C:\Users\arham\Desktop\Projects\EDI-5\AEFF\outputs\logs")
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

class TeeLogger:
    def __init__(self, log_path: Path):
        self.terminal = sys.stdout
        self.log_file = open(log_path, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

def train_fusion(epochs: int = 5, batch_size: int = 32, lr: float = 5e-4):
    log_file_path = LOGS_DIR / "train_fusion.log"
    sys.stdout = TeeLogger(log_file_path)
    sys.stderr = sys.stdout

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*70}\nTRAINING AEFF ADAPTIVE EVIDENCE FUSION NETWORK\nLog File: {log_file_path}\nDevice: {device}\n{'='*70}")

    # Load frozen branch backbones
    b_spatial = SpatialBranch().to(device).eval()
    b_freq = FrequencyBranch().to(device).eval()
    b_resid = ResidualBranch().to(device).eval()
    b_repr = RepresentationBranch().to(device).eval()

    for m, name in [(b_spatial, "spatial"), (b_freq, "frequency"), (b_resid, "residual"), (b_repr, "representation")]:
        ckpt = CHECKPOINTS_DIR / f"{name}_best.pth"
        if ckpt.exists():
            m.load_state_dict(torch.load(ckpt, map_location=device))
            print(f"Loaded frozen branch checkpoint: {ckpt.name}")
        for p in m.parameters():
            p.requires_grad = False

    fusion_model = AdaptiveEvidenceFusion().to(device)
    loaders = get_dataloaders(batch_size=batch_size, num_workers=2)
    criterion = MaskedMultiTaskLoss().to(device)
    optimizer = torch.optim.AdamW(fusion_model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = GradScaler(enabled=torch.cuda.is_available())

    best_val_f1 = 0.0

    for epoch in range(1, epochs + 1):
        fusion_model.train()
        total_loss = 0.0
        correct_auth = 0
        total_samples = 0

        pbar = tqdm(loaders["train"], desc=f"  Fusion Train Ep {epoch}", leave=False)
        for batch in pbar:
            x_sp = batch["spatial"].to(device, non_blocking=True)
            x_fr = batch["frequency"].to(device, non_blocking=True)
            x_re = batch["residual"].to(device, non_blocking=True)

            auth_t = batch["label"].to(device, non_blocking=True)
            fam_t = batch["family"].to(device, non_blocking=True)
            gen_t = batch["generator"].to(device, non_blocking=True)

            with torch.no_grad():
                o_sp = b_spatial(x_sp)
                o_fr = b_freq(x_fr)
                o_re = b_resid(x_re)
                o_rp = b_repr(x_sp)

            optimizer.zero_grad()
            with autocast(enabled=torch.cuda.is_available()):
                fused = fusion_model(
                    o_sp["features"], o_sp["auth_logits"],
                    o_fr["features"], o_fr["auth_logits"],
                    o_re["features"], o_re["auth_logits"],
                    o_rp["features"], o_rp["auth_logits"]
                )
                loss, _ = criterion(
                    fused["auth_logits"], fused["family_logits"], fused["generator_logits"],
                    auth_t, fam_t, gen_t
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = x_sp.size(0)
            total_loss += loss.item() * bs
            preds_auth = fused["auth_logits"].argmax(dim=1)
            correct_auth += (preds_auth == auth_t).sum().item()
            total_samples += bs

        train_loss = total_loss / total_samples
        train_acc = (correct_auth / total_samples) * 100

        # Evaluation
        fusion_model.eval()
        val_loss = 0.0
        all_auth_probs, all_auth_targets = [], []
        all_fam_preds, all_fam_targets = [], []
        all_gen_preds, all_gen_targets = [], []
        branch_weights_list = []

        with torch.no_grad():
            for batch in loaders["val"]:
                x_sp = batch["spatial"].to(device)
                x_fr = batch["frequency"].to(device)
                x_re = batch["residual"].to(device)

                auth_t = batch["label"].to(device)
                fam_t = batch["family"].to(device)
                gen_t = batch["generator"].to(device)

                o_sp = b_spatial(x_sp)
                o_fr = b_freq(x_fr)
                o_re = b_resid(x_re)
                o_rp = b_repr(x_sp)

                with autocast(enabled=torch.cuda.is_available()):
                    fused = fusion_model(
                        o_sp["features"], o_sp["auth_logits"],
                        o_fr["features"], o_fr["auth_logits"],
                        o_re["features"], o_re["auth_logits"],
                        o_rp["features"], o_rp["auth_logits"]
                    )
                    loss, _ = criterion(
                        fused["auth_logits"], fused["family_logits"], fused["generator_logits"],
                        auth_t, fam_t, gen_t
                    )

                val_loss += loss.item() * x_sp.size(0)
                probs = torch.softmax(fused["auth_logits"], dim=1)
                all_auth_probs.append(probs.cpu().numpy())
                all_auth_targets.append(auth_t.cpu().numpy())
                all_fam_preds.append(fused["family_logits"].argmax(dim=1).cpu().numpy())
                all_fam_targets.append(fam_t.cpu().numpy())
                all_gen_preds.append(fused["generator_logits"].argmax(dim=1).cpu().numpy())
                all_gen_targets.append(gen_t.cpu().numpy())
                branch_weights_list.append(fused["branch_weights"].cpu().numpy())

        scheduler.step()
        y_prob = np.concatenate(all_auth_probs, axis=0)
        y_true = np.concatenate(all_auth_targets, axis=0)
        mean_weights = np.mean(np.concatenate(branch_weights_list, axis=0), axis=0)

        auth_m = evaluate_authenticity(y_true, y_prob)
        fam_m = evaluate_family(np.concatenate(all_fam_targets), np.concatenate(all_fam_preds))
        gen_m = evaluate_generator(np.concatenate(all_gen_targets), np.concatenate(all_gen_preds))

        print(f"Epoch {epoch}/{epochs} -> [Train] Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"[Val] Auth Acc: {auth_m['accuracy']}% | F1: {auth_m['f1_score']}% | AUC: {auth_m['roc_auc']}% | "
              f"Fam F1: {fam_m['macro_f1']}% | Gen F1: {gen_m['macro_f1']}%")
        print(f"  --> Mean Learned Weights: [Spatial: {mean_weights[0]:.3f}, Freq: {mean_weights[1]:.3f}, Resid: {mean_weights[2]:.3f}, Repr: {mean_weights[3]:.3f}]")

        if auth_m["f1_score"] > best_val_f1:
            best_val_f1 = auth_m["f1_score"]
            save_path = CHECKPOINTS_DIR / "aeff_fusion_best.pth"
            torch.save(fusion_model.state_dict(), save_path)
            print(f"  --> Saved new best AEFF Fusion checkpoint: {save_path.name}")

if __name__ == "__main__":
    train_fusion()

