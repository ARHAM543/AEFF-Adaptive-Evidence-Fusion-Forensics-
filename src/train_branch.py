import os
import sys
import argparse
import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

# Add src to path
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from data.dataset_loader import get_dataloaders
from branches.spatial_branch import SpatialBranch
from branches.frequency_branch import FrequencyBranch
from branches.residual_branch import ResidualBranch
from branches.representation_branch import RepresentationBranch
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

BRANCH_MAP = {
    "spatial": (SpatialBranch, "spatial"),
    "frequency": (FrequencyBranch, "frequency"),
    "residual": (ResidualBranch, "residual"),
    "representation": (RepresentationBranch, "spatial")
}

def train_epoch(model, loader, input_key, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    correct_auth = 0
    total_samples = 0

    pbar = tqdm(loader, desc="  Train Batch", leave=False)
    for batch in pbar:
        inputs = batch[input_key].to(device, non_blocking=True)
        auth_t = batch["label"].to(device, non_blocking=True)
        fam_t = batch["family"].to(device, non_blocking=True)
        gen_t = batch["generator"].to(device, non_blocking=True)

        optimizer.zero_grad()
        with autocast(enabled=torch.cuda.is_available()):
            outputs = model(inputs)
            loss, loss_dict = criterion(
                outputs["auth_logits"], outputs["family_logits"], outputs["generator_logits"],
                auth_t, fam_t, gen_t
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = inputs.size(0)
        total_loss += loss.item() * bs
        preds_auth = outputs["auth_logits"].argmax(dim=1)
        correct_auth += (preds_auth == auth_t).sum().item()
        total_samples += bs

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{(correct_auth/total_samples)*100:.2f}%"})

    return total_loss / total_samples, (correct_auth / total_samples) * 100


@torch.no_grad()
def evaluate_epoch(model, loader, input_key, criterion, device):
    model.eval()
    total_loss = 0.0
    all_auth_preds, all_auth_targets, all_auth_probs = [], [], []
    all_fam_preds, all_fam_targets = [], []
    all_gen_preds, all_gen_targets = [], []

    for batch in tqdm(loader, desc="  Val Batch", leave=False):
        inputs = batch[input_key].to(device, non_blocking=True)
        auth_t = batch["label"].to(device, non_blocking=True)
        fam_t = batch["family"].to(device, non_blocking=True)
        gen_t = batch["generator"].to(device, non_blocking=True)

        with autocast(enabled=torch.cuda.is_available()):
            outputs = model(inputs)
            loss, _ = criterion(
                outputs["auth_logits"], outputs["family_logits"], outputs["generator_logits"],
                auth_t, fam_t, gen_t
            )

        total_loss += loss.item() * inputs.size(0)

        probs_auth = torch.softmax(outputs["auth_logits"], dim=1)
        all_auth_probs.append(probs_auth.cpu().numpy())
        all_auth_targets.append(auth_t.cpu().numpy())

        preds_fam = outputs["family_logits"].argmax(dim=1)
        all_fam_preds.append(preds_fam.cpu().numpy())
        all_fam_targets.append(fam_t.cpu().numpy())

        preds_gen = outputs["generator_logits"].argmax(dim=1)
        all_gen_preds.append(preds_gen.cpu().numpy())
        all_gen_targets.append(gen_t.cpu().numpy())

    y_auth_prob = np.concatenate(all_auth_probs, axis=0)
    y_auth_true = np.concatenate(all_auth_targets, axis=0)
    y_fam_pred = np.concatenate(all_fam_preds, axis=0)
    y_fam_true = np.concatenate(all_fam_targets, axis=0)
    y_gen_pred = np.concatenate(all_gen_preds, axis=0)
    y_gen_true = np.concatenate(all_gen_targets, axis=0)

    auth_metrics = evaluate_authenticity(y_auth_true, y_auth_prob)
    fam_metrics = evaluate_family(y_fam_true, y_fam_pred)
    gen_metrics = evaluate_generator(y_gen_true, y_gen_pred)

    mean_loss = total_loss / len(y_auth_true)
    return mean_loss, auth_metrics, fam_metrics, gen_metrics


def train_branch(branch_name: str, epochs: int = 5, batch_size: int = 32, lr: float = 1e-4):
    log_file_path = LOGS_DIR / f"train_{branch_name}.log"
    sys.stdout = TeeLogger(log_file_path)
    sys.stderr = sys.stdout

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*70}\nTRAINING AEFF FORENSIC BRANCH: {branch_name.upper()}\nLog File: {log_file_path}\nDevice: {device}\n{'='*70}")

    model_cls, input_key = BRANCH_MAP[branch_name]
    model = model_cls().to(device)

    loaders = get_dataloaders(batch_size=batch_size, num_workers=2, target_branch=branch_name)
    criterion = MaskedMultiTaskLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = GradScaler(enabled=torch.cuda.is_available())

    best_val_f1 = 0.0
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        print(f"\nEpoch {epoch}/{epochs}")
        train_loss, train_acc = train_epoch(model, loaders["train"], input_key, criterion, optimizer, scaler, device)
        val_loss, auth_m, fam_m, gen_m = evaluate_epoch(model, loaders["val"], input_key, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        print(f"  [Train] Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"  [Val]   Loss: {val_loss:.4f} | Auth Acc: {auth_m['accuracy']}% | F1: {auth_m['f1_score']}% | AUC: {auth_m['roc_auc']}% | Family F1: {fam_m['macro_f1']}% | Gen F1: {gen_m['macro_f1']}% ({elapsed:.1f}s)")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(auth_m["accuracy"])
        history["val_f1"].append(auth_m["f1_score"])

        # Checkpoint best model by F1-Score
        if auth_m["f1_score"] > best_val_f1:
            best_val_f1 = auth_m["f1_score"]
            save_path = CHECKPOINTS_DIR / f"{branch_name}_best.pth"
            torch.save(model.state_dict(), save_path)
            print(f"  --> Saved new best checkpoint to: {save_path.name}")

    # Plot & save training curves
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), history["train_loss"], label="Train Loss")
    plt.plot(range(1, epochs + 1), history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{branch_name.capitalize()} Branch Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), history["val_acc"], label="Val Accuracy")
    plt.plot(range(1, epochs + 1), history["val_f1"], label="Val F1")
    plt.xlabel("Epoch")
    plt.ylabel("Score (%)")
    plt.title(f"{branch_name.capitalize()} Branch Performance")
    plt.legend()

    plt.tight_layout()
    curve_path = RESULTS_DIR / f"training_curves_{branch_name}.png"
    plt.savefig(curve_path)
    plt.close()
    print(f"Training curves saved to: {curve_path}")

    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", type=str, default="spatial", choices=list(BRANCH_MAP.keys()))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    train_branch(args.branch, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

