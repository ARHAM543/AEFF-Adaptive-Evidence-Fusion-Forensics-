import argparse
import datetime
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from tqdm import tqdm

from config import (
    SPLITS_DIR, CHECKPOINTS_DIR, RESULTS_DIR, DEVICE, USE_AMP,
    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY, RANDOM_SEED
)
from dataset import get_dataloader
from model import get_gan_detector, get_diffusion_detector


def set_seed(seed: int = RANDOM_SEED):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def format_time(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS."""
    return str(datetime.timedelta(seconds=int(seconds)))


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device, epoch: int, total_epochs: int):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    total_samples = len(dataloader.dataset)
    num_batches = len(dataloader)
    
    epoch_start_time = time.time()
    
    # Custom progress printing interval (every 10%)
    log_interval = max(1, num_batches // 10)

    for batch_idx, (images, labels, _) in enumerate(dataloader, 1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        if USE_AMP and device.type == "cuda":
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(labels.cpu().numpy())

        # Progress tracking & ETA calculation
        if batch_idx % log_interval == 0 or batch_idx == num_batches:
            processed_samples = min(batch_idx * BATCH_SIZE, total_samples)
            pct = (batch_idx / num_batches) * 100.0
            elapsed = time.time() - epoch_start_time
            img_per_sec = processed_samples / max(elapsed, 0.001)
            remaining_samples = total_samples - processed_samples
            eta_seconds = remaining_samples / max(img_per_sec, 0.001)
            
            cur_loss = running_loss / processed_samples
            cur_acc = accuracy_score(all_targets, all_preds) * 100.0

            print(
                f"  --> Epoch [{epoch}/{total_epochs}] Progress: {batch_idx}/{num_batches} batches "
                f"({pct:.1f}%) | {img_per_sec:.1f} img/s | Elapsed: {format_time(elapsed)} | "
                f"ETA: {format_time(eta_seconds)} | Loss: {cur_loss:.4f} | Acc: {cur_acc:.2f}%"
            )

    epoch_loss = running_loss / total_samples
    epoch_acc = accuracy_score(all_targets, all_preds)
    epoch_f1 = f1_score(all_targets, all_preds, zero_division=0)
    return epoch_loss, epoch_acc, epoch_f1


@torch.no_grad()
def evaluate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_probs = []
    all_targets = []

    for images, labels, _ in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if USE_AMP and device.type == "cuda":
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        probs = torch.softmax(outputs, dim=1)[:, 1]
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        all_targets.extend(labels.cpu().numpy())

    total_samples = len(dataloader.dataset)
    val_loss = running_loss / total_samples
    val_acc = accuracy_score(all_targets, all_preds)
    val_prec = precision_score(all_targets, all_preds, zero_division=0)
    val_rec = recall_score(all_targets, all_preds, zero_division=0)
    val_f1 = f1_score(all_targets, all_preds, zero_division=0)
    
    try:
        val_auc = roc_auc_score(all_targets, all_probs)
    except Exception:
        val_auc = 0.5

    return {
        "loss": val_loss,
        "accuracy": val_acc,
        "precision": val_prec,
        "recall": val_rec,
        "f1": val_f1,
        "roc_auc": val_auc
    }


def train_detector(domain: str, epochs: int = NUM_EPOCHS):
    set_seed(RANDOM_SEED)
    model_name = f"{domain}Detector"
    
    # Refresh device check in case CUDA became available
    current_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    current_amp = torch.cuda.is_available()
    
    print(f"\n" + "="*70)
    print(f"   STARTING TRAINING: {model_name}")
    print(f"   Device: {current_device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"   AMP Enabled: {current_amp} | Epochs: {epochs} | Batch Size: {BATCH_SIZE}")
    print(f"="*70)

    prefix = domain.lower()
    train_csv = SPLITS_DIR / f"{prefix}_train.csv"
    val_csv = SPLITS_DIR / f"{prefix}_val.csv"

    if not train_csv.exists() or not val_csv.exists():
        raise FileNotFoundError(f"Split files for {domain} not found in {SPLITS_DIR}. Please run split_data.py first.")

    train_loader = get_dataloader(train_csv, split="train", batch_size=BATCH_SIZE)
    val_loader = get_dataloader(val_csv, split="val", batch_size=BATCH_SIZE)

    print(f"   Training dataset size:   {len(train_loader.dataset):,} images ({len(train_loader)} batches)")
    print(f"   Validation dataset size: {len(val_loader.dataset):,} images ({len(val_loader)} batches)")
    print(f"="*70 + "\n")

    # Initialize model
    if domain.upper() == "GAN":
        model = get_gan_detector(pretrained=True)
    elif domain.upper() == "DIFFUSION":
        model = get_diffusion_detector(pretrained=True)
    else:
        raise ValueError(f"Unknown domain: {domain}")

    model = model.to(current_device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=current_amp)

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_checkpoint_path = CHECKPOINTS_DIR / f"{model_name}_best.pth"

    history = {
        "train_loss": [], "train_acc": [], "train_f1": [],
        "val_loss": [], "val_acc": [], "val_precision": [], "val_recall": [], "val_f1": [], "val_roc_auc": []
    }

    total_training_start = time.time()
    epoch_durations = []

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        
        # Calculate overall remaining ETA based on average epoch duration
        if epoch_durations:
            avg_epoch_sec = np.mean(epoch_durations)
            remaining_epochs = epochs - epoch + 1
            overall_eta_sec = avg_epoch_sec * remaining_epochs
            eta_str = f" | Est. Training Remaining: {format_time(overall_eta_sec)}"
        else:
            eta_str = " | Est. Training Remaining: Calculating..."

        print(f"\n>>> [Epoch {epoch:02d}/{epochs:02d}]{eta_str}")
        print("-" * 70)

        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, current_device, epoch, epochs
        )
        
        print("  --> Validating on holdout set...")
        val_metrics = evaluate_epoch(model, val_loader, criterion, current_device)
        scheduler.step()

        epoch_elapsed = time.time() - epoch_start
        epoch_durations.append(epoch_elapsed)

        # Record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_f1"].append(train_f1)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_roc_auc"].append(val_metrics["roc_auc"])

        print(
            f"\n[Epoch {epoch:02d}/{epochs:02d} Summary] Duration: {format_time(epoch_elapsed)}\n"
            f"  Train -> Loss: {train_loss:.4f} | Acc: {train_acc*100:.2f}% | F1: {train_f1:.4f}\n"
            f"  Val   -> Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['accuracy']*100:.2f}% | "
            f"Precision: {val_metrics['precision']*100:.2f}% | Recall: {val_metrics['recall']*100:.2f}% | "
            f"F1: {val_metrics['f1']:.4f} | ROC-AUC: {val_metrics['roc_auc']*100:.2f}%"
        )

        # Primary checkpoint criterion: Validation F1; Secondary: Validation Loss
        is_best_f1 = val_metrics["f1"] > best_val_f1
        is_tied_f1_better_loss = (abs(val_metrics["f1"] - best_val_f1) < 1e-4) and (val_metrics["loss"] < best_val_loss)

        if is_best_f1 or is_tied_f1_better_loss:
            best_val_f1 = val_metrics["f1"]
            best_val_loss = val_metrics["loss"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_f1": best_val_f1,
                "val_loss": best_val_loss,
                "val_metrics": val_metrics,
                "model_name": model_name,
                "domain": domain
            }, best_checkpoint_path)
            print(f"  [CHECKPOINT SAVED] Best Validation F1 achieved: {best_val_f1:.4f} -> {best_checkpoint_path.name}")

    total_training_time = time.time() - total_training_start
    print(f"\n" + "="*70)
    print(f"   TRAINING COMPLETE: {model_name}")
    print(f"   Total Time: {format_time(total_training_time)} ({total_training_time/60:.2f} mins)")
    print(f"   Best Validation F1: {best_val_f1:.4f} (Saved at {best_checkpoint_path.name})")
    print(f"="*70 + "\n")

    # Plot training curves
    plot_training_history(history, model_name)
    return best_checkpoint_path, history


def plot_training_history(history: dict, model_name: str):
    epochs_range = range(1, len(history["train_loss"]) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Loss subplot
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history["train_loss"], "o-", label="Train Loss", color="#1f77b4", linewidth=2)
    plt.plot(epochs_range, history["val_loss"], "s-", label="Val Loss", color="#ff7f0e", linewidth=2)
    plt.title(f"{model_name} - Loss Curve", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch", fontsize=10)
    plt.ylabel("Cross-Entropy Loss", fontsize=10)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    # F1 and Accuracy subplot
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history["train_f1"], "o-", label="Train F1", color="#2ca02c", linewidth=2)
    plt.plot(epochs_range, history["val_f1"], "s-", label="Val F1 (Primary Metric)", color="#d62728", linewidth=2)
    plt.plot(epochs_range, history["val_acc"], "^--", label="Val Accuracy", color="#9467bd", linewidth=1.5)
    plt.title(f"{model_name} - F1 & Accuracy Curves", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch", fontsize=10)
    plt.ylabel("Score", fontsize=10)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plot_file = RESULTS_DIR / f"training_curves_{model_name}.png"
    plt.savefig(plot_file, dpi=300)
    plt.close()
    print(f"Saved training curve plot: {plot_file}")


def main():
    parser = argparse.ArgumentParser(description="Train Detector on specified domain (GAN or Diffusion)")
    parser.add_argument("--domain", type=str, required=True, choices=["GAN", "Diffusion", "all"], help="Domain to train on")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Number of training epochs")
    args = parser.parse_args()

    if args.domain == "all":
        train_detector("GAN", epochs=args.epochs)
        train_detector("Diffusion", epochs=args.epochs)
    else:
        train_detector(args.domain, epochs=args.epochs)


if __name__ == "__main__":
    main()
