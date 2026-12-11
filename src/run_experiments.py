import argparse
import sys
import time
from pathlib import Path

# Enable immediate output flushing
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import SPLITS_DIR
from split_data import main as run_splits
from train import train_detector
from evaluate import run_cross_evaluation


def run_full_pipeline(epochs: int = 5):
    total_start = time.time()
    print("======================================================================", flush=True)
    print("      MID-SEM EVALUATION: AI-GENERATED IMAGE DETECTOR PIPELINE        ", flush=True)
    print("      Hypothesis: Cross-Generation Family Generalization Gap          ", flush=True)
    print("======================================================================", flush=True)

    # Step 1: Split Datasets if not already present
    gan_train_csv = SPLITS_DIR / "gan_train.csv"
    diff_train_csv = SPLITS_DIR / "diffusion_train.csv"
    if not (gan_train_csv.exists() and diff_train_csv.exists()):
        print("\n>>> STEP 1: Creating balanced Train/Val/Test splits...", flush=True)
        run_splits()
    else:
        print("\n>>> STEP 1: Balanced dataset splits already verified in splits/", flush=True)

    # Step 2: Train GANDetector
    print("\n>>> STEP 2: Fine-Tuning GANDetector...")
    train_detector("GAN", epochs=epochs)

    # Step 3: Train DiffusionDetector
    print("\n>>> STEP 3: Fine-Tuning DiffusionDetector...")
    train_detector("Diffusion", epochs=epochs)

    # Step 4: Run Cross-Testing and Generate Artifacts
    print("\n>>> STEP 4: Executing Cross-Testing & Confusion Matrix Generation...")
    run_cross_evaluation()

    total_time = time.time() - total_start
    print("\n======================================================================")
    print(f"   FULL PIPELINE SUCCESSFULLY COMPLETED IN {total_time/60:.2f} MINUTES")
    print("======================================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Full Cross-Family AI-Generated Image Detection Pipeline")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs per detector (default: 5)")
    args = parser.parse_args()
    run_full_pipeline(epochs=args.epochs)
