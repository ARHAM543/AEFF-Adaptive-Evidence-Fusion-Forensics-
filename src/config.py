import os
from pathlib import Path

# Base Directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR_GAN = BASE_DIR / "GAN"
DATA_DIR_DIFFUSION = BASE_DIR / "Diffusion"
SPLITS_DIR = BASE_DIR / "splits"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
RESULTS_DIR = BASE_DIR / "results"

# Ensure runtime directories exist
for directory in [SPLITS_DIR, CHECKPOINTS_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Training Hyperparameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_WORKERS = 0
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-2
NUM_EPOCHS = 5
RANDOM_SEED = 42

# ImageNet normalization statistics
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# Label Mapping
LABEL_TO_NAME = {0: "Real", 1: "Fake"}
NAME_TO_LABEL = {"Real": 0, "Fake": 1}

# Hardware Device configuration
try:
    import torch
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    USE_AMP = torch.cuda.is_available()
except (ImportError, Exception):
    DEVICE = "cpu"
    USE_AMP = False

