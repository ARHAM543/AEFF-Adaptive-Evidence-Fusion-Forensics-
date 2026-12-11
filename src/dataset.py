from pathlib import Path
from typing import Optional, Callable
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from config import IMG_SIZE, NORM_MEAN, NORM_STD, BATCH_SIZE, NUM_WORKERS


class DeepfakeDataset(Dataset):
    """
    Dataset loader for AI-generated and Real image classification.
    Reads image paths and binary labels from a pre-generated manifest CSV.
    """
    def __init__(self, csv_file: Path, transform: Optional[Callable] = None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = row["filepath"]
        label = int(row["label"])

        # Load image safely as RGB
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Error loading image at {img_path}: {e}")

        if self.transform:
            image = self.transform(image)

        return image, label, img_path


def get_transforms(split: str = "train"):
    """
    Standardized transform pipeline for MSE experiments.
    Uses Resize(224, 224) with RandomHorizontalFlip for training to avoid distorting forensic cues via aggressive cropping.
    """
    if split == "train":
        return transforms.Compose([
            transforms.Resize(IMG_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
        ])


def get_dataloader(csv_path: Path, split: str = "train", batch_size: int = BATCH_SIZE, num_workers: int = NUM_WORKERS, shuffle: Optional[bool] = None) -> DataLoader:
    transform = get_transforms(split)
    dataset = DeepfakeDataset(csv_file=csv_path, transform=transform)
    
    if shuffle is None:
        shuffle = (split == "train")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=(split == "train")
    )
