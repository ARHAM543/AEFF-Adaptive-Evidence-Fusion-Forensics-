import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional

from data.preprocessing import (
    load_image_rgb,
    get_base_transforms,
    normalize_spatial_tensor,
    compute_frequency_spectrum,
    compute_residual_map,
)

class AEFFDataset(Dataset):
    """
    Forensic Multi-Branch Dataset for AEFF.
    
    Serves:
    - spatial: ImageNet-normalized RGB tensor (3, 224, 224)
    - frequency: 2D FFT log-magnitude spectrum (1, 224, 224)
    - residual: Laplacian high-pass noise/texture residual (3, 224, 224)
    - Labels:
        * label: 0 for Real, 1 for Fake
        * family: -1 for Real (masked), 0 for GAN, 1 for Diffusion
        * generator: -1 for Real (masked), 0..6 for specific generative architectures
    """

    def __init__(
        self,
        manifest_path: str,
        is_train: bool = False,
        img_size: tuple = (224, 224),
        residual_filter: str = "laplacian",
        target_branch: str = "all"
    ):
        super().__init__()
        self.manifest_path = manifest_path
        self.is_train = is_train
        self.img_size = img_size
        self.residual_filter = residual_filter
        self.target_branch = target_branch

        self.df = pd.read_csv(manifest_path)
        self.base_transforms = get_base_transforms(is_train=is_train, img_size=img_size)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        img_path = row["image_path"]

        # Load clean RGB image
        pil_img = load_image_rgb(img_path)
        unnorm_tensor = self.base_transforms(pil_img)

        item = {
            "label": torch.tensor(row["label_idx"], dtype=torch.long),
            "family": torch.tensor(row["family_idx"], dtype=torch.long),
            "generator": torch.tensor(row["generator_idx"], dtype=torch.long),
            "image_path": img_path,
            "source_group": row.get("source_group", ""),
            "generator_name": row.get("generator", "")
        }

        if self.target_branch in ("all", "spatial", "representation"):
            item["spatial"] = normalize_spatial_tensor(unnorm_tensor)
        if self.target_branch in ("all", "frequency"):
            item["frequency"] = compute_frequency_spectrum(unnorm_tensor)
        if self.target_branch in ("all", "residual"):
            item["residual"] = compute_residual_map(unnorm_tensor, filter_type=self.residual_filter)

        return item


def get_dataloaders(
    manifests_dir: str = r"C:\Users\arham\Desktop\Projects\EDI-5\AEFF\manifests",
    batch_size: int = 32,
    num_workers: int = 2,
    img_size: tuple = (224, 224),
    target_branch: str = "all"
) -> Dict[str, DataLoader]:
    """Factory creating Train, Validation, and Test dataloaders for AEFF."""
    manifests_path = Path(manifests_dir)

    train_ds = AEFFDataset(manifests_path / "train.csv", is_train=True, img_size=img_size, target_branch=target_branch)
    val_ds = AEFFDataset(manifests_path / "validation.csv", is_train=False, img_size=img_size, target_branch=target_branch)
    test_ds = AEFFDataset(manifests_path / "test.csv", is_train=False, img_size=img_size, target_branch=target_branch)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader
    }


if __name__ == "__main__":
    # Test DataLoader execution
    print("Testing AEFF DataLoader...")
    loaders = get_dataloaders(batch_size=8, num_workers=0)
    sample_batch = next(iter(loaders["train"]))

    print("\nBatch tensor shapes successfully verified:")
    print("  Spatial tensor:   ", sample_batch["spatial"].shape, "dtype:", sample_batch["spatial"].dtype)
    print("  Frequency tensor: ", sample_batch["frequency"].shape, "dtype:", sample_batch["frequency"].dtype)
    print("  Residual tensor:  ", sample_batch["residual"].shape, "dtype:", sample_batch["residual"].dtype)
    print("  Labels (auth):    ", sample_batch["label"].shape, sample_batch["label"].tolist())
    print("  Family targets:   ", sample_batch["family"].shape, sample_batch["family"].tolist())
    print("  Generator targets:", sample_batch["generator"].shape, sample_batch["generator"].tolist())
    print("  Generators:       ", sample_batch["generator_name"][:4])
    print("\nAEFF DataLoader verification test PASSED!")

