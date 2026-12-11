import os
import argparse
import hashlib
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np

RANDOM_SEED = 42
DATASET_ROOT = Path(r"C:\Users\arham\Desktop\Projects\EDI-5\Datasets")
MANIFESTS_DIR = Path(r"C:\Users\arham\Desktop\Projects\EDI-5\AEFF\manifests")
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

GENERATOR_SPECS = [
    {"folder": "ProGAN", "family": "GAN", "generator": "ProGAN", "fake_count": 4000, "real_count": 4000},
    {"folder": "R3GAN", "family": "GAN", "generator": "R3GAN", "fake_count": 4500, "real_count": 4500},
    {"folder": "StyleGAN-XL", "family": "GAN", "generator": "StyleGAN-XL", "fake_count": 4500, "real_count": 4500},
    {"folder": "sdv1.4", "family": "Diffusion", "generator": "SD1.4", "fake_count": 10000, "real_count": 1000},
    {"folder": "FLUX1-dev", "family": "Diffusion", "generator": "FLUX", "fake_count": 4500, "real_count": 4500},
    {"folder": "Midjourney", "family": "Diffusion", "generator": "Midjourney", "fake_count": 3000, "real_count": 3000},
    {"folder": "SD3", "family": "Diffusion", "generator": "SD3", "fake_count": 4500, "real_count": 4500},
]

GENERATOR_TO_IDX = {
    "ProGAN": 0,
    "R3GAN": 1,
    "StyleGAN-XL": 2,
    "SD1.4": 3,
    "FLUX": 4,
    "Midjourney": 5,
    "SD3": 6,
    "real": -1
}

FAMILY_TO_IDX = {
    "GAN": 0,
    "Diffusion": 1,
    "real": -1
}

LABEL_TO_IDX = {
    "real": 0,
    "fake": 1
}

def compute_md5(filepath: Path, chunk_size: int = 65536) -> str:
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def create_manifests(train_ratio: float = 0.70, val_ratio: float = 0.15):
    test_ratio = round(1.0 - train_ratio - val_ratio, 4)
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError(f"Split ratios must be positive and sum to 1.0 (got {train_ratio}, {val_ratio}, {test_ratio})")
    print("=" * 70)
    print(f"AEFF DATASET SPLIT & MANIFEST GENERATOR ({int(round(train_ratio*100))}/{int(round(val_ratio*100))}/{int(round(test_ratio*100))})")
    print("=" * 70)

    records = []
    
    # 1. Collect all images and metadata
    for spec in GENERATOR_SPECS:
        gen_dir = DATASET_ROOT / spec["folder"]
        
        # Fake images
        fake_files = sorted([p for p in (gen_dir / "1_fake").iterdir() if p.suffix.lower() in VALID_EXTENSIONS])
        if len(fake_files) > spec["fake_count"]:
            fake_files = fake_files[:spec["fake_count"]]
            
        for p in fake_files:
            records.append({
                "image_path": str(p),
                "filename": p.name,
                "label": "fake",
                "label_idx": 1,
                "family": spec["family"],
                "family_idx": FAMILY_TO_IDX[spec["family"]],
                "generator": spec["generator"],
                "generator_idx": GENERATOR_TO_IDX[spec["generator"]],
                "source_group": f"{spec['generator']}_fake"
            })
            
        # Real images
        real_files = sorted([p for p in (gen_dir / "0_real").iterdir() if p.suffix.lower() in VALID_EXTENSIONS])
        if len(real_files) > spec["real_count"]:
            real_files = real_files[:spec["real_count"]]
            
        for p in real_files:
            records.append({
                "image_path": str(p),
                "filename": p.name,
                "label": "real",
                "label_idx": 0,
                "family": "real",
                "family_idx": -1,
                "generator": "real",
                "generator_idx": -1,
                "source_group": f"{spec['generator']}_real"
            })

    df = pd.DataFrame(records)
    print(f"Total collected records: {len(df):,d}")
    print("\nSource Group breakdown:")
    print(df["source_group"].value_counts())

    # 2. Compute file hashes to guarantee identical images stay in the same split
    print("\nComputing MD5 hashes for leak prevention...")
    df["file_hash"] = [compute_md5(Path(p)) for p in df["image_path"]]

    # 3. Stratified split within each source_group (70% Train, 15% Val, 15% Test)
    # Using deterministic hashing/group splitting
    rng = np.random.RandomState(RANDOM_SEED)
    df["split"] = ""

    for group_name, group_df in df.groupby("source_group"):
        unique_hashes = group_df["file_hash"].unique()
        rng.shuffle(unique_hashes)
        
        n_total = len(unique_hashes)
        n_train = int(round(train_ratio * n_total))
        n_val = int(round(val_ratio * n_total))
        # remaining goes to test
        train_hashes = set(unique_hashes[:n_train])
        val_hashes = set(unique_hashes[n_train:n_train + n_val])
        test_hashes = set(unique_hashes[n_train + n_val:])
        
        mask_group = df["source_group"] == group_name
        
        def assign_split(h):
            if h in train_hashes:
                return "train"
            elif h in val_hashes:
                return "validation"
            else:
                return "test"
                
        df.loc[mask_group, "split"] = group_df["file_hash"].map(assign_split)

    # 4. Verification of exact target counts
    print("\nSplit verification:")
    pivot = pd.crosstab(df["source_group"], df["split"], margins=True)
    print(pivot)

    overall_split_counts = df["split"].value_counts()
    print(f"\nOverall Split Counts: Train={overall_split_counts.get('train', 0):,d}, "
          f"Validation={overall_split_counts.get('validation', 0):,d}, "
          f"Test={overall_split_counts.get('test', 0):,d}")

    # 5. Check hash leakage across splits
    train_hashes = set(df[df["split"] == "train"]["file_hash"])
    val_hashes = set(df[df["split"] == "validation"]["file_hash"])
    test_hashes = set(df[df["split"] == "test"]["file_hash"])

    train_val_leak = train_hashes.intersection(val_hashes)
    train_test_leak = train_hashes.intersection(test_hashes)
    val_test_leak = val_hashes.intersection(test_hashes)

    print(f"\nLeakage Check across splits:")
    print(f"  Train / Validation hash overlap: {len(train_val_leak)}")
    print(f"  Train / Test hash overlap:       {len(train_test_leak)}")
    print(f"  Val / Test hash overlap:         {len(val_test_leak)}")

    if len(train_val_leak) > 0 or len(train_test_leak) > 0 or len(val_test_leak) > 0:
        print("  WARNING: Cross-split duplicate hash detected! Reassigning duplicates to train...")
        leak_hashes = train_val_leak | train_test_leak | val_test_leak
        df.loc[df["file_hash"].isin(leak_hashes), "split"] = "train"

    # 6. Save manifests
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save train.csv, validation.csv, test.csv
    cols = ["image_path", "label", "label_idx", "family", "family_idx", "generator", "generator_idx", "source_group", "split", "file_hash"]
    
    train_df = df[df["split"] == "train"][cols]
    val_df = df[df["split"] == "validation"][cols]
    test_df = df[df["split"] == "test"][cols]
    all_df = df[cols]

    train_df.to_csv(MANIFESTS_DIR / "train.csv", index=False)
    val_df.to_csv(MANIFESTS_DIR / "validation.csv", index=False)
    test_df.to_csv(MANIFESTS_DIR / "test.csv", index=False)
    all_df.to_csv(MANIFESTS_DIR / "dataset_manifest.csv", index=False)

    print(f"\nManifests saved to: {MANIFESTS_DIR}")
    print(f"  - train.csv:      {len(train_df):,d} rows")
    print(f"  - validation.csv: {len(val_df):,d} rows")
    print(f"  - test.csv:       {len(test_df):,d} rows")
    print(f"  - dataset_manifest.csv: {len(all_df):,d} rows")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate stratified MD5-grouped dataset manifests.")
    parser.add_argument("--train_ratio", type=float, default=0.70, help="Fraction of data for training (default: 0.70)")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Fraction of data for validation (default: 0.15)")
    args = parser.parse_args()
    create_manifests(train_ratio=args.train_ratio, val_ratio=args.val_ratio)

