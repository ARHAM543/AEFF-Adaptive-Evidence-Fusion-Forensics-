import os
import random
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from config import DATA_DIR_GAN, DATA_DIR_DIFFUSION, SPLITS_DIR, RANDOM_SEED


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images_from_dir(folder_path: Path, label: int, domain: str):
    image_paths = []
    folder_str = str(folder_path)
    for root, _, files in os.walk(folder_str):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in VALID_EXTENSIONS:
                full_path = os.path.normpath(os.path.join(root, file))
                image_paths.append(full_path)
                
    # Sort for deterministic ordering before sampling
    image_paths.sort()
    return [{"filepath": p, "label": label, "domain": domain} for p in image_paths]


def create_balanced_splits(domain_name: str, real_dir: Path, fake_dir: Path):
    print(f"\n--- Processing {domain_name} Dataset ---")
    real_records = collect_images_from_dir(real_dir, label=0, domain=domain_name)
    fake_records = collect_images_from_dir(fake_dir, label=1, domain=domain_name)

    print(f"Found {len(real_records):,} Real images, {len(fake_records):,} Fake images.")

    # Balance Real and Fake counts
    min_count = min(len(real_records), len(fake_records))
    random.seed(RANDOM_SEED)
    real_balanced = random.sample(real_records, min_count)
    fake_balanced = random.sample(fake_records, min_count)

    print(f"Balanced to {min_count:,} images per class (Total: {min_count * 2:,} images).")

    all_records = real_balanced + fake_balanced
    df = pd.DataFrame(all_records)

    # 70% Train, 30% Temp (15% Val, 15% Test)
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=df["label"]
    )

    # 50% / 50% split of temp_df -> 15% Val, 15% Test of total
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temp_df["label"]
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    print(f"Split counts for {domain_name}:")
    print(f"  Train: {len(train_df):,} (Real: {(train_df['label'] == 0).sum():,}, Fake: {(train_df['label'] == 1).sum():,})")
    print(f"  Val:   {len(val_df):,} (Real: {(val_df['label'] == 0).sum():,}, Fake: {(val_df['label'] == 1).sum():,})")
    print(f"  Test:  {len(test_df):,} (Real: {(test_df['label'] == 0).sum():,}, Fake: {(test_df['label'] == 1).sum():,})")

    # Save to CSV
    prefix = domain_name.lower()
    train_df.to_csv(SPLITS_DIR / f"{prefix}_train.csv", index=False)
    val_df.to_csv(SPLITS_DIR / f"{prefix}_val.csv", index=False)
    test_df.to_csv(SPLITS_DIR / f"{prefix}_test.csv", index=False)
    
    # Save combined manifest
    combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    combined_df.to_csv(SPLITS_DIR / f"{prefix}_all_splits.csv", index=False)

    print(f"Saved manifests to {SPLITS_DIR}/")
    return train_df, val_df, test_df


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    create_balanced_splits("GAN", DATA_DIR_GAN / "0_real", DATA_DIR_GAN / "1_fake")
    create_balanced_splits("Diffusion", DATA_DIR_DIFFUSION / "0_real", DATA_DIR_DIFFUSION / "1_fake")
    print("\nAll dataset splits created successfully.")


if __name__ == "__main__":
    main()
