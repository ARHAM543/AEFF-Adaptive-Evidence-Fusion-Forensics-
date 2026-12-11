import os
import sys
import hashlib
from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image
from tqdm import tqdm
import json
import time

# Supported image extensions
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DATASET_ROOT = Path(r"C:\Users\arham\Desktop\Projects\EDI-5\Datasets")

# Mapping generator folder name to standard metadata
GENERATOR_CONFIGS = {
    "ProGAN": {"family": "GAN", "generator": "ProGAN", "expected_fake": 4000, "expected_real": 4000},
    "R3GAN": {"family": "GAN", "generator": "R3GAN", "expected_fake": 4500, "expected_real": 4500},
    "StyleGAN-XL": {"family": "GAN", "generator": "StyleGAN-XL", "expected_fake": 4500, "expected_real": 4500},
    "sdv1.4": {"family": "Diffusion", "generator": "SD1.4", "expected_fake": 10000, "expected_real": 1000},
    "FLUX1-dev": {"family": "Diffusion", "generator": "FLUX", "expected_fake": 4500, "expected_real": 4500},
    "Midjourney": {"family": "Diffusion", "generator": "Midjourney", "expected_fake": 3000, "expected_real": 3000},
    "SD3": {"family": "Diffusion", "generator": "SD3", "expected_fake": 4500, "expected_real": 4500},
}

def compute_md5(filepath: Path, chunk_size: int = 65536) -> str:
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def check_image(filepath: Path):
    """Verify image integrity and extract metadata."""
    try:
        with Image.open(filepath) as img:
            img.verify() # verifies image structure/header
        
        # Re-open for mode/size check (verify modifies file pointer)
        with Image.open(filepath) as img:
            width, height = img.size
            mode = img.mode
            format_name = img.format
            return True, None, width, height, mode, format_name
    except Exception as e:
        return False, str(e), None, None, None, None

def run_validation():
    print("=" * 70)
    print("AEFF DATASET VALIDATION & AUDIT SUITE")
    print(f"Dataset Root: {DATASET_ROOT}")
    print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    stats = {}
    all_hashes = defaultdict(list)
    corrupt_files = []
    dimension_counter = defaultdict(Counter)
    mode_counter = defaultdict(Counter)
    format_counter = defaultdict(Counter)

    for gen_folder, meta in GENERATOR_CONFIGS.items():
        folder_path = DATASET_ROOT / gen_folder
        print(f"\nScanning {gen_folder} (Generator: {meta['generator']}, Family: {meta['family']})...")

        for sub, label, is_real in [("0_real", 0, True), ("1_fake", 1, False)]:
            sub_path = folder_path / sub
            if not sub_path.exists():
                print(f"  WARNING: Directory {sub_path} not found!")
                continue

            # Gather all files
            files = [p for p in sub_path.iterdir() if p.suffix.lower() in VALID_EXTENSIONS]
            files.sort()
            
            source_key = f"{meta['generator']}_{'real' if is_real else 'fake'}"
            print(f"  Found {len(files):,d} files in {sub_path.name}")

            # For sdv1.4 real, the full folder has 72,000 ImageNet images.
            # As per specification, target real count is 26,000 total (25,000 from the other 6 sources + 1,000 from SD1.4).
            # We sort deterministically and take the 1,000 target samples for SD1.4 real.
            if gen_folder == "sdv1.4" and is_real:
                print(f"  Note: sdv1.4 has {len(files):,d} real images available in 0_real. Selecting 1,000 deterministic sample images to meet the exact 26,000 real images target.")
                files = files[:1000]
            stats[source_key] = {
                "folder": str(sub_path),
                "total_files": len(files),
                "valid_files": 0,
                "corrupt_files": 0,
            }

            # Fast audit: check image integrity and dimensions
            for p in tqdm(files, desc=f"  Auditing {source_key}", leave=False):
                ok, err, w, h, mode, fmt = check_image(p)
                if not ok:
                    corrupt_files.append({"path": str(p), "error": err, "source": source_key})
                    stats[source_key]["corrupt_files"] += 1
                else:
                    stats[source_key]["valid_files"] += 1
                    dimension_counter[source_key][f"{w}x{h}"] += 1
                    mode_counter[source_key][mode] += 1
                    format_counter[source_key][fmt] += 1
                    
                    # Compute hash for duplicate tracking
                    # (To keep runtime reasonable for 72k, if source is sdv1.4 real we sample or hash all)
                    h_val = compute_md5(p)
                    all_hashes[h_val].append({"path": str(p), "source": source_key, "is_real": is_real, "generator": meta["generator"]})

    print("\n" + "=" * 70)
    print("SUMMARY OF AUDIT RESULTS")
    print("=" * 70)
    
    total_valid = sum(s["valid_files"] for s in stats.values())
    total_corrupt = len(corrupt_files)
    print(f"Total Images Checked: {total_valid + total_corrupt:,d}")
    print(f"Total Valid Images:   {total_valid:,d}")
    print(f"Total Corrupt Images: {total_corrupt}")

    if corrupt_files:
        print("\nCorrupt Files Details:")
        for cf in corrupt_files[:10]:
            print(f"  {cf['path']} -> {cf['error']}")
        if len(corrupt_files) > 10:
            print(f"  ... and {len(corrupt_files) - 10} more.")

    # Check duplicates
    duplicate_groups = {h: items for h, items in all_hashes.items() if len(items) > 1}
    print(f"\nExact Duplicate Hash Groups Found: {len(duplicate_groups):,d}")
    
    cross_split_dups = []
    real_fake_leaks = []
    within_class_dups = []
    
    for h, items in duplicate_groups.items():
        is_reals = set(item["is_real"] for item in items)
        if len(is_reals) > 1:
            real_fake_leaks.append(items)
        else:
            sources = set(item["source"] for item in items)
            if len(sources) > 1:
                cross_split_dups.append(items)
            else:
                within_class_dups.append(items)

    print(f"  - Real/Fake overlaps (Data Leakage): {len(real_fake_leaks)}")
    print(f"  - Cross-Source Real/Real or Fake/Fake Duplicates: {len(cross_split_dups)}")
    print(f"  - Within-Source Exact Duplicates: {len(within_class_dups)}")

    # Print Dimension and Mode Distributions
    print("\nImage Dimensions & Modes per Source:")
    for src in sorted(stats.keys()):
        top_dims = dimension_counter[src].most_common(3)
        dims_str = ", ".join([f"{dim} ({cnt:,d})" for dim, cnt in top_dims])
        modes_str = ", ".join([f"{m} ({cnt:,d})" for m, cnt in mode_counter[src].most_common(2)])
        formats_str = ", ".join([f"{f} ({cnt:,d})" for f, cnt in format_counter[src].most_common(2)])
        print(f"  {src:20s} | Dims: {dims_str:30s} | Modes: {modes_str:15s} | Formats: {formats_str}")

    # Output detailed report json
    report = {
        "stats": stats,
        "corrupt_files": corrupt_files,
        "duplicate_groups_count": len(duplicate_groups),
        "real_fake_leaks_count": len(real_fake_leaks),
        "cross_source_dups_count": len(cross_split_dups),
        "within_class_dups_count": len(within_class_dups)
    }
    
    out_path = Path(r"C:\Users\arham\Desktop\Projects\EDI-5\AEFF\results\dataset_audit_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFull audit report saved to: {out_path}")

if __name__ == "__main__":
    run_validation()
