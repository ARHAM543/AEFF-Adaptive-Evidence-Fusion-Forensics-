import os
from pathlib import Path
import json

def inspect_datasets():
    dataset_dir = Path(r"C:\Users\arham\Desktop\Projects\EDI-5\Datasets")
    gens = ['ProGAN', 'R3GAN', 'StyleGAN-XL', 'sdv1.4', 'FLUX1-dev', 'Midjourney', 'SD3']
    
    summary = {}
    for gen in gens:
        fake_p = dataset_dir / gen / "1_fake"
        real_p = dataset_dir / gen / "0_real"
        
        fake_count = len(list(fake_p.iterdir())) if fake_p.exists() else 0
        real_count = len(list(real_p.iterdir())) if real_p.exists() else 0
        
        summary[gen] = {
            "fake_count": fake_count,
            "real_count": real_count,
            "fake_path": str(fake_p),
            "real_path": str(real_p)
        }
        print(f"{gen:15s} -> Fake: {fake_count:6,d} | Real: {real_count:6,d}")
        
    return summary

if __name__ == "__main__":
    inspect_datasets()

