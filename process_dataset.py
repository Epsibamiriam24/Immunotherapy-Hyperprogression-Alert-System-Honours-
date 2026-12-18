from __future__ import annotations

import os

from src.preprocessing import process_dataset


if __name__ == "__main__":
    raw_root = os.path.join("data", "raw", "BraTS2021_Training_Data", "BraTS2021_Training_Data")
    output_dir = os.path.join("data", "processed")

    print(f"Processing dataset from: {raw_root}")
    saved_files = process_dataset(raw_root, output_dir)
    print(f"Saved {len(saved_files)} processed patient arrays to {output_dir}")
    for saved_file in saved_files[:5]:
        print(saved_file)
