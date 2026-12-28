# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["datasets>=3.0.0", "huggingface_hub>=0.25.0"]
# ///
"""Download UltraFeedback and ultrafeedback_binarized to local disk."""

import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "datas" / "ultrafeedback"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    bin_dir = OUT_DIR / "ultrafeedback_binarized"
    if not (bin_dir / "dataset_dict.json").exists():
        print("Downloading HuggingFaceH4/ultrafeedback_binarized...")
        ds_bin = load_dataset("HuggingFaceH4/ultrafeedback_binarized")
        ds_bin.save_to_disk(str(bin_dir))
        print(f"Saved ultrafeedback_binarized to {bin_dir}: {ds_bin}")
    else:
        print(f"Already exists: {bin_dir}")

    raw_dir = OUT_DIR / "UltraFeedback"
    if not (raw_dir / "dataset_dict.json").exists():
        print("Downloading openbmb/UltraFeedback...")
        ds_raw = load_dataset("openbmb/UltraFeedback")
        ds_raw.save_to_disk(str(raw_dir))
        print(f"Saved UltraFeedback to {raw_dir}: {ds_raw}")
    else:
        print(f"Already exists: {raw_dir}")


if __name__ == "__main__":
    main()
