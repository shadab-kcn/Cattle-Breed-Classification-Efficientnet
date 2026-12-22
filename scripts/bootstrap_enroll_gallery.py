"""
One-time bootstrap: bulk-enrolls every cow from your original
ImageFolder-style training layout (<DATA_DIR>/<cow_id>/*.jpg) into the
facial recognition gallery, so you don't have to click through
"Enroll New Cow" 44 times before a demo.

Usage:
    python scripts/bootstrap_enroll_gallery.py /path/to/train

Where /path/to/train is the folder from train_cow_identification_multiseed.ipynb's
SPLIT_DIR / "train" -- one subfolder per cow_id, images inside each.

Safe to re-run: cows already in the gallery are skipped (enroll() raises
ValueError if the cow_id already exists, which this script catches and
reports rather than crashing on).

Caps at MAX_IMAGES_PER_COW images per cow so this doesn't take forever if
a cow's folder has hundreds of frames -- a handful of varied images is
enough for a good gallery embedding, and enroll() extra images just
average into the same identity anyway (see records_db.find_closest_cow).
"""

import sys
import os
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.facial_recognition.pipeline import FacialRecognitionPipeline
from src.config.settings import DEVICE

MAX_IMAGES_PER_COW = 8
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def main():
    if len(sys.argv) != 2:
        print("Usage: python scripts/bootstrap_enroll_gallery.py /path/to/train")
        sys.exit(1)

    data_dir = Path(sys.argv[1])
    if not data_dir.is_dir():
        print(f"Not a directory: {data_dir}")
        sys.exit(1)

    cow_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    if not cow_dirs:
        print(f"No cow subfolders found under {data_dir}")
        sys.exit(1)

    print(f"Found {len(cow_dirs)} cow folders under {data_dir}")
    print("Loading facial recognition pipeline...")
    pipeline = FacialRecognitionPipeline(device=DEVICE)

    enrolled, skipped, failed = 0, 0, 0

    for cow_dir in cow_dirs:
        cow_id = cow_dir.name

        images = sorted(
            [str(p) for p in cow_dir.iterdir() if p.suffix.lower() in VALID_EXTENSIONS]
        )[:MAX_IMAGES_PER_COW]

        if not images:
            print(f"  [SKIP] {cow_id}: no images found")
            skipped += 1
            continue

        try:
            result = pipeline.enroll(cow_id, images, notes="Bulk-enrolled from training set")
            print(f"  [OK]   {cow_id}: enrolled {result.num_images_enrolled} images (breed: {result.breed})")
            enrolled += 1
        except ValueError as e:
            print(f"  [SKIP] {cow_id}: {e}")
            skipped += 1
        except Exception as e:
            print(f"  [FAIL] {cow_id}: {e}")
            failed += 1

    print()
    print(f"Done. Enrolled: {enrolled}  Skipped: {skipped}  Failed: {failed}")


if __name__ == "__main__":
    main()
