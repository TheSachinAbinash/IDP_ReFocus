"""
Re:Focus — Vision Dataset Preparation
prepare_vision_data.py

Downloads and organises images from Open Images V7 into the 3-class
structure required by train/train_vision.py:

    data/vision/
        real_human/     ~3,800 images
        empty_room/     ~3,500 images
        objects_only/   ~2,700 images

All images are resized to 96×96 grayscale — matching the ESP32 TFLite
model input and keeping the upload to Google Drive small (~800MB).

Usage:
    pip install fiftyone
    python prepare_vision_data.py

No arguments needed — everything is configured below.
Takes roughly 20–40 minutes depending on your connection speed.
"""

import os
import sys
import shutil
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUTPUT_ROOT  = Path("data/vision")
IMG_SIZE     = 96          # Must match VISION_CONFIG input_size
N_REAL_HUMAN = 3800
N_EMPTY_ROOM = 3500
N_OBJECTS    = 2700
SEED         = 42

# Open Images V7 label classes for each Re:Focus category.
# These are the exact label strings used in the Open Images dataset.
REAL_HUMAN_LABELS = [
    "Person",
]

EMPTY_ROOM_LABELS = [
    "Bedroom",
    "Kitchen",
    "Bathroom",
    "Living room",
    "Dining room",
    "Corridor",
    "Porch",
    "Parking lot",
    "Office building",
]

# Object classes — must have no Person detections co-occurring.
# We filter out images that also contain Person labels after download.
OBJECTS_ONLY_LABELS = [
    "Chair",
    "Table",
    "Laptop",
    "Telephone",
    "Book",
    "Bottle",
    "Cup",
    "Vase",
    "Backpack",
    "Handbag",
    "Bicycle",
    "Car",
    "Lamp",
    "Sofa bed",
    "Television",
]


# ---------------------------------------------------------------------------
# Image processing (no PIL/Pillow dependency — uses OpenCV)
# ---------------------------------------------------------------------------

def process_image(src_path: Path, dst_path: Path, size: int) -> bool:
    """
    Load image, convert to grayscale, resize to size×size, save as JPEG.
    Returns True on success.
    """
    try:
        import cv2
        img = cv2.imread(str(src_path))
        if img is None:
            return False
        gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def download_class(
    label_classes: list[str],
    split: str,
    max_samples: int,
    dataset_name: str,
) -> "fo.Dataset":
    """
    Download up to max_samples images containing any of label_classes
    from Open Images V7 via fiftyone.
    """
    import fiftyone as fo
    import fiftyone.zoo as foz

    print(f"  Downloading up to {max_samples} images for: {', '.join(label_classes)}")

    dataset = foz.load_zoo_dataset(
        "open-images-v7",
        split=split,
        label_types=["detections"],
        classes=label_classes,
        max_samples=max_samples,
        dataset_name=dataset_name,
        overwrite=True,
        shuffle=True,
        seed=SEED,
    )
    return dataset


def export_images(
    dataset,
    out_dir: Path,
    n_target: int,
    exclude_label: str | None = None,
) -> int:
    """
    Copy and process images from a fiftyone dataset to out_dir.
    If exclude_label is set, skip images that contain that label
    (used to keep objects_only free of people).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved   = 0
    skipped = 0

    samples = list(dataset)
    random.shuffle(samples)

    for sample in samples:
        if saved >= n_target:
            break

        # Filter: skip images containing excluded label
        if exclude_label and sample.ground_truth is not None:
            labels_in_image = {
                det.label for det in sample.ground_truth.detections
            }
            if exclude_label in labels_in_image:
                skipped += 1
                continue

        src = Path(sample.filepath)
        if not src.exists():
            continue

        dst = out_dir / f"{saved:05d}.jpg"
        if process_image(src, dst, IMG_SIZE):
            saved += 1
            if saved % 500 == 0:
                print(f"    {saved}/{n_target} images processed...")
        else:
            skipped += 1

    if skipped:
        print(f"    ({skipped} images skipped)")
    return saved


# ---------------------------------------------------------------------------
# Main stages
# ---------------------------------------------------------------------------

def stage_real_human() -> int:
    print("\n[Stage 1] real_human — downloading Person images...")
    import fiftyone as fo

    # Use both train and validation splits to get enough samples
    n_train = int(N_REAL_HUMAN * 0.85)
    n_val   = N_REAL_HUMAN - n_train

    ds_train = download_class(REAL_HUMAN_LABELS, "train",      n_train, "rh_train")
    ds_val   = download_class(REAL_HUMAN_LABELS, "validation", n_val,   "rh_val")

    out_dir = OUTPUT_ROOT / "real_human"
    saved   = export_images(ds_train, out_dir, n_train)
    saved  += export_images(ds_val,   out_dir, n_val, )

    # Clean up fiftyone datasets to free memory
    fo.delete_dataset("rh_train")
    fo.delete_dataset("rh_val")

    print(f"  real_human: {saved} images saved to {out_dir}")
    return saved


def stage_empty_room() -> int:
    print("\n[Stage 2] empty_room — downloading indoor scene images...")
    import fiftyone as fo

    n_train = int(N_EMPTY_ROOM * 0.85)
    n_val   = N_EMPTY_ROOM - n_train

    ds_train = download_class(EMPTY_ROOM_LABELS, "train",      n_train, "er_train")
    ds_val   = download_class(EMPTY_ROOM_LABELS, "validation", n_val,   "er_val")

    out_dir = OUTPUT_ROOT / "empty_room"
    # Exclude images containing people — they belong in real_human
    saved   = export_images(ds_train, out_dir, n_train, exclude_label="Person")
    saved  += export_images(ds_val,   out_dir, n_val,   exclude_label="Person")

    fo.delete_dataset("er_train")
    fo.delete_dataset("er_val")

    print(f"  empty_room: {saved} images saved to {out_dir}")
    return saved


def stage_objects_only() -> int:
    print("\n[Stage 3] objects_only — downloading object images (no people)...")
    import fiftyone as fo

    n_train = int(N_OBJECTS * 0.85)
    n_val   = N_OBJECTS - n_train

    ds_train = download_class(OBJECTS_ONLY_LABELS, "train",      n_train, "obj_train")
    ds_val   = download_class(OBJECTS_ONLY_LABELS, "validation", n_val,   "obj_val")

    out_dir = OUTPUT_ROOT / "objects_only"
    # Exclude images containing people
    saved   = export_images(ds_train, out_dir, n_train, exclude_label="Person")
    saved  += export_images(ds_val,   out_dir, n_val,   exclude_label="Person")

    fo.delete_dataset("obj_train")
    fo.delete_dataset("obj_val")

    print(f"  objects_only: {saved} images saved to {out_dir}")
    return saved


def zip_for_upload() -> Path:
    """
    Create a ZIP of data/vision/ ready for Google Drive upload.
    The ZIP preserves the class subfolder structure.
    """
    print("\n[Packaging] Creating data_vision.zip for Google Drive upload...")
    zip_path = Path("data_vision.zip")
    shutil.make_archive("data_vision", "zip", "data", "vision")
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"  Created {zip_path}  ({size_mb:.0f} MB)")
    return zip_path


def print_summary(counts: dict) -> None:
    print("\n" + "=" * 55)
    print("Vision dataset preparation complete")
    print("=" * 55)
    total = sum(counts.values())
    for cls, n in counts.items():
        target = {"real_human": N_REAL_HUMAN, "empty_room": N_EMPTY_ROOM, "objects_only": N_OBJECTS}[cls]
        status = "OK" if n >= target * 0.8 else "LOW — may affect accuracy"
        print(f"  {cls:15s}: {n:>5} images  [{status}]")
    print(f"  {'TOTAL':15s}: {total:>5} images")
    print()
    print("Next steps:")
    print("  1. Upload data_vision.zip to your Google Drive")
    print("  2. Open the Colab notebook and follow the instructions")
    print("  3. After training, download models/refocus_vision.onnx")
    print("  4. Place it in your simulator's models/ folder")
    print("=" * 55)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    # Check dependencies
    missing = []
    for pkg, import_name in [("fiftyone", "fiftyone"), ("opencv-python", "cv2")]:
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"Missing packages: {', '.join(missing)}")
        print(f"Run: pip install {' '.join(missing)}")
        sys.exit(1)

    random.seed(SEED)

    print("=" * 55)
    print("Re:Focus — Vision Dataset Preparation")
    print("=" * 55)
    print(f"  Output  : {OUTPUT_ROOT.resolve()}")
    print(f"  Size    : {IMG_SIZE}×{IMG_SIZE} grayscale JPEG")
    print(f"  Targets : {N_REAL_HUMAN} real_human · {N_EMPTY_ROOM} empty_room · {N_OBJECTS} objects_only")
    print()
    print("  This will take 20–40 minutes depending on connection speed.")
    print("  fiftyone will show its own progress bars during download.")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    counts = {}
    counts["real_human"]   = stage_real_human()
    counts["empty_room"]   = stage_empty_room()
    counts["objects_only"] = stage_objects_only()

    zip_for_upload()
    print_summary(counts)


if __name__ == "__main__":
    main()
