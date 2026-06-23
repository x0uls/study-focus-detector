import os
import shutil
import random
from pathlib import Path

random.seed(42)

SOURCE_IMAGES = Path("data/raw/openimages_export/images/val")
SOURCE_LABELS = Path("data/raw/openimages_export/labels/val")
DEST = Path("data/processed/dataset")

# Map: keep only these classes, remap to new clean IDs
KEEP_CLASSES = {0: 0, 1: 1}  # original 0=Mobile phone, 1=Book -> keep same order
CLASS_NAMES = ["Mobile phone", "Book"]

SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}

def filter_label_file(src_path):
    """Read a label file, keep only lines for classes we care about, remap IDs."""
    kept_lines = []
    if not src_path.exists():
        return kept_lines
    with open(src_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cls_id = int(parts[0])
            if cls_id in KEEP_CLASSES:
                new_id = KEEP_CLASSES[cls_id]
                kept_lines.append(f"{new_id} {' '.join(parts[1:])}")
    return kept_lines

def main():
    image_files = sorted(SOURCE_IMAGES.glob("*"))
    random.shuffle(image_files)

    n = len(image_files)
    n_train = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["val"])

    split_assignment = (
        [("train", f) for f in image_files[:n_train]] +
        [("val", f) for f in image_files[n_train:n_train + n_val]] +
        [("test", f) for f in image_files[n_train + n_val:]]
    )

    # Create folder structure
    for split in SPLITS:
        (DEST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DEST / "labels" / split).mkdir(parents=True, exist_ok=True)

    kept_count = 0
    dropped_count = 0

    for split, img_path in split_assignment:
        label_path = SOURCE_LABELS / (img_path.stem + ".txt")
        kept_lines = filter_label_file(label_path)

        if not kept_lines:
            dropped_count += 1
            continue  # skip images with no book/phone labels after filtering

        # Copy image
        shutil.copy(img_path, DEST / "images" / split / img_path.name)
        # Write filtered label
        with open(DEST / "labels" / split / (img_path.stem + ".txt"), "w") as f:
            f.write("\n".join(kept_lines))

        kept_count += 1

    print(f"Kept {kept_count} images with book/phone labels, dropped {dropped_count} with none.")

    # Write clean dataset.yaml
    yaml_content = f"""path: {DEST.resolve()}
train: images/train
val: images/val
test: images/test

names:
  0: Mobile phone
  1: Book
"""
    with open(DEST / "dataset.yaml", "w") as f:
        f.write(yaml_content)

    print(f"Done. Clean dataset at {DEST}")

if __name__ == "__main__":
    main()