
# Verify PlantDoc image files, class folders, and image readability.

from pathlib import Path
from PIL import Image
from collections import Counter

DATASET_DIR = Path(
    r"D:\python\Y_PROJECTS\Intelligent-Plant-Disease-Detection\data\raw\plant_doc"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in ["train", "test"]:
    split_dir = DATASET_DIR / split

    print(f"\n{'=' * 50}")
    print(f"{split.upper()} DATASET")
    print(f"{'=' * 50}")

    if not split_dir.exists():
        print(f"Missing directory: {split_dir}")
        continue

    class_counts = Counter()
    invalid_images = []

    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        images = [
            file for file in class_dir.iterdir()
            if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        class_counts[class_dir.name] = len(images)

        for image_path in images:
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except Exception as error:
                invalid_images.append((image_path, str(error)))

    for class_name, count in class_counts.items():
        print(f"{class_name:<40} {count}")

    print(f"\nTotal classes: {len(class_counts)}")
    print(f"Total images: {sum(class_counts.values())}")
    print(f"Invalid images: {len(invalid_images)}")

    if invalid_images:
        for path, error in invalid_images:
            print(f"Invalid: {path} | {error}")
