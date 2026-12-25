
# Display all PlantDoc Corn leaf blight test images for label verification.

from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import math

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "plant_doc"
    / "test"
    / "Corn leaf blight"
)

images = sorted([
    path for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
])

columns = 3
rows = math.ceil(len(images) / columns)

fig, axes = plt.subplots(rows, columns, figsize=(12, 4 * rows))
axes = axes.flatten()

for index, image_path in enumerate(images):
    with Image.open(image_path) as image:
        axes[index].imshow(image.convert("RGB"))

    axes[index].set_title(image_path.name, fontsize=8)
    axes[index].axis("off")

for index in range(len(images), len(axes)):
    axes[index].axis("off")

plt.suptitle("PlantDoc - Corn Leaf Blight Test Images", fontsize=15)
plt.tight_layout()
plt.show()
