
# Inspect the saved MobileNetV2 checkpoint and its class mappings.

import torch
from pathlib import Path

CHECKPOINT_PATH = Path("models/best_mobilenetv2.pth")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

print("\n========== CHECKPOINT TYPE ==========")
print(type(checkpoint))

if isinstance(checkpoint, dict):
    print("\n========== CHECKPOINT KEYS ==========")

    for key, value in checkpoint.items():
        print(f"\nKey: {key}")
        print(f"Type: {type(value)}")

        if key in ["classes", "class_names", "class_to_idx", "idx_to_class"]:
            print("Value:", value)

        elif isinstance(value, (list, tuple)):
            print("Length:", len(value))
            print("Sample:", value[:5])

        elif isinstance(value, dict):
            print("Keys:", list(value.keys())[:10])
