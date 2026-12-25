"""Reproduce the notebook's held-out PlantVillage test split and score it."""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence

import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.model_loader import MODEL_PATH, ModelLoader
from src.evaluation.evaluation_utils import (
    calculate_metrics,
    save_evaluation_artifacts,
)


DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "plant_village"
SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "plantvillage_evaluation"
    / f"baseline_reconstructed_{datetime.now():%Y%m%d_%H%M%S}"
)


class PlantVillageDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[tuple[Path, int]],
        transform: transforms.Compose,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_path, label = self.samples[index]
        try:
            with Image.open(image_path) as image:
                tensor = self.transform(image.convert("RGB"))
        except (OSError, UnidentifiedImageError) as error:
            raise RuntimeError(f"Unable to read PlantVillage image: {image_path}") from error
        return tensor, label


def collect_and_split_samples() -> tuple[
    list[tuple[Path, int]],
    list[tuple[Path, int]],
    list[tuple[Path, int]],
    dict[str, int],
]:
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"PlantVillage dataset folder is missing: {DATASET_DIR}")

    class_names = sorted(path.name for path in DATASET_DIR.iterdir() if path.is_dir())
    class_to_idx = {class_name: index for index, class_name in enumerate(class_names)}
    samples = []

    # Preserve the notebook's unsorted per-folder discovery order so its seeded split replays.
    for class_name in class_names:
        class_dir = DATASET_DIR / class_name
        for image_path in class_dir.iterdir():
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((image_path, class_to_idx[class_name]))

    labels = [label for _, label in samples]
    train_samples, temporary_samples = train_test_split(
        samples,
        test_size=0.20,
        random_state=SEED,
        stratify=labels,
    )
    temporary_labels = [label for _, label in temporary_samples]
    validation_samples, test_samples = train_test_split(
        temporary_samples,
        test_size=0.50,
        random_state=SEED,
        stratify=temporary_labels,
    )
    return train_samples, validation_samples, test_samples, class_to_idx


def verify_split_manifest(
    train_samples: Sequence[tuple[Path, int]],
    validation_samples: Sequence[tuple[Path, int]],
    test_samples: Sequence[tuple[Path, int]],
) -> Path | None:
    manifests = list(
        (PROJECT_ROOT / "outputs" / "plantvillage_evaluation").glob(
            "baseline_reconstructed_*/split_manifest.csv"
        )
    )
    if not manifests:
        return None
    manifest_path = max(manifests, key=lambda path: path.stat().st_mtime)
    manifest = pd.read_csv(manifest_path)
    for split_name, samples in (
        ("train", train_samples),
        ("validation", validation_samples),
        ("test", test_samples),
    ):
        expected = [
            (str(row.image), int(row.class_index))
            for row in manifest.loc[manifest["split"] == split_name].itertuples(index=False)
        ]
        observed = [
            (path.relative_to(PROJECT_ROOT).as_posix(), int(label))
            for path, label in samples
        ]
        if expected != observed:
            raise RuntimeError(
                f"Reconstructed PlantVillage {split_name} samples differ from "
                f"the saved manifest: {manifest_path}"
            )
    return manifest_path


def evaluate_accuracy(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, int, int]:
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in loader:
            labels = labels.to(device)
            predictions = model(images.to(device)).argmax(dim=1)
            correct += int((predictions == labels).sum().item())
            total += int(labels.size(0))
    if total == 0:
        raise ValueError("Cannot evaluate an empty PlantVillage split.")
    return correct / total * 100, correct, total


def main(
    checkpoint_path: Path = MODEL_PATH,
    output_dir: Path | None = None,
) -> None:
    checkpoint_path = checkpoint_path.resolve()
    train_samples, validation_samples, test_samples, class_to_idx = (
        collect_and_split_samples()
    )
    baseline_manifest_path = verify_split_manifest(
        train_samples,
        validation_samples,
        test_samples,
    )
    model_loader = ModelLoader(checkpoint_path=checkpoint_path)
    model = model_loader.load_model()
    checkpoint_mapping = model_loader.class_to_idx
    idx_to_class = model_loader.idx_to_class
    if checkpoint_mapping is None or idx_to_class is None:
        raise RuntimeError("The model loader did not provide its checkpoint class mapping.")
    if class_to_idx != checkpoint_mapping:
        raise ValueError(
            "Current PlantVillage folder mapping differs from the checkpoint mapping."
        )
    if len(idx_to_class) != 38 or set(idx_to_class) != set(range(38)):
        raise ValueError("Expected contiguous MobileNetV2 output indices for all 38 classes.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    validation_loader = DataLoader(
        PlantVillageDataset(validation_samples, eval_transform),
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    validation_accuracy, val_correct, val_total = evaluate_accuracy(
        model,
        validation_loader,
        device,
    )
    checkpoint_data = model_loader.checkpoint
    if not isinstance(checkpoint_data, dict):
        raise RuntimeError("Loaded checkpoint metadata is not a dictionary.")
    stored_val_accuracy = float(checkpoint_data["val_accuracy"])
    adapted_checkpoint = "adaptation" in checkpoint_data
    if adapted_checkpoint:
        if baseline_manifest_path is None:
            raise RuntimeError(
                "A saved baseline split manifest is required to evaluate an adapted checkpoint."
            )
        print(
            "PlantVillage split path/index order exactly matches the saved baseline manifest; "
            f"validation accuracy on this checkpoint is {validation_accuracy:.8f}%."
        )
    else:
        if abs(validation_accuracy - stored_val_accuracy) > 1e-9:
            raise RuntimeError(
                "Reconstructed validation split does not match checkpoint metadata: "
                f"replayed {validation_accuracy:.12f}% vs stored {stored_val_accuracy:.12f}%. "
                "Refusing to score the test split because sample order may differ."
            )
        print(
            "Reconstructed validation fingerprint matches checkpoint: "
            f"{val_correct}/{val_total} ({validation_accuracy:.8f}%)."
        )

    test_loader = DataLoader(
        PlantVillageDataset(test_samples, eval_transform),
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    true_labels = []
    predicted_labels = []
    prediction_rows = []
    model.eval()
    with torch.inference_mode():
        processed = 0
        for images, labels in test_loader:
            logits = model(images.to(device))
            probabilities = torch.softmax(logits, dim=1)
            confidences, predictions = probabilities.max(dim=1)
            predicted_batch = predictions.cpu().tolist()
            confidence_batch = confidences.cpu().tolist()
            labels_batch = labels.tolist()
            start_index = processed

            true_labels.extend(labels_batch)
            predicted_labels.extend(predicted_batch)
            for offset, (actual, predicted, confidence) in enumerate(
                zip(labels_batch, predicted_batch, confidence_batch)
            ):
                image_path = test_samples[start_index + offset][0]
                prediction_rows.append({
                    "image": image_path.name,
                    "relative_path": image_path.relative_to(PROJECT_ROOT).as_posix(),
                    "actual_class": idx_to_class[actual],
                    "predicted_class": idx_to_class[predicted],
                    "confidence_percent": round(confidence * 100, 2),
                    "correct": actual == predicted,
                })
            processed += len(labels_batch)
            if processed % 512 < 32 or processed == len(test_samples):
                print(f"Processed {processed}/{len(test_samples)} PlantVillage test images")

    label_ids = list(range(38))
    target_names = [idx_to_class[label] for label in label_ids]
    metrics, report_frame, matrix = calculate_metrics(
        true_labels,
        predicted_labels,
        label_ids,
        target_names,
    )

    output_dir = output_dir or OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=False)
    predictions_frame = pd.DataFrame(prediction_rows)
    predictions_frame.to_csv(output_dir / "test_predictions.csv", index=False)
    predictions_frame.loc[~predictions_frame["correct"]].to_csv(
        output_dir / "incorrect_predictions.csv",
        index=False,
    )

    split_rows = []
    for split_name, split_samples in (
        ("train", train_samples),
        ("validation", validation_samples),
        ("test", test_samples),
    ):
        split_rows.extend({
            "split": split_name,
            "image": path.relative_to(PROJECT_ROOT).as_posix(),
            "class_name": idx_to_class[label],
            "class_index": label,
        } for path, label in split_samples)
    pd.DataFrame(split_rows).to_csv(output_dir / "split_manifest.csv", index=False)

    summary = {
        "dataset": "PlantVillage",
        "evaluation_split": "test",
        "total_images": len(test_samples),
        "number_of_classes": len(label_ids),
        "checkpoint": checkpoint_path.relative_to(PROJECT_ROOT).as_posix(),
        "device": str(device),
        "split_reconstruction": (
            "Replayed the exact notebook split code (seed 42, stratified 80/10/10, "
            "sorted class folders and original unsorted per-folder iterdir order)."
        ),
        "validation_fingerprint": {
            "correct": val_correct,
            "total": val_total,
            "replayed_accuracy_percent": validation_accuracy,
            "checkpoint_saved_validation_accuracy_percent": stored_val_accuracy,
            "checkpoint_validation_accuracy_comparable": not adapted_checkpoint,
            "saved_baseline_manifest": (
                baseline_manifest_path.relative_to(PROJECT_ROOT).as_posix()
                if baseline_manifest_path is not None
                else None
            ),
            "exact_manifest_match": baseline_manifest_path is not None,
        },
        "metric_definitions": {
            "macro": "Unweighted mean across all 38 output classes.",
            "weighted": "Mean across all 38 output classes weighted by true support.",
            "per_class": "Precision, recall, F1, and support for each of the 38 outputs.",
            "confusion_matrix": "38x38; rows are actual labels and columns predictions.",
            "zero_division": 0,
        },
        "split_manifest": "split_manifest.csv",
    }
    save_evaluation_artifacts(
        output_dir,
        metrics,
        report_frame,
        matrix,
        target_names,
        summary,
    )
    print("PlantVillage test metrics:", metrics)
    print(f"PlantVillage evaluation saved under: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=MODEL_PATH)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    main(args.checkpoint, args.output_dir)
