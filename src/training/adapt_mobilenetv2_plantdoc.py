"""Fine-tune MobileNetV2 with de-duplicated PlantDoc training images."""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "best_mobilenetv2.pth"
OUTPUT_CHECKPOINT = PROJECT_ROOT / "models" / "best_mobilenetv2_plantdoc_adapted.pth"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "plantdoc_adaptation"
PLANTDOC_ROOT = PROJECT_ROOT / "data" / "raw" / "plant_doc"
PLANTVILLAGE_ROOT = PROJECT_ROOT / "data" / "raw" / "plant_village"
SEED = 42
EPOCHS = 5
PATIENCE = 2
SAMPLES_PER_EPOCH = 8_000
BATCH_SIZE = 8
PLANTDOC_DOMAIN_WEIGHT = 0.25
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

sys.path.insert(0, str(PROJECT_ROOT))
from backend.app.model_loader import ModelLoader
from src.data.plantdoc_class_mapping import CLASS_MAPPING


class LabeledImageDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[tuple[Path, int]],
        image_transform: transforms.Compose,
    ) -> None:
        self.samples = list(samples)
        self.image_transform = image_transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        try:
            with Image.open(path) as image:
                tensor = self.image_transform(image.convert("RGB"))
        except (OSError, UnidentifiedImageError) as error:
            raise RuntimeError(f"Unable to read training image: {path}") from error
        return tensor, label


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as image_file:
        for block in iter(lambda: image_file.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def difference_hash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = np.asarray(
            image.convert("L").resize((9, 8)),
            dtype=np.uint8,
        )
    bits = np.packbits(pixels[:, :-1] > pixels[:, 1:])
    return int.from_bytes(bits.tobytes(), byteorder="big")


def find_plantvillage_manifest(manifest_path: Path | None) -> Path:
    if manifest_path is not None:
        resolved = manifest_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"PlantVillage split manifest is missing: {resolved}")
        return resolved

    manifests = list(
        (PROJECT_ROOT / "outputs" / "plantvillage_evaluation").glob(
            "baseline_reconstructed_*/split_manifest.csv"
        )
    )
    if not manifests:
        raise FileNotFoundError(
            "Run the PlantVillage baseline first; no reconstructed split manifest was found."
        )
    return max(manifests, key=lambda path: path.stat().st_mtime)


def load_plantvillage_splits(
    manifest_path: Path,
    class_to_idx: dict[str, int],
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    manifest = pd.read_csv(manifest_path)
    required = {"split", "image", "class_name", "class_index"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Invalid PlantVillage manifest columns: {manifest.columns.tolist()}")
    if len(manifest) != 54_305:
        raise ValueError(f"Expected 54,305 manifest rows, found {len(manifest)}.")

    def samples_for(split_name: str) -> list[tuple[Path, int]]:
        rows = manifest.loc[manifest["split"] == split_name]
        samples = []
        for row in rows.itertuples(index=False):
            image_path = PROJECT_ROOT / Path(row.image)
            class_name = str(row.class_name)
            label = int(row.class_index)
            if class_to_idx.get(class_name) != label:
                raise ValueError(f"Class mapping mismatch in PlantVillage manifest: {row.image}")
            if not image_path.is_file():
                raise FileNotFoundError(f"Manifest image is missing: {image_path}")
            samples.append((image_path, label))
        return samples

    train_samples = samples_for("train")
    validation_samples = samples_for("validation")
    if len(train_samples) != 43_444 or len(validation_samples) != 5_430:
        raise ValueError(
            "PlantVillage train/validation sizes differ from the audited split: "
            f"{len(train_samples)}/{len(validation_samples)}."
        )
    return train_samples, validation_samples


def collect_plantdoc_training_samples(
    class_to_idx: dict[str, int],
) -> tuple[list[tuple[Path, int]], list[dict[str, str]]]:
    train_root = PLANTDOC_ROOT / "train"
    test_root = PLANTDOC_ROOT / "test"
    if not train_root.is_dir() or not test_root.is_dir():
        raise FileNotFoundError("PlantDoc train/test folders are required for safe adaptation.")

    all_test_paths = [
        path for path in test_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    test_hashes: dict[str, list[Path]] = {}
    test_difference_hashes = []
    for path in all_test_paths:
        test_hashes.setdefault(sha256_file(path), []).append(path)
        test_difference_hashes.append((path, difference_hash(path)))

    all_train_paths = [
        path for path in train_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    train_hashes: dict[str, list[Path]] = {}
    train_path_hashes = {}
    for path in all_train_paths:
        file_hash = sha256_file(path)
        train_path_hashes[path] = file_hash
        train_hashes.setdefault(file_hash, []).append(path)
    duplicated_train_hashes = {
        file_hash
        for file_hash, paths in train_hashes.items()
        if len(paths) > 1
    }

    samples = []
    excluded = []
    for folder, model_class in CLASS_MAPPING.items():
        class_dir = train_root / folder
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Mapped PlantDoc training class is missing: {class_dir}")
        label = class_to_idx[model_class]
        for path in sorted(class_dir.iterdir(), key=lambda item: item.name.casefold()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            file_hash = train_path_hashes[path]
            reasons = []
            if file_hash in test_hashes:
                reasons.append("exact_duplicate_of_plantdoc_test")
            if file_hash in duplicated_train_hashes:
                reasons.append("exact_duplicate_within_plantdoc_train")
            training_difference_hash = difference_hash(path)
            near_test_matches = [
                (test_path, (training_difference_hash ^ test_hash).bit_count())
                for test_path, test_hash in test_difference_hashes
                if 0 < (training_difference_hash ^ test_hash).bit_count() <= 1
            ]
            if near_test_matches:
                reasons.append("visually_confirmed_near_duplicate_of_plantdoc_test")
            if reasons:
                excluded.append({
                    "path": path.relative_to(PROJECT_ROOT).as_posix(),
                    "plantdoc_class": folder,
                    "model_class": model_class,
                    "exclusion_reason": ";".join(reasons),
                    "matching_test_paths": "|".join(
                        match.relative_to(PROJECT_ROOT).as_posix()
                        for match in (
                            test_hashes.get(file_hash, [])
                            + [match[0] for match in near_test_matches]
                        )
                    ),
                    "near_duplicate_distances": "|".join(
                        f"{path.relative_to(PROJECT_ROOT).as_posix()}:{distance}"
                        for path, distance in near_test_matches
                    ),
                    "matching_train_paths": "|".join(
                        match.relative_to(PROJECT_ROOT).as_posix()
                        for match in train_hashes[file_hash]
                    ),
                    "sha256": file_hash,
                })
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
            except (OSError, UnidentifiedImageError) as error:
                raise RuntimeError(f"Invalid PlantDoc training image: {path}") from error
            samples.append((path, label))

    if not samples:
        raise ValueError("No eligible PlantDoc training images remain after duplicate removal.")
    return samples, excluded


def make_balanced_sampler(
    plantvillage_samples: Sequence[tuple[Path, int]],
    plantdoc_samples: Sequence[tuple[Path, int]],
    number_of_classes: int,
    number_of_plantdoc_classes: int,
) -> WeightedRandomSampler:
    pv_counts = Counter(label for _, label in plantvillage_samples)
    pd_counts = Counter(label for _, label in plantdoc_samples)
    weights = [
        (1 - PLANTDOC_DOMAIN_WEIGHT) / (number_of_classes * pv_counts[label])
        for _, label in plantvillage_samples
    ]
    weights.extend(
        PLANTDOC_DOMAIN_WEIGHT / (number_of_plantdoc_classes * pd_counts[label])
        for _, label in plantdoc_samples
    )
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return WeightedRandomSampler(
        weights,
        num_samples=SAMPLES_PER_EPOCH,
        replacement=True,
        generator=generator,
    )


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    label_ids: Sequence[int] | None = None,
) -> dict[str, float]:
    model.eval()
    true_labels = []
    predicted_labels = []
    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images.to(device))
            true_labels.extend(labels.tolist())
            predicted_labels.extend(outputs.argmax(dim=1).cpu().tolist())
    if not true_labels:
        raise ValueError("Validation split is empty.")
    selected_labels = list(label_ids) if label_ids is not None else sorted(set(true_labels))
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=selected_labels,
        average="macro" if label_ids is not None else "weighted",
        zero_division=0,
    )
    return {
        "accuracy": float(np.mean(np.asarray(true_labels) == np.asarray(predicted_labels))),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    for batch_index, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += int((outputs.argmax(dim=1) == labels).sum().item())
        total += int(labels.size(0))
        if batch_index % 100 == 0:
            print(f"  batches {batch_index}/{len(loader)} loss={loss.item():.4f}", flush=True)

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
    }


def save_checkpoint(
    model_state_dict: dict[str, torch.Tensor],
    class_to_idx: dict[str, int],
    epoch: int,
    validation_metrics: dict[str, float],
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model_state_dict,
            "class_to_idx": class_to_idx,
            "val_accuracy": validation_metrics["accuracy"] * 100,
            "adaptation": {
                "dataset": "PlantVillage train plus de-duplicated PlantDoc train",
                "plantdoc_primary_classes": list(CLASS_MAPPING),
                "validation_split": "stratified 20% of eligible PlantDoc train",
                "selection_metric": "macro F1 over 14 mapped classes",
                "validation_metrics": validation_metrics,
            },
        },
        OUTPUT_CHECKPOINT,
    )


def run_training(manifest_path: Path | None = None) -> Path:
    if OUTPUT_CHECKPOINT.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing checkpoint: {OUTPUT_CHECKPOINT}"
        )

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    manifest_path = find_plantvillage_manifest(manifest_path)
    model_loader = ModelLoader(checkpoint_path=DEFAULT_CHECKPOINT)
    model = model_loader.load_model()
    class_to_idx = model_loader.class_to_idx
    idx_to_class = model_loader.idx_to_class
    if class_to_idx is None or idx_to_class is None:
        raise RuntimeError("The original checkpoint did not provide its class mapping.")
    if len(class_to_idx) != 38 or set(idx_to_class) != set(range(38)):
        raise ValueError("The original checkpoint must have all 38 contiguous output classes.")

    pv_train, pv_validation = load_plantvillage_splits(manifest_path, class_to_idx)
    pd_samples, excluded_images = collect_plantdoc_training_samples(class_to_idx)
    pd_labels = [label for _, label in pd_samples]
    pd_train, pd_validation = train_test_split(
        pd_samples,
        test_size=0.20,
        random_state=SEED,
        stratify=pd_labels,
    )
    pd_validation_labels = sorted({label for _, label in pd_validation})
    if len(pd_validation_labels) != len(CLASS_MAPPING):
        raise ValueError("PlantDoc validation split does not contain all 14 primary classes.")

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            224,
            scale=(0.80, 1.0),
            ratio=(0.80, 1.25),
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(20),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    validation_transform = model_loader.transform

    pv_dataset = LabeledImageDataset(pv_train, train_transform)
    pd_dataset = LabeledImageDataset(pd_train, train_transform)
    combined_dataset = ConcatDataset([pv_dataset, pd_dataset])
    sampler = make_balanced_sampler(
        pv_train,
        pd_train,
        number_of_classes=38,
        number_of_plantdoc_classes=len(CLASS_MAPPING),
    )
    train_loader = DataLoader(
        combined_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    pd_validation_loader = DataLoader(
        LabeledImageDataset(pd_validation, validation_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    pv_validation_loader = DataLoader(
        LabeledImageDataset(pv_validation, validation_transform),
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for parameter in model.features[18].parameters():
        parameter.requires_grad = True
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    optimizer = torch.optim.Adam(
        [
            {"params": model.features[18].parameters(), "lr": 1e-5},
            {"params": model.classifier.parameters(), "lr": 1e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1,
    )
    loss_function = nn.CrossEntropyLoss()
    primary_ids = sorted(class_to_idx[model_class] for model_class in CLASS_MAPPING.values())

    initial_pd_metrics = evaluate(
        model,
        pd_validation_loader,
        device,
        label_ids=primary_ids,
    )
    initial_pv_metrics = evaluate(model, pv_validation_loader, device)
    best_f1 = initial_pd_metrics["f1"]
    best_epoch = 0
    best_metrics = initial_pd_metrics
    best_state_dict = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    run_dir = OUTPUT_ROOT / f"experiment_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=False)
    pd_manifest = pd.DataFrame([
        {
            "split": split,
            "image": path.relative_to(PROJECT_ROOT).as_posix(),
            "plantdoc_class": path.parent.name,
            "model_class": idx_to_class[label],
            "class_index": label,
        }
        for split, samples in (("train", pd_train), ("validation", pd_validation))
        for path, label in samples
    ])
    pd_manifest.to_csv(run_dir / "plantdoc_adaptation_split_manifest.csv", index=False)
    pd.DataFrame(excluded_images).to_csv(
        run_dir / "excluded_plantdoc_training_images.csv",
        index=False,
    )
    (run_dir / "plantvillage_manifest_used.txt").write_text(
        manifest_path.relative_to(PROJECT_ROOT).as_posix() + "\n",
        encoding="utf-8",
    )

    history = [{
        "epoch": 0,
        "plantdoc_val_loss": None,
        "plantdoc_val_accuracy": initial_pd_metrics["accuracy"],
        "plantdoc_val_macro_f1": initial_pd_metrics["f1"],
        "plantvillage_val_accuracy": initial_pv_metrics["accuracy"],
        "plantvillage_val_weighted_f1": initial_pv_metrics["f1"],
        "training_loss": None,
    }]
    print(
        f"Device={device}; batch_size={BATCH_SIZE}; sampled images/epoch={SAMPLES_PER_EPOCH}; "
        f"PlantDoc train={len(pd_train)} validation={len(pd_validation)} "
        f"excluded duplicate train images={len(excluded_images)}",
        flush=True,
    )
    print(f"Initial PlantDoc train-validation metrics: {initial_pd_metrics}", flush=True)
    print(f"Initial PlantVillage validation metrics: {initial_pv_metrics}", flush=True)

    epochs_without_improvement = 0
    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}", flush=True)
        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            loss_function,
            device,
        )
        pd_metrics = evaluate(
            model,
            pd_validation_loader,
            device,
            label_ids=primary_ids,
        )
        pv_metrics = evaluate(model, pv_validation_loader, device)
        scheduler.step(pd_metrics["f1"])

        row = {
            "epoch": epoch,
            "training_loss": train_metrics["loss"],
            "training_accuracy": train_metrics["accuracy"],
            "plantdoc_val_accuracy": pd_metrics["accuracy"],
            "plantdoc_val_macro_f1": pd_metrics["f1"],
            "plantvillage_val_accuracy": pv_metrics["accuracy"],
            "plantvillage_val_weighted_f1": pv_metrics["f1"],
            "learning_rate_features": optimizer.param_groups[0]["lr"],
            "learning_rate_classifier": optimizer.param_groups[1]["lr"],
        }
        history.append(row)
        print(row, flush=True)

        if pd_metrics["f1"] > best_f1:
            best_f1 = pd_metrics["f1"]
            best_epoch = epoch
            best_metrics = pd_metrics
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
            print(f"New best validation checkpoint selected at epoch {epoch}", flush=True)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print("Early stopping: PlantDoc train-validation macro F1 did not improve.", flush=True)
                break

    save_checkpoint(best_state_dict, class_to_idx, best_epoch, best_metrics)
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
    summary = {
        "checkpoint": OUTPUT_CHECKPOINT.relative_to(PROJECT_ROOT).as_posix(),
        "starting_checkpoint": DEFAULT_CHECKPOINT.relative_to(PROJECT_ROOT).as_posix(),
        "plantvillage_manifest": manifest_path.relative_to(PROJECT_ROOT).as_posix(),
        "plantdoc_train_images_after_duplicate_removal": len(pd_samples),
        "plantdoc_training_images": len(pd_train),
        "plantdoc_validation_images": len(pd_validation),
        "excluded_plantdoc_training_images": len(excluded_images),
        "sampled_images_per_epoch": SAMPLES_PER_EPOCH,
        "batch_size": BATCH_SIZE,
        "epochs_completed": len(history) - 1,
        "best_epoch": best_epoch,
        "best_plantdoc_validation_macro_f1": best_f1,
        "initial_plantdoc_validation_metrics": initial_pd_metrics,
        "initial_plantvillage_validation_metrics": initial_pv_metrics,
        "plantdoc_validation_labels": [idx_to_class[label] for label in primary_ids],
        "selection_metric": (
            "Macro F1 over the 14 primary classes on a stratified validation split "
            "from PlantDoc train only."
        ),
        "plantdoc_test_used_for_training_or_model_selection": False,
    }
    (run_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Training artifacts saved under: {run_dir}", flush=True)
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plantvillage-manifest", type=Path)
    args = parser.parse_args()
    run_training(args.plantvillage_manifest)
